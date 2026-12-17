"""BF16 current-turn LoRA SFT with explicit hyperparameters and HF export."""
from dataclasses import asdict
from pathlib import Path
from ..core import ModelArtifact
from ..datasets import CurrentTurnCollator, TOKENS, assert_disjoint
from ..storage import digest, freeze, read_json, rows, write_json


def inspect_checkpoint(path):
    """Read safetensors metadata without loading weights or importing CUDA."""
    import json
    import struct
    path = Path(path)
    config = read_json(path / "config.json")
    dtypes = set()
    for shard in sorted(path.glob("*.safetensors")):
        with shard.open("rb") as stream:
            size = struct.unpack("<Q", stream.read(8))[0]
            header = json.loads(stream.read(size))
        dtypes.update(v["dtype"] for k, v in header.items() if k != "__metadata__")
    if not dtypes:
        raise ValueError("no safetensors found")
    if config.get("quantization_config") or any("F8" in dtype for dtype in dtypes):
        raise ValueError("first SFT backend requires unquantized weights; FP8 checkpoint conversion is not implemented")
    return {"model_type": config.get("model_type"), "dtypes": sorted(dtypes)}


class LoRABackend:
    @staticmethod
    def capabilities():
        return {"method": "sft", "precision": "bf16", "adapter": "lora",
                "current_turn_loss": True, "rl": False, "mtp_training": False}

    def validate_settings(self, config):
        required = {"base_model", "train_file", "validation_file", "output_dir", "revision",
                    "rank", "alpha", "dropout", "max_tokens", "training_args"}
        if required - config.keys():
            raise ValueError(f"missing training settings: {sorted(required - config.keys())}")
        if any(type(config[k]) is not int or config[k] <= 0 for k in ("rank", "max_tokens")):
            raise ValueError("rank and max_tokens must be positive integers")
        if (not isinstance(config["alpha"], (int, float)) or config["alpha"] <= 0 or
            not isinstance(config["dropout"], (int, float)) or not 0 <= config["dropout"] < 1):
            raise ValueError("invalid LoRA alpha/dropout")
        args = config["training_args"]
        for name in ("learning_rate", "gradient_accumulation_steps", "save_strategy", "eval_strategy"):
            if name not in args:
                raise ValueError(f"explicit training_args.{name} required")
        for name in ("per_device_train_batch_size", "per_device_eval_batch_size"):
            if type(args.get(name)) is not int or args[name] <= 0:
                raise ValueError(f"explicit positive {name} required")
        if "max_steps" not in args and "num_train_epochs" not in args:
            raise ValueError("explicit training duration required")
        forbidden = {"output_dir", "bf16", "fp16", "data_seed", "remove_unused_columns",
                     "report_to"}
        if forbidden & args.keys():
            raise ValueError(f"backend owns these settings: {sorted(forbidden & args.keys())}")
        if "seed" not in args:
            raise ValueError("explicit training seed required")
        import math
        for name in ("learning_rate",):
            if not isinstance(args[name], (int, float)) or not math.isfinite(args[name]) or args[name] <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if type(args["gradient_accumulation_steps"]) is not int or args["gradient_accumulation_steps"] <= 0:
            raise ValueError("explicit positive gradient_accumulation_steps required")
        if type(args["seed"]) is not int:
            raise ValueError("explicit integer seed required")
        for name in ("num_train_epochs", "max_steps"):
            if name in args and (not isinstance(args[name], (int, float)) or not math.isfinite(args[name]) or args[name] <= 0):
                raise ValueError(f"explicit positive {name} required")
    def validate(self, config):
        self.validate_settings(config)
        assert_disjoint(config["train_file"], config["validation_file"])
        inspect_checkpoint(config["base_model"])

    def train(self, config):
        self.validate(config)
        import torch
        from torch.utils.data import Dataset
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration, Trainer, TrainingArguments
        from peft import LoraConfig, get_peft_model
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 CUDA training requires a supported GPU")
        output = Path(config["output_dir"])
        manifest = dict(config)
        manifest.pop("resume_from", None)
        train_path = Path(config["train_file"])
        val_path = Path(config["validation_file"])
        manifest["train_digest"] = digest(list(rows(train_path)))
        manifest["validation_digest"] = digest(list(rows(val_path)))
        manifest["checkpoint_metadata"] = inspect_checkpoint(config["base_model"])
        if (output / "model_artifact.json").exists():
            freeze(output / "training.json", manifest)
            return ModelArtifact(**read_json(output / "model_artifact.json"))
        if output.exists() and any(output.iterdir()) and not config.get("resume_from"):
            raise FileExistsError("training output exists; specify an explicit checkpoint to resume")
        freeze(output / "training.json", manifest)
        for dataset_path in (train_path, val_path):
            from ..datasets import validate_sample
            for sample in rows(dataset_path):
                validate_sample(sample, dataset_path.parent)
        processor = AutoProcessor.from_pretrained(config["base_model"], local_files_only=True)
        tokenizer = processor.tokenizer
        if any(tokenizer.convert_ids_to_tokens(tokenizer.convert_tokens_to_ids(t)) != t for t in TOKENS):
            raise ValueError("base tokenizer lacks expected action/thought special tokens; do not resize silently")
        model = Qwen3_5ForConditionalGeneration.from_pretrained(config["base_model"],
                dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa")
        model.config.use_cache = False
        # Full names avoid accidentally adapting ViT/merger/MTP or the output head.
        targets = [name for name, module in model.named_modules()
                   if isinstance(module, torch.nn.Linear) and "language_model.layers." in name
                   and "mtp" not in name.lower()]
        if not targets:
            raise ValueError("no supported language-model LoRA target modules")
        model = get_peft_model(model, LoraConfig(r=config["rank"], lora_alpha=config["alpha"],
                    lora_dropout=config["dropout"], target_modules=targets, task_type="CAUSAL_LM"))
        if config["training_args"].get("gradient_checkpointing"):
            model.enable_input_require_grads()
        write_json(output / "target_modules.json", targets)

        class Samples(Dataset):
            def __init__(self, path):
                self.values = list(rows(path))
                if not self.values:
                    raise ValueError("empty dataset")
            def __len__(self): return len(self.values)
            def __getitem__(self, index): return self.values[index]

        # Each split can live in a different standalone dataset directory.
        collators = {"train": CurrentTurnCollator(processor, train_path.parent, config["max_tokens"]),
                     "val": CurrentTurnCollator(processor, val_path.parent, config["max_tokens"])}
        train, val = Samples(train_path), Samples(val_path)
        # Tag records internally so Trainer's evaluation loader resolves the right root.
        for kind, dataset in (("train", train), ("val", val)):
            for value in dataset.values:
                value["_split"] = kind
        def collate(samples):
            encoded = collators[samples[0]["_split"]](samples)
            encoded['_exposure_tasks'] = [s.get('channel', 'unspecified') for s in samples]
            return encoded
        arguments = TrainingArguments(output_dir=str(output / "checkpoints"), bf16=True,
                fp16=False,
                remove_unused_columns=False, report_to=[], data_seed=config["training_args"]["seed"],
                **config["training_args"])
        class ExposureTrainer(Trainer):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.exposure = {}

            def compute_loss(self, model, inputs, *args, **kwargs):
                tasks = inputs.pop('_exposure_tasks')
                if model.training:
                    for task, labels in zip(tasks, inputs['labels']):
                        count = self.exposure.setdefault(task, {'samples': 0, 'supervised_tokens': 0})
                        count['samples'] += 1
                        count['supervised_tokens'] += int((labels[1:] != -100).sum().item())
                return super().compute_loss(model, inputs, *args, **kwargs)

        trainer = ExposureTrainer(model=model, args=arguments, train_dataset=train, eval_dataset=val,
                          data_collator=collate)
        # Per-process counts include actual forwards, including distributed padding
        # or repeated epochs. A resumed invocation is a separately identified segment.
        import uuid
        exposure_file = output / 'exposure' / f'{arguments.process_index}-{uuid.uuid4().hex}.json'
        completed = False
        try:
            result = trainer.train(resume_from_checkpoint=config.get("resume_from"))
            completed = True
        finally:
            write_json(exposure_file, {'tasks': trainer.exposure, 'global_step': trainer.state.global_step,
                       'resume_from': config.get('resume_from'), 'completed': completed,
                       'semantics': 'training forward attempts; current invocation; shifted non-masked labels'})
        write_json(output / "training_metrics.json", {**result.metrics,
                   'optimizer_steps': trainer.state.global_step})
        trainer.save_state()
        adapter = output / "adapter"
        trainer.save_model(str(adapter))
        processor.save_pretrained(adapter)
        artifact = ModelArtifact(config["base_model"], str(adapter.resolve()), None,
                                 manifest["train_digest"], config["revision"])
        write_json(output / "model_artifact.json", asdict(artifact))
        return artifact


def merge_adapter(artifact, destination):
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    from peft import PeftModel
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(artifact.base_model,
                dtype=torch.bfloat16, local_files_only=True)
    merged = PeftModel.from_pretrained(model, artifact.adapter).merge_and_unload()
    merged.save_pretrained(destination, safe_serialization=True)
    preserve_auxiliary_weights(artifact.base_model, destination)
    AutoProcessor.from_pretrained(artifact.base_model, local_files_only=True).save_pretrained(destination)
    # Preserve the original FP8 service's auxiliary vocabulary files when present.
    import shutil
    for name in ("draft_vocab.json", "generation_config.json"):
        source = Path(artifact.base_model) / name
        if source.is_file() and not (destination / name).exists():
            shutil.copy2(source, destination / name)
    result = ModelArtifact(artifact.base_model, artifact.adapter, str(destination.resolve()),
                           artifact.dataset_digest, artifact.revision)
    write_json(destination / "model_artifact.json", asdict(result))
    return result


def preserve_auxiliary_weights(base, destination):
    """Keep original inference-only tensors (notably MTP) ignored by HF's model.

    Process one original shard at a time. Missing keys are copied, never newly
    initialized; trained tensors in the merged model always take precedence.
    """
    import json
    import struct
    from safetensors import safe_open
    from safetensors.torch import save_file
    base, destination = Path(base), Path(destination)
    mapping, total_size = {}, 0
    for shard in destination.glob("*.safetensors"):
        with shard.open("rb") as stream:
            header = json.loads(stream.read(struct.unpack("<Q", stream.read(8))[0]))
        for key, entry in header.items():
            if key != "__metadata__":
                mapping[key] = shard.name
                total_size += entry["data_offsets"][1] - entry["data_offsets"][0]
    copied = []
    for index, shard in enumerate(sorted(base.glob("*.safetensors"))):
        with safe_open(shard, framework="pt", device="cpu") as reader:
            missing = [key for key in reader.keys() if key not in mapping]
            if not missing:
                continue
            tensors = {key: reader.get_tensor(key) for key in missing}
            name = f"model-aux-{index:05d}.safetensors"
            save_file(tensors, destination / name, metadata={"format": "pt"})
            for key, tensor in tensors.items():
                mapping[key] = name
                total_size += tensor.numel() * tensor.element_size()
            copied.extend(missing)
            del tensors
    if copied:
        # HF prefers model.safetensors over an index when both exist. Rename
        # that single-file export so both HF and the FP8 glob loader see extras.
        single = destination / "model.safetensors"
        if single.exists():
            name = "model-merged.safetensors"
            single.rename(destination / name)
            mapping = {key: name if value == "model.safetensors" else value for key, value in mapping.items()}
        write_json(destination / "model.safetensors.index.json", {
            "metadata": {"total_size": total_size}, "weight_map": mapping})
    write_json(destination / "preserved_auxiliary_keys.json", copied)
