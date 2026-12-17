"""Reviewed current-turn supervision in portable messages+images format."""
import copy
import hashlib
import json
import re
from pathlib import Path
from .storage import rows, within, write_json

TOKENS = ("<|action_start|>", "<|action_end|>", "<|action_sep|>",
          "<|thought_start|>", "<|thought_end|>")


def validate_sample(sample, root):
    if sample.get('loss_mode', 'current_turn') not in ('current_turn', 'action_only'):
        raise ValueError('unsupported supervision mode')
    messages, images = sample["messages"], sample["images"]
    if not messages or messages[-1]["role"] != "assistant" or not messages[-1]["content"]:
        raise ValueError("sample must end in a nonempty reviewed assistant target")
    if any(m["role"] not in ("system", "user", "assistant") or
           not isinstance(m["content"], str) for m in messages):
        raise ValueError("messages must contain only supported role/text fields")
    if sum(m["content"].count("<image>") for m in messages) != len(images):
        raise ValueError("image placeholders and ordered image paths differ")
    if any("<image>" in m["content"] for m in messages if m["role"] != "user"):
        raise ValueError("images are allowed only in observation messages")
    for image in images:
        if not within(root, image).is_file():
            raise ValueError(f"missing image: {image}")
    if sample.get("target_message") != len(messages) - 1:
        raise ValueError("only the current assistant message is supervised")
    return sample


def export_reviewed(episode, review, destination):
    """Explicit positive review is necessary; rollout-level success is insufficient."""
    episode, destination = Path(episode), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    records = {r["observation_index"]: r for r in rows(episode / "execution.jsonl")
               if "observation_index" in r and "event" not in r}
    output = []
    for decision in review["segments"]:
        if decision["verdict"] != "correct":
            continue
        record = records[decision["observation_index"]]
        if (record.get("execution_status") != "executed" or record.get("error_phase") or
                record.get("fallback") or record.get("adapter", {}).get("executed_ticks") != 4):
            raise ValueError("reviewed target was not fully and validly executed")
        if not record.get("context_verified"):
            raise ValueError("exact online context is not available; recollect with context capture")
        messages = copy.deepcopy(record["training_messages"])
        images = list(record["training_images"])
        target = record["raw_output"]
        from .rollouts import legacy_imports
        legacy_imports()
        from eval.minecraft.actions import parse_minecraft_output
        parse_minecraft_output(target, "v2")
        if "<|thought_start|>" in target and not decision.get("thought_correct", False):
            raise ValueError("thought-containing target needs explicit thought review")
        instruction = decision["training_instruction"]
        if not instruction.strip():
            raise ValueError("training instruction is required")
        # A reviewer must authorize the whole transformed context, not merely
        # replacing the last reminder while leaving earlier hints in history.
        if decision.get("messages") is not None:
            if not decision.get("context_reviewed"):
                raise ValueError("instruction conversion requires reviewed causal context")
            messages = copy.deepcopy(decision["messages"])
            images = list(decision["images"])
            if not set(images) <= set(record["training_images"]):
                raise ValueError("instruction conversion introduced an image unavailable at decision time")
        elif instruction != record["instruction"]:
            raise ValueError("changed instruction requires an explicitly reviewed messages context")
        messages.append({"role": "assistant", "content": target})
        sample = {"messages": messages, "images": images, "target_message": len(messages) - 1,
                  "game": "minecraft", "channel": review["channel"],
                  "source": {"episode": episode.name, "group": review["split_group"],
                             "observation_index": record["observation_index"],
                             "instruction": instruction, "review_revision": review["revision"]}}
        validate_sample(sample, episode)
        output.append(sample)
    if not output:
        raise ValueError("no reviewed usable samples")
    # Copy referenced images into a standalone dataset; never reference outside it.
    destination.mkdir(parents=True)
    for sample in output:
        copied = []
        for relative in sample["images"]:
            content = within(episode, relative).read_bytes()
            name = "images/" + hashlib.sha256(content).hexdigest() + Path(relative).suffix
            image = destination / name
            image.parent.mkdir(exist_ok=True)
            if not image.exists():
                image.write_bytes(content)
            copied.append(name)
        sample["images"] = copied
    with (destination / "samples.jsonl").open("w", encoding="utf-8") as stream:
        for sample in output:
            stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
    write_json(destination / "manifest.json", {"schema": 1, "samples": len(output),
               "review": review, "source_episode": str(episode.resolve())})
    return output


def assert_disjoint(*datasets):
    seen = set()
    for dataset in datasets:
        groups = {r["source"]["group"] for r in rows(dataset)}
        if groups & seen:
            raise ValueError("scene/source group leaks across dataset splits")
        seen.update(groups)


def processor_messages(messages):
    result = []
    for message in messages:
        parts = re.split("(<image>)", message["content"])
        content = [{"type": "image"} if part == "<image>" else {"type": "text", "text": part}
                   for part in parts if part]
        result.append({"role": message["role"], "content": content})
    return result


def supervision_labels(full_ids, prefix_ids, attention_mask=None):
    """Exact token-prefix mask, including only the current assistant and its EOS."""
    boundary = len(prefix_ids)
    if full_ids[:boundary] != prefix_ids:
        raise ValueError("chat template prefix is not token-aligned; refusing approximate loss mask")
    labels = [-100] * boundary + full_ids[boundary:]
    if attention_mask is not None:
        if len(attention_mask) != len(labels):
            raise ValueError("attention mask length differs")
        labels = [label if valid else -100 for label, valid in zip(labels, attention_mask)]
    if not any(label != -100 for label in labels[1:]):
        raise ValueError("sample contains no supervised next-token targets")
    return labels


def mask_action_labels(labels, ids, start_id, end_id):
    """Mask unreviewed thought/text while preserving its causal conditioning."""
    starts = [i for i, (value, label) in enumerate(zip(ids, labels))
              if value == start_id and label != -100]
    ends = [i for i, (value, label) in enumerate(zip(ids, labels))
            if value == end_id and label != -100]
    if len(starts) != 1 or len(ends) != 1 or starts[0] >= ends[0]:
        raise ValueError('action-only supervision requires one ordered action span')
    return [label if starts[0] <= i <= ends[0] else -100 for i, label in enumerate(labels)]


class CurrentTurnCollator:
    """Causal multi-image batches, with no padding loss or silent truncation."""
    def __init__(self, processor, root, max_tokens):
        self.processor, self.root, self.max_tokens = processor, Path(root), max_tokens

    def __call__(self, samples):
        import torch
        from PIL import Image
        if len(samples) > 1:
            return self._batch(samples)
        sample = validate_sample(samples[0], self.root)
        messages = processor_messages(sample["messages"])
        full = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        # Match both existing services exactly: their checkpoint chat template
        # formats retained turns, then the assistant header is appended manually.
        # add_generation_prompt=True can insert an unwanted native <think> prefix.
        prefix = self.processor.apply_chat_template(messages[:-1], tokenize=False,
                                                   add_generation_prompt=False) + '<|im_start|>assistant\n'
        images = []
        for path in sample["images"]:
            with Image.open(within(self.root, path)) as image:
                images.append(image.convert("RGB"))
        kwargs = {"images": images} if images else {}
        encoded = self.processor(text=[full], return_tensors="pt", add_special_tokens=False, **kwargs)
        prefix_encoded = self.processor(text=[prefix], return_tensors="pt", add_special_tokens=False, **kwargs)
        ids, prefix_ids = encoded["input_ids"], prefix_encoded["input_ids"]
        if ids.shape[-1] > self.max_tokens:
            raise ValueError(f"sample exceeds configured context: {ids.shape[-1]} > {self.max_tokens}")
        attention = encoded.get("attention_mask")
        labels = supervision_labels(ids[0].tolist(), prefix_ids[0].tolist(),
                                    attention[0].tolist() if attention is not None else None)
        if sample.get('loss_mode') == 'action_only':
            labels = mask_action_labels(labels, ids[0].tolist(),
                        self.processor.tokenizer.convert_tokens_to_ids('<|action_start|>'),
                        self.processor.tokenizer.convert_tokens_to_ids('<|action_end|>'))
        encoded["labels"] = torch.tensor([labels], dtype=ids.dtype)
        return encoded

    def _batch(self, samples):
        import torch
        from PIL import Image
        texts, prefixes, all_images = [], [], []
        for sample in samples:
            validate_sample(sample, self.root)
            messages = processor_messages(sample["messages"])
            texts.append(self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False))
            prefix = self.processor.apply_chat_template(messages[:-1], tokenize=False,
                         add_generation_prompt=False) + '<|im_start|>assistant\n'
            images = []
            for path in sample["images"]:
                with Image.open(within(self.root, path)) as image:
                    images.append(image.convert("RGB"))
            kwargs = {"images": images} if images else {}
            prefixes.append(self.processor(text=[prefix], return_tensors="pt", add_special_tokens=False,
                                            **kwargs)["input_ids"][0].tolist())
            all_images.extend(images)
        kwargs = {"images": all_images} if all_images else {}
        encoded = self.processor(text=texts, return_tensors="pt", padding=True,
                                 add_special_tokens=False, **kwargs)
        ids, masks = encoded["input_ids"], encoded["attention_mask"]
        if ids.shape[-1] > self.max_tokens:
            raise ValueError("batch exceeds explicitly configured context; no automatic truncation")
        labels = []
        for sample, row, mask, prefix in zip(samples, ids.tolist(), masks.tolist(), prefixes):
            unpadded = [token for token, valid in zip(row, mask) if valid]
            target_labels = supervision_labels(unpadded, prefix)
            if sample.get('loss_mode') == 'action_only':
                target_labels = mask_action_labels(target_labels, unpadded,
                            self.processor.tokenizer.convert_tokens_to_ids('<|action_start|>'),
                            self.processor.tokenizer.convert_tokens_to_ids('<|action_end|>'))
            targets = iter(target_labels)
            labels.append([next(targets) if valid else -100 for valid in mask])
        encoded["labels"] = torch.tensor(labels, dtype=ids.dtype)
        return encoded
