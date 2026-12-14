"""Real gradient/adapter tests. Skipped explicitly when training extras are absent."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

AVAILABLE = all(importlib.util.find_spec(name) for name in ("torch", "peft", "transformers"))


@unittest.skipUnless(AVAILABLE, "requires torch, transformers and peft; no mock gradient verification")
class GradientTests(unittest.TestCase):
    def test_current_turn_collator_and_lora_update_reload_merge(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        from peft import LoraConfig, PeftModel, get_peft_model
        from actrethink.datasets import CurrentTurnCollator

        class Processor:
            # Stable tiny tokenization isolates genuine collator/gradient behavior
            # from downloading a target Qwen checkpoint in unit tests.
            def apply_chat_template(self, messages, **kwargs):
                if kwargs.get("add_generation_prompt"):
                    raise AssertionError("must match the service's explicit assistant header")
                return "prefix-target" if messages[-1]["role"] == "assistant" else "prefix"
            def __call__(self, text, return_tensors, **kwargs):
                ids = [1, 2, 3, 4, 5] if text == ["prefix-target"] else [1, 2, 3]
                return {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones((1, len(ids)), dtype=torch.long)}

        config = LlamaConfig(vocab_size=16, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)
        torch.manual_seed(7)
        base = LlamaForCausalLM(config)
        initial = {k: v.clone() for k, v in base.state_dict().items()}
        model = get_peft_model(base, LoraConfig(r=2, lora_alpha=2,
                    target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
        sample = {"messages": [{"role": "user", "content": "goal"},
                               {"role": "assistant", "content": "action"}],
                  "images": [], "target_message": 1}
        with tempfile.TemporaryDirectory() as directory:
            batch = CurrentTurnCollator(Processor(), directory, 5)([sample])
            self.assertEqual(batch["labels"].tolist(), [[-100, -100, -100, 4, 5]])
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01)
            loss = model(**batch).loss
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters() if p.requires_grad))
            self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))
            optimizer.step()
            model.eval()
            expected = model(**batch).logits.detach()
            model.save_pretrained(directory)
            fresh = LlamaForCausalLM(config)
            fresh.load_state_dict(initial)
            loaded = PeftModel.from_pretrained(fresh, directory).eval()
            torch.testing.assert_close(expected, loaded(**batch).logits)
            merged = loaded.merge_and_unload().eval()
            torch.testing.assert_close(expected, merged(**batch).logits)
            with self.assertRaises(ValueError): CurrentTurnCollator(Processor(), directory, 4)([sample])

    def test_inference_only_weights_survive_export(self):
        import json
        import torch
        from safetensors import safe_open
        from safetensors.torch import save_file
        from actrethink.training.lora import preserve_auxiliary_weights
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base, merged = root / "base", root / "merged"
            base.mkdir(); merged.mkdir()
            save_file({"trained": torch.zeros(2), "mtp.weight": torch.ones(2)}, base / "model.safetensors")
            save_file({"trained": torch.full((2,), 7.)}, merged / "model.safetensors")
            preserve_auxiliary_weights(base, merged)
            index = json.loads((merged / "model.safetensors.index.json").read_text())
            self.assertFalse((merged / "model.safetensors").exists())
            for key, name in index["weight_map"].items():
                with safe_open(merged / name, framework="pt") as reader:
                    torch.testing.assert_close(reader.get_tensor(key), torch.ones(2) * (7 if key == "trained" else 1))


if __name__ == "__main__": unittest.main()
