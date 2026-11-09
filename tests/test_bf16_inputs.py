"""Real checkpoint processor parity without loading the 9B model or using CUDA."""
import base64
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from PIL import Image
from transformers import AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class InputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.processor = AutoProcessor.from_pretrained(
            '/public1/zed/Qwen3.5-9B-General-Game-Stage3', local_files_only=True)
        cls.urls = []
        cls.images = []
        for size, color in [((128, 96), 'red'), ((96, 160), 'blue'), ((128, 96), 'green')]:
            stream = io.BytesIO()
            Image.new('RGB', size, color).save(stream, format='JPEG')
            raw = stream.getvalue()
            cls.urls.append('data:image/jpeg;base64,' + base64.b64encode(raw).decode())
            cls.images.append(Image.open(io.BytesIO(raw)).convert('RGB'))

    def inputs(self):
        from model_serving.bf16_inputs import IncrementalInputs
        return IncrementalInputs(self.processor)

    def text(self, indices):
        from model_serving.bf16_server import generation_text
        return generation_text(self.processor, [{'role': 'system', 'content': 'collect dirt'}] +
            [message for i in indices for message in (
                {'role': 'user', 'content': [{'type': 'image_url', 'image_url': self.urls[i]}]},
                {'role': 'assistant', 'content': '<|action_start|>0 0 0<|action_end|>'})])

    def assert_reference(self, inputs, indices):
        ref = self.processor(text=[self.text(indices)],
            images=[self.images[i] for i in indices], return_tensors='pt')
        self.assertEqual(set(inputs), set(ref))
        for k in ref:
            torch.testing.assert_close(inputs[k], ref[k], rtol=0, atol=0, msg=k)
        return ref

    def test_warm_only_processes_new_image_and_preserves_full_text(self):
        state = self.inputs()
        self.assert_reference(state.prepare(self.text([0]), [self.urls[0]]), [0])
        with patch.object(state, '_process', wraps=state._process) as process:
            warm = state.prepare(self.text([0, 1]), self.urls[:2])
            self.assertEqual(process.call_args.args[0], self.urls[1:2])
        ref = self.processor(text=[self.text([0, 1])], images=self.images[:2], return_tensors='pt')
        for k in ('input_ids', 'attention_mask', 'mm_token_type_ids', 'image_grid_thw'):
            torch.testing.assert_close(warm[k], ref[k], rtol=0, atol=0)
        expected_pixels = self.processor.image_processor(
            [self.images[1]], return_tensors='pt')['pixel_values']
        torch.testing.assert_close(warm['pixel_values'], expected_pixels, rtol=0, atol=0)
        self.assertEqual(state.processed_images, 1)
        self.assertEqual(state.reused_images, 1)

    def test_replacement_compaction_reset_and_explicit_full_rebuild(self):
        state = self.inputs()
        state.prepare(self.text([0, 1]), self.urls[:2])
        for indices in ([2, 1], [1]):
            urls = [self.urls[i] for i in indices]
            self.assert_reference(state.prepare(self.text(indices), urls), indices)
            self.assertEqual(state.reused_images, 0)
        state.prepare(self.text([1, 2]), self.urls[1:])
        rebuilt = state.prepare(self.text([1, 2]), self.urls[1:], force_full=True)
        self.assert_reference(rebuilt, [1, 2])
        self.assertEqual(state.processed_images, 2)
        state.clear()
        self.assert_reference(state.prepare(self.text([1]), [self.urls[1]]), [1])
        self.assertEqual(state.reused_images, 0)

    def test_no_new_images_does_not_replay_pixels_and_text_only_works(self):
        state = self.inputs()
        state.prepare(self.text([0]), self.urls[:1])
        warm = state.prepare(self.text([0]), self.urls[:1])
        self.assertNotIn('pixel_values', warm)
        self.assertEqual(state.processed_images, 0)
        actual = state.prepare('plain text', [])
        ref = self.processor(text=['plain text'], return_tensors='pt')
        for k in ref:
            torch.testing.assert_close(actual[k], ref[k], rtol=0, atol=0)

    def test_backend_rebuilds_all_pixels_after_text_prefix_changes(self):
        from model_serving.bf16_server import HFBackend
        from model_serving.bf16_prefix import PrefixCache
        from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
        from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling
        if not all(hasattr(modeling, name) for name in ('causal_conv1d_fn', 'causal_conv1d_update',
                'chunk_gated_delta_rule', 'fused_recurrent_gated_delta_rule', 'FusedRMSNormGated')):
            self.skipTest('run tiny model in BF16 service environment with matching kernel API')
        torch.set_num_threads(1)
        tokenizer = self.processor.tokenizer
        token = tokenizer.convert_tokens_to_ids
        config = Qwen3_5Config(image_token_id=token('<|image_pad|>'),
            video_token_id=token('<|video_pad|>'), vision_start_token_id=token('<|vision_start|>'),
            vision_end_token_id=token('<|vision_end|>'),
            text_config=dict(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
                num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                head_dim=16, layer_types=['linear_attention', 'full_attention'],
                linear_num_key_heads=1, linear_num_value_heads=2,
                linear_key_head_dim=16, linear_value_head_dim=16,
                eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                rope_parameters={'rope_type': 'default', 'rope_theta': 10000.,
                    'partial_rotary_factor': 1., 'mrope_section': [2, 3, 3]}),
            vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2,
                patch_size=16, spatial_merge_size=2, temporal_patch_size=2,
                out_hidden_size=32, num_position_embeddings=16))
        with patch.multiple(modeling, causal_conv1d_fn=None, causal_conv1d_update=None,
                chunk_gated_delta_rule=None, fused_recurrent_gated_delta_rule=None,
                FusedRMSNormGated=None):
            model = Qwen3_5ForConditionalGeneration(config).eval()
        backend = HFBackend.__new__(HFBackend)
        backend.torch = torch
        backend.model = model
        backend.processor = self.processor
        backend.max_len = 8192
        backend.cache_mode = 'prefix'
        backend.prefix = PrefixCache()
        backend.incremental_inputs = self.inputs()
        messages = [{'role': 'system', 'content': 'collect dirt'},
            {'role': 'user', 'content': [{'type': 'image_url', 'image_url': self.urls[0]}]}]
        reply = backend.generate(messages, 1, True)
        self.assertEqual(reply, '<|thought_start|>')
        messages += [{'role': 'assistant', 'content': reply},
            {'role': 'user', 'content': [{'type': 'image_url', 'image_url': self.urls[1]}]}]
        backend.generate(messages, 1, True)
        self.assertGreater(backend.last_timings['cached_tokens'], 0)
        self.assertEqual(backend.last_timings['processed_images'], 1)
        self.assertEqual(backend.last_timings['prefill_images'], 1)
        messages[0]['content'] = 'a different instruction'
        backend.generate(messages, 1, True)
        self.assertEqual(backend.last_timings['cached_tokens'], 0)
        self.assertTrue(backend.last_timings['input_rebuilt'])
        self.assertEqual(backend.last_timings['processed_images'], 2)
        self.assertEqual(backend.last_timings['prefill_images'], 2)
        backend.reset_cache()
        self.assertEqual(backend.incremental_inputs.keys, [])


class SamplingTests(unittest.TestCase):
    def test_bf16_temperature_uses_original_scalar_rounding(self):
        from model_serving.bf16_inputs import PhaseSampling
        from types import SimpleNamespace
        tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda s: {
            '<|thought_start|>': 1, '<|thought_end|>': 2,
            '<|action_start|>': 3, '<|action_end|>': 4}[s])
        sample = PhaseSampling(tokenizer, 2, False)
        sample(torch.tensor([[9, 9]]), torch.zeros(1, 10, dtype=torch.bfloat16))
        scores = torch.linspace(-2, 2, 10, dtype=torch.bfloat16).unsqueeze(0)
        ref = scores / .6
        ordered, indices = ref.sort(descending=True)
        p = ordered.softmax(-1)
        ref = ref.scatter(1, indices, ordered.masked_fill(p.cumsum(-1) - p >= .95, -float('inf')))
        torch.testing.assert_close(sample(torch.tensor([[9, 9, 1]]), scores), ref, rtol=0, atol=0)

    def test_phase_sampling_matches_full_scan_through_multiple_boundaries(self):
        from model_serving.bf16_inputs import PhaseSampling
        from types import SimpleNamespace
        tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda s: {
            '<|thought_start|>': 1, '<|thought_end|>': 2,
            '<|action_start|>': 3, '<|action_end|>': 4}[s])
        for force in (False, True):
            sample = PhaseSampling(tokenizer, 2, force)
            generated = [1, 7, 8, 2, 3, 6, 1, 5, 4]
            for n in range(len(generated) + 1):
                ids = torch.tensor([[9, 9] + generated[:n]])
                scores = torch.linspace(-2, 2, 10).unsqueeze(0)
                ref = scores.clone()
                if not n and force:
                    ref.fill_(-float('inf')); ref[:, 1] = 0
                else:
                    phase = False
                    for token in generated[:n]:
                        if token == 1: phase = True
                        elif token in (2, 3, 4): phase = False
                    ref /= .6 if phase else 1.
                    if phase:
                        ordered, indices = ref.sort(descending=True)
                        remove = ordered.softmax(-1).cumsum(-1) - ordered.softmax(-1) >= .95
                        ref = ref.scatter(1, indices, ordered.masked_fill(remove, -float('inf')))
                torch.testing.assert_close(sample(ids, scores), ref, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
