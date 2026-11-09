"""CPU correctness using the real tiny multimodal + recurrent Qwen3.5 model."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import torch
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
    from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling
    AVAILABLE = all(hasattr(modeling, name) for name in (
        'causal_conv1d_fn', 'causal_conv1d_update', 'chunk_gated_delta_rule',
        'fused_recurrent_gated_delta_rule', 'FusedRMSNormGated'))
except ImportError:
    AVAILABLE = False


@unittest.skipUnless(AVAILABLE, 'run in BF16 service environment with matching Qwen3.5 kernel API')
class Tests(unittest.TestCase):
    def test_new_image_continuation_matches_full_generation(self):
        from model_serving.bf16_prefix import PrefixCache, full_positions, uncached_images
        torch.manual_seed(123)
        torch.set_num_threads(1)
        config = Qwen3_5Config(image_token_id=90, video_token_id=89,
            vision_start_token_id=91, vision_end_token_id=92,
            text_config=dict(vocab_size=100, hidden_size=32, intermediate_size=64,
                num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                head_dim=16, layer_types=['linear_attention', 'full_attention'],
                linear_num_key_heads=1, linear_num_value_heads=2,
                linear_key_head_dim=16, linear_value_head_dim=16,
                eos_token_id=98, pad_token_id=0,
                rope_parameters={'rope_type': 'default', 'rope_theta': 10000.,
                                 'partial_rotary_factor': 1., 'mrope_section': [2, 3, 3]}),
            vision_config=dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2,
                patch_size=2, spatial_merge_size=2, temporal_patch_size=1,
                out_hidden_size=32, num_position_embeddings=16))
        # Real CPU reference kernels instead of optional CUDA-only FLA kernels.
        with patch.multiple(modeling, causal_conv1d_fn=None, causal_conv1d_update=None,
                            chunk_gated_delta_rule=None, fused_recurrent_gated_delta_rule=None,
                            FusedRMSNormGated=None):
            model = Qwen3_5ForConditionalGeneration(config).eval()
        first = {'input_ids': torch.tensor([[1, 91, 90, 90, 90, 90, 92, 2]]),
                 'attention_mask': torch.ones(1, 8, dtype=torch.long),
                 'mm_token_type_ids': torch.tensor([[0, 0, 1, 1, 1, 1, 0, 0]]),
                 'pixel_values': torch.randn(16, 12), 'image_grid_thw': torch.tensor([[1, 4, 4]])}
        positions, delta = full_positions(model, first)
        self.assertNotEqual(delta.item(), 0)
        self.assertFalse(torch.equal(positions[2], positions[3]))
        with torch.inference_mode():
            one = model.generate(**first, position_ids=positions, do_sample=False,
                                 max_new_tokens=2, return_dict_in_generate=True)
        count = one.past_key_values.get_seq_length()
        extra = positions[..., -1:] + torch.arange(1, count - 8 + 1).view(1, 1, -1)
        cache = PrefixCache()
        cache.commit(one.past_key_values, one.sequences[:, :count],
                     torch.cat([positions, extra], dim=-1), ['image-A'])
        ids = torch.cat([one.sequences, torch.tensor([[97, 3, 91, 90, 90, 90, 90, 92, 4]])], dim=-1)
        second = {'input_ids': ids, 'attention_mask': torch.ones_like(ids),
                  'mm_token_type_ids': (ids == 90).long(),
                  'pixel_values': torch.cat([first['pixel_values'], torch.randn(16, 12)]),
                  'image_grid_thw': torch.tensor([[1, 4, 4], [1, 4, 4]])}
        positions2, delta2 = full_positions(model, second)
        self.assertEqual(cache.match(ids, positions2, ['image-A', 'image-B']), count)
        warm = uncached_images(second, 1)
        model.model.rope_deltas = delta2
        with torch.inference_mode():
            continued = model.generate(**warm, position_ids=positions2, past_key_values=cache.kv,
                do_sample=False, max_new_tokens=2, return_dict_in_generate=True, output_scores=True)
            reference = model.generate(**second, position_ids=positions2,
                do_sample=False, max_new_tokens=2, return_dict_in_generate=True, output_scores=True)
        self.assertTrue(torch.equal(continued.sequences, reference.sequences))
        for a, b in zip(continued.scores, reference.scores):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)


if __name__ == '__main__': unittest.main()
