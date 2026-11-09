import sys
from pathlib import Path
import unittest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class Tests(unittest.TestCase):
    def make(self):
        from model_serving.bf16_prefix import PrefixCache
        return PrefixCache()

    def test_reuses_only_exact_tokens_positions_and_images(self):
        cache = self.make()
        ids = torch.tensor([[1, 2, 3]])
        pos = torch.arange(3).view(1, 1, 3).expand(4, 1, 3)
        class KV:
            def get_seq_length(self): return 3
        cache.commit(KV(), ids, pos, ['old-image'])
        longer = torch.tensor([[1, 2, 3, 4, 5]])
        positions = torch.arange(5).view(1, 1, 5).expand(4, 1, 5)
        self.assertEqual(cache.match(longer, positions, ['old-image', 'new-image']), 3)
        self.assertEqual(cache.match(longer, positions, ['changed-image', 'new-image']), 0)
        self.assertEqual(cache.match(torch.tensor([[1, 9, 3, 4, 5]]), positions, ['old-image']), 0)
        changed = positions.clone(); changed[2, 0, 1] = 9
        self.assertEqual(cache.match(longer, changed, ['old-image']), 0)
        cache.clear()
        self.assertEqual(cache.match(longer, positions, ['old-image']), 0)

    def test_new_image_payload_excludes_cached_pixels(self):
        from model_serving.bf16_prefix import uncached_images
        pixels = torch.arange(12).reshape(6, 2)
        grids = torch.tensor([[1, 1, 2], [1, 2, 2]])
        selected = uncached_images({'pixel_values': pixels, 'image_grid_thw': grids}, 1)
        torch.testing.assert_close(selected['pixel_values'], pixels[2:])
        torch.testing.assert_close(selected['image_grid_thw'], grids[1:])

    def test_backend_exception_always_discards_recurrent_cache(self):
        from model_serving.bf16_server import HFBackend
        from types import SimpleNamespace
        from unittest.mock import patch
        backend = HFBackend.__new__(HFBackend)
        backend.prefix = self.make()
        backend.prefix.kv = object()
        backend.model = SimpleNamespace(model=SimpleNamespace(rope_deltas='stale'))
        with patch.object(backend, '_generate', side_effect=RuntimeError('preprocessing failed')):
            with self.assertRaises(RuntimeError):
                backend.generate([], 10, False)
        self.assertIsNone(backend.prefix.kv)
        self.assertIsNone(backend.model.model.rope_deltas)


if __name__ == '__main__': unittest.main()
