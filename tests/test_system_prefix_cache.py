"""CPU checks for system snapshot ownership and in-place state restoration."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
import torch

path = (
    Path(__file__).resolve().parents[1]
    / "qwen3.5-weihao-history_reasoning_1004/system_prefix_cache.py"
)
spec = importlib.util.spec_from_file_location("system_prefix_cache", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Tests(unittest.TestCase):
    def test_snapshot_restores_state_without_replacing_buffers(self):
        ex = SimpleNamespace(
            stream_copy=SimpleNamespace(synchronize=lambda: None),
            kv={0: [torch.zeros(1, 20, 1), torch.zeros(1, 20, 1)]},
            dn={1: [torch.zeros(1), torch.zeros(1)]},
            mtp_kc=torch.zeros(1, 20, 1),
            mtp_vc=torch.zeros(1, 20, 1),
            kv_seq=torch.tensor([0]),
            mtp_seq=torch.tensor([0]),
        )
        ex.mtp_hidden_in = torch.tensor([3.0])
        ex.mtp_tok_in = torch.tensor([4])
        req = SimpleNamespace(pos=0, rope_pos=0)
        calls = []

        def prefill(req, ids, **kwargs):
            calls.append(ids[0].tolist())
            n = ids.shape[1]
            for t in ex.kv[0]:
                t[:, req.pos : req.pos + n, 0] = ids
            ex.dn[1][0].add_(ids.sum())
            ex.dn[1][1].add_(ids.sum() * 2)
            ex.mtp_kc[:, int(ex.mtp_seq.item()), 0] = ids.sum()
            ex.mtp_vc[:, int(ex.mtp_seq.item()), 0] = ids.sum() * 3
            req.pos += n
            req.rope_pos += n
            ex.kv_seq.fill_(req.pos)
            ex.mtp_seq.add_(1)
            return ex.dn[1][0].clone(), None

        ex.prefill = prefill
        ids = torch.tensor([[1, 2, 3, 4]])
        cache = module.SystemPrefixCache()
        pointer = ex.kv[0][0].data_ptr()
        expected, _ = cache.prefill(ex, req, ids, system_tokens=2)
        prefix_snapshot = cache.snapshot["dn"][1][0].clone()
        ex.dn[1][0].fill_(999)
        ex.dn[1][1].fill_(999)
        ex.kv[0][0].fill_(999)
        ex.mtp_hidden_in.fill_(77)
        ex.mtp_tok_in.fill_(88)
        ex.kv_seq.zero_()
        ex.mtp_seq.zero_()
        req.pos = req.rope_pos = 0
        actual, _ = cache.prefill(ex, req, ids, system_tokens=2)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(ex.mtp_hidden_in.item(), 0.0)
        self.assertEqual(ex.mtp_tok_in.item(), 0)
        self.assertTrue(cache.last["hit"])
        self.assertEqual(cache.last["saved_tokens"], 2)
        self.assertEqual(calls, [[1, 2], [3, 4], [3, 4]])
        self.assertEqual(pointer, ex.kv[0][0].data_ptr())
        torch.testing.assert_close(cache.snapshot["dn"][1][0], prefix_snapshot)
        req.pos = req.rope_pos = 0
        ex.kv_seq.zero_()
        ex.mtp_seq.zero_()
        cache.prefill(ex, req, torch.tensor([[5, 6, 7]]), system_tokens=2)
        self.assertFalse(cache.last["hit"])

    def test_control_boundary_excludes_images_and_missing_or_late_anchor(self):
        ids = torch.tensor([[1, 2, 3, 90, 99, 99, 91]])
        anchor = '{"segment_guidance": null}'
        user = {"role": "user", "content": [{"type": "text", "text": anchor},
                                                {"type": "image_url", "image_url": "frame"}]}
        self.assertEqual(module.control_prefix_tokens([user], ids, anchor, 90), 3)
        self.assertEqual(module.control_prefix_tokens([user], ids, None, 90), 0)
        earlier = {"role": "user", "content": [{"type": "image_url", "image_url": "old"}]}
        self.assertEqual(module.control_prefix_tokens([earlier, user], ids, anchor, 90), 0)

    def test_guidance_snapshot_reuses_only_matching_text_prefix(self):
        cache = module.SystemPrefixCache()
        req = SimpleNamespace(pos=0, rope_pos=0)
        ex = SimpleNamespace(prefill=None, stream_copy=SimpleNamespace(synchronize=lambda:None),
            kv={0:[torch.zeros(1,32,1),torch.zeros(1,32,1)]},
            dn={0:[torch.zeros(1),torch.zeros(1)]}, mtp_kc=torch.zeros(1,32,1),
            mtp_vc=torch.zeros(1,32,1), kv_seq=torch.tensor(0), mtp_seq=torch.tensor(0))
        calls=[]
        def prefill(req, ids, **kwargs):
            calls.append(ids.tolist()[0])
            ex.dn[0][0].add_(ids.sum())
            req.pos += ids.shape[1]; req.rope_pos=req.pos;ex.kv_seq.fill_(req.pos)
            return ex.dn[0][0].clone(), None
        ex.prefill=prefill
        def run(tokens):
            req.pos=req.rope_pos=0;ex.kv_seq.zero_();ex.mtp_seq.zero_()
            return cache.prefill(ex,req,torch.tensor([tokens]),system_tokens=2,control_tokens=4)[0]
        first=run([1,2,3,4,9,10]); calls.clear()
        second=run([1,2,3,4,9,10])
        torch.testing.assert_close(first,second)
        self.assertEqual(calls,[[9,10]])
        self.assertTrue(cache.last['control_hit']);self.assertEqual(cache.last['saved_tokens'],4)
        calls.clear();run([1,2,5,6,9,10])
        self.assertEqual(calls,[[5,6],[9,10]])
        self.assertFalse(cache.last['control_hit']);self.assertEqual(cache.last['saved_tokens'],2)


if __name__ == "__main__":
    unittest.main()
