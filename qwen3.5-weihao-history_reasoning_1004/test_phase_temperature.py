import unittest
import torch
from phase_temperature import scale_target, commit_verified_phase


class PhaseTemperatureTests(unittest.TestCase):
    def test_boundaries_in_every_slot(self):
        for initial in (False, True):
            for boundary in (248080, 248081, 248077):
                for slot in range(4):
                    tokens = [42] * 4
                    tokens[slot] = boundary
                    expected = [initial] * slot + [boundary == 248080] * (4-slot)
                    logits = torch.arange(28, dtype=torch.float32).reshape(4, 7)
                    scaled, phases = scale_target(logits, torch.tensor(tokens), torch.tensor(initial), .6, 1.)
                    self.assertEqual(phases.tolist(), expected)
                    for i, phase in enumerate(expected):
                        torch.testing.assert_close(scaled[i], logits[i] / (.6 if phase else 1.))

    def test_rejected_delimiters_do_not_commit(self):
        for tokens in ([42, 248080, 42, 248081], [248080, 248081, 248080, 42]):
            _, phases = scale_target(torch.zeros(4, 5), torch.tensor(tokens), torch.tensor(False), .6, 1.)
            for accepts, count in (([0,1,1],0),([1,0,1],1),([1,1,0],2),([1,1,1],3)):
                state = torch.tensor(False)
                commit_verified_phase(state, phases, torch.tensor(accepts))
                self.assertEqual(state.item(), phases[count].item())

    def test_action_restored_and_default_unchanged(self):
        logits = torch.randn(4, 17)
        tokens = torch.tensor([248080, 12, 248081, 248077])
        result, phases = scale_target(logits, tokens, torch.tensor(False), .6, 1.)
        torch.testing.assert_close(result[2:], logits[2:])
        default, _ = scale_target(logits, tokens, torch.tensor(True), 1., 1.)
        torch.testing.assert_close(default, logits)

    def test_reasoning_top_p_only_and_after_temperature(self):
        logits = torch.tensor([[4., 3., 2., 1., 0.]]).repeat(4, 1)
        tokens = torch.tensor([248080, 42, 248081, 248077])
        result, phases = scale_target(logits, tokens, torch.tensor(False), .6, 1., .95)
        # T=.6 probabilities: .811, .153, .029, .0055, .001; keep first two.
        self.assertEqual((result[:2] > -1e29).tolist(), [[True, True, False, False, False]] * 2)
        torch.testing.assert_close(result[:2, :2], logits[:2, :2] / .6)
        torch.testing.assert_close(result[2:], logits[2:], rtol=0, atol=0)
        self.assertTrue(torch.isfinite(result).all())
        self.assertEqual(result.softmax(-1)[0, 2:].sum().item(), 0.)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_exact_sampler_with_masked_vocabulary_chunks(self):
        from spec_sampler_exact_parallel import lse, spec_sample_t4
        logits = torch.full((4, 248320), -30., device='cuda')
        logits[:, 245000] = 4.
        logits[:, 245001] = 3.
        tokens = torch.tensor([248080, 42, 42, 42], device='cuda')
        p, _ = scale_target(logits, tokens, torch.tensor(False, device='cuda'), .6, 1., .95)
        q = torch.zeros((3, 248320), device='cuda')
        drafts = torch.tensor([0, 1, 2], device='cuda')
        rand = torch.full((3,), -.5, device='cuda')
        normalizers, accepts = lse(p, q, drafts, rand)
        torch.testing.assert_close(normalizers[:, 0], torch.logsumexp(p[:3], -1))
        self.assertEqual(accepts.tolist(), [0, 0, 0])
        for seed in range(8):
            _, sampled = spec_sample_t4(p, q, drafts, rand, seed)
            self.assertTrue(all(x in (245000, 245001) for x in sampled.tolist()))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_graph_replay_and_rejection(self):
        logits = torch.randn(4, 17, device='cuda')
        tokens = torch.tensor([42, 248080, 42, 248081], device='cuda')
        accepts = torch.tensor([0,1,1], device='cuda')
        state = torch.tensor(False, device='cuda')
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                result, phases = scale_target(logits, tokens, state, .6, 1., .95)
                commit_verified_phase(state, phases, accepts)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result, phases = scale_target(logits, tokens, state, .6, 1., .95)
            commit_verified_phase(state, phases, accepts)
        for initial in (False, True):
            for count in range(4):
                state.fill_(initial)
                accepts.copy_(torch.tensor([int(i<count) for i in range(3)], device='cuda'))
                expected, expected_phases = scale_target(logits, tokens, state, .6, 1., .95)
                graph.replay()
                torch.testing.assert_close(result, expected)
                self.assertEqual(state.item(), expected_phases[count].item())


if __name__ == '__main__':
    unittest.main()
