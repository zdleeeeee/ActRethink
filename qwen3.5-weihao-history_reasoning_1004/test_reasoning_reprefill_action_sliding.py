"""CPU regressions for a protected rebuilt thought prefix and sliding actions."""
import ast
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_reasoning_sliding as fixture

ns = fixture._SERVER_NS


class ActionSlidingTests(unittest.TestCase):
    def setUp(self):
        self.helper = fixture.ServerSlidingTests()
        self.helper.setUp()
        ns.update(_context_scheme='reasoning_reprefill_action_sliding',
                  _action_window_frames=120, _force_thinking_steps=-1)
        self.state = self.helper.state
        self.executor = self.helper.executor

    def seed_prefix(self):
        self.helper.record(0, text='plan')
        self.assertTrue(ns['_advance_context_window']())
        # A full cold prefill splits history and its first action into two
        # buckets. Different KV/RoPE spans model an image-bearing history.
        self.state.context_initialized = True
        self.state.system_prefix = 10
        self.state.turn_kv_counts = [80]
        self.state.turn_rope_counts = [30]
        self.state.turn_mtp_counts = [0]
        self.state.req.pos = self.executor.kv_seq.value = 90
        self.state.req.rope_pos = 40

    def test_window_120_slides_indefinitely_and_new_thought_reprefills(self):
        self.seed_prefix()
        for frame in range(1, 301):
            prefill, _, _, evicted, cold = ns['_prepare_chat'](self.helper.requests(frame))
            self.assertFalse(cold)
            self.assertEqual(prefill, [fixture.user(frame)])
            self.assertEqual(evicted, int(frame > 120))
            self.helper.record(frame)
            self.assertFalse(ns['_advance_context_window']())
            self.assertEqual(len(self.state.reasoning_context.continuous) // 2, min(frame, 120))
            self.assertEqual(self.state.history[2], fixture.user(max(1, frame - 119)))
            self.assertEqual(self.state.turn_kv_counts[0], 80)
            self.assertEqual(self.state.turn_rope_counts[0], 30)
            self.assertEqual(self.state.turn_mtp_counts[0], 0)
            self.assertEqual(self.executor.resets, 1)
        self.assertEqual(len(self.executor.evictions), 180)
        self.assertTrue(all(e[0] == 90 for e in self.executor.evictions))
        self.helper.record(301, text='new plan')
        self.assertTrue(ns['_advance_context_window']())
        self.assertEqual(self.state.req.pos, 0)
        self.assertEqual(self.state.reasoning_context.continuous, [])
        messages, images, _, _, cold = ns['_prepare_chat'](self.helper.requests(302))
        self.assertTrue(cold)
        self.assertEqual(messages[1:-1], fixture.pair(0, fixture.thought(0, 'plan'))
                         + fixture.pair(301, fixture.thought(301, 'new plan')))
        self.assertEqual(len(images), 3)

    def test_one_frame_window_cancels_evicted_pending_tail(self):
        ns['_action_window_frames'] = 1
        self.seed_prefix()
        self.helper.record(1)
        self.state.pending_closed_by_reply = True
        _, _, _, evicted, cold = ns['_prepare_chat'](self.helper.requests(2))
        self.assertEqual(evicted, 1)
        self.assertFalse(cold)
        self.assertEqual(self.state.turn_kv_counts, [80])
        self.assertFalse(self.state.pending_close)
        self.assertIsNone(self.state.pending_tail)
        self.assertFalse(self.state.pending_closed_by_reply)
        self.assertEqual(self.state.req.pos, 90)

    def test_duplicate_thought_and_forcing_interval_do_not_reset_window(self):
        ns.update(_action_window_frames=2, _force_thinking_steps=2)
        self.seed_prefix()
        for frame in range(1, 8):
            ns['_prepare_chat'](self.helper.requests(frame))
            self.helper.record(frame, text='plan')
            self.assertFalse(ns['_advance_context_window']())
        self.assertEqual(len(self.state.reasoning_context.continuous) // 2, 2)
        self.assertEqual(self.executor.resets, 1)
        self.assertIsNone(self.state.reasoning_context.continuous_limit)

    def test_without_reasoning_history_first_action_is_evictable(self):
        ns.update(_action_window_frames=2, _reasoning_history_rounds=0)
        for frame in range(6):
            ns['_prepare_chat'](self.helper.requests(frame))
            self.helper.record(frame)
            ns['_advance_context_window']()
        self.assertEqual(self.state.history, fixture.pair(4) + fixture.pair(5))
        self.assertEqual(len(self.state.turn_kv_counts), 2)
        self.assertTrue(all(e[0] == 10 for e in self.executor.evictions))
        self.assertEqual(self.executor.resets, 0)

    def test_capacity_pressure_slides_multiple_actions_without_reset(self):
        self.seed_prefix()
        for frame in range(1, 4):
            self.helper.record(frame)
        self.executor.max_len = 200
        seen = []

        def run(messages, max_tokens, parse_ms):
            ns['_prepare_chat'](messages)
            seen.append(len(self.state.reasoning_context.continuous) // 2)
            ns['_check_capacity'](100)
            return 'ok', {}

        with patch.dict(ns, _run_turn=run, _stateless=False):
            self.assertEqual(ns['_handle_chat'](self.helper.requests(4), 10), ('ok', {}))
        self.assertEqual(seen, [3, 2, 1, 0])
        self.assertEqual(self.executor.resets, 1)
        self.assertEqual(self.state.turn_kv_counts, [80])
        with self.assertRaises(ns['HTTPException']) as caught:
            ns['_check_capacity'](111)
        self.assertEqual(caught.exception.status_code, 507)

    def test_cold_prefill_splits_expanded_history_prefix_from_current_frame(self):
        self.helper.record(0, text='plan')
        ns['_advance_context_window']()
        self.state.system_prefix = 10
        # Prefix: 10 system tokens + 5 history tokens, with a 2x3 image
        # expanded from one placeholder. Its 6 visual tokens span 3 positions.
        raw_prefix = list(range(10)) + [90, 99, 91, 20, 21]
        expanded = list(range(10)) + [90] + [99] * 6 + [91, 20, 21]
        ids = SimpleNamespace(_cpu_token_ids=expanded + [30, 31], shape=(1, 22))
        processor = SimpleNamespace(
            apply_chat_template=lambda messages, **kwargs: 'prefix',
            tokenizer=lambda text, **kwargs: SimpleNamespace(input_ids=raw_prefix))
        calls = []
        def prefill(req, token_ids, **kwargs):
            calls.append(token_ids)
            return 'logits', 'draft'
        self.executor.prefill = prefill
        with patch.dict(ns, _processor=processor, infer=SimpleNamespace(IMAGE_TOKEN_ID=99), _ms=2):
            result = ns['_prefill_action_sliding'](self.helper.requests(1), ids, None,
                                                  SimpleNamespace(_cpu_grid=[[1, 4, 6]]))
        self.assertEqual(result, ('logits', 'draft'))
        self.assertEqual(calls, [ids])
        self.assertEqual(self.state.turn_kv_counts, [10])
        self.assertEqual(self.state.turn_rope_counts, [7])
        self.assertEqual(self.state.turn_mtp_counts, [0])

    def test_startup_window_is_independent_of_force_thinking(self):
        runner = fixture.StartupArgumentsTests()
        for args, expected in [([], 120), (['--action-window-frames', '7'], 7)]:
            startup = runner.run_main(['--context-scheme', 'reasoning_reprefill_action_sliding',
                                      '--force-thinking-steps', '30', *args])
            self.assertEqual(startup['action_window_frames'], expected)
            self.assertEqual(startup['continuous_frame_limit'], expected)
            self.assertEqual(startup['force_thinking_steps'], 30)

    def test_nonstreaming_cold_bucket_excludes_rebuilt_prefix(self):
        self.helper.record(0, text='plan')
        ns['_advance_context_window']()
        node = next(n for n in fixture._SERVER_TREE.body
                    if getattr(n, 'name', None) == '_run_turn')
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'server.py', 'exec'), ns)

        def prefill(*args, **kwargs):
            # Real prefill helper records only the protected prefix; run_turn
            # must book the remainder as the current action, including MTP.
            self.state.turn_kv_counts = [80]
            self.state.turn_rope_counts = [30]
            self.state.turn_mtp_counts = [0]
            self.state.req.pos = self.executor.kv_seq.value = 190
            self.state.req.rope_pos = 80
            self.state.context_initialized = True
            return fixture.action(1), 190, dict(
                started_thinking=False, net_rope=80, carried_prev=0, net_mtp=8)

        with patch.dict(ns, _prefill_and_decode=prefill,
                        _should_force_thinking=lambda: False,
                        _record_thinking_result=lambda started: None,
                        _account_pending_close=lambda kv, rope, carried: (kv, rope),
                        time=SimpleNamespace(time=lambda: 100., perf_counter=lambda: 1.)):
            reply, _ = ns['_run_turn'](self.helper.requests(1), 32, 0.)
            ns['_record_history'](fixture.user(1), reply)
        self.assertEqual(self.state.turn_kv_counts, [80, 100])
        self.assertEqual(self.state.turn_rope_counts, [30, 40])
        self.assertEqual(self.state.turn_mtp_counts, [0, 8])
        ns['_slide_oldest_action']()
        self.assertEqual(self.state.req.pos, 90)

    @patch.dict('os.environ', {'FUSED_SLIDING': '0'})
    def test_numeric_sliding_preserves_prefix_and_rotates_only_actions(self):
        import torch
        tree = ast.parse(Path(__file__).with_name('infer.py').read_text())
        cls = next(n for n in tree.body if getattr(n, 'name', None) == 'GraphExecutor')
        methods = [n for n in cls.body if getattr(n, 'name', None) in (
            '_apply_rope_shift', '_spinback_factors', '_spin_back',
            'evict_mtp_span', 'evict_turn_span')]
        module = ast.Module(body=[ast.ClassDef(name='Executor', bases=[], keywords=[],
                                              body=methods, decorator_list=[])], type_ignores=[])
        numeric = dict(torch=torch, os=os, DEVICE='cpu', DTYPE=torch.float64,
                       ROT_DIMS=4, RUNTIME_THETA=10000.)
        exec(compile(ast.fix_missing_locations(module), 'infer.py', 'exec'), numeric)
        self.seed_prefix()
        ex = numeric['Executor']()
        ex.kv_seq = torch.tensor(90)
        ex.mtp_seq = torch.tensor(0)
        ex.kv = {0: (torch.zeros(1, 256, 1, 4, dtype=torch.float64),
                     torch.zeros(1, 256, 1, 4, dtype=torch.float64))}
        ex.mtp_kc = torch.zeros(1, 256, 1, 4, dtype=torch.float64)
        ex.mtp_vc = ex.mtp_kc.clone()
        ex.kv[0][0][:, :90] = 123.
        freq = torch.tensor([1., .01, 1., .01], dtype=torch.float64)
        def key(pos):
            return (torch.tensor([1., 2., 3., 4.]) * (pos * freq).cos()
                    + torch.tensor([-3., -4., 1., 2.]) * (pos * freq).sin())
        with patch.dict(ns, _executor=ex, _action_window_frames=3):
            for frame in range(1, 16):
                ns['_prepare_chat'](self.helper.requests(frame))
                pos, rope = self.state.req.pos, self.state.req.rope_pos
                for row in range(7):
                    ex.kv[0][0][0, pos + row, 0] = key(rope + min(row, 2))
                    ex.kv[0][1][0, pos + row, 0] = frame
                mtp = ex.mtp_seq.item()
                ex.mtp_kc[0, mtp, 0] = key(rope)
                ex.mtp_vc[0, mtp, 0] = frame
                ex.kv_seq += 7
                ex.mtp_seq += 1
                self.state.req.pos += 7
                self.state.req.rope_pos += 3
                self.state.turn_kv_counts.append(7)
                self.state.turn_rope_counts.append(3)
                self.state.turn_mtp_counts.append(1)
                ns['_record_history'](fixture.user(frame), fixture.action(frame))
                self.assertFalse(ns['_advance_context_window']())
                self.assertTrue((ex.kv[0][0][:, :90] == 123.).all())
                for slot, retained in enumerate(range(max(1, frame - 2), frame + 1)):
                    for row in range(7):
                        torch.testing.assert_close(ex.kv[0][0][0, 90 + slot * 7 + row, 0],
                                                   key(40 + slot * 3 + min(row, 2)))
                        self.assertTrue((ex.kv[0][1][0, 90 + slot * 7 + row, 0] == retained).all())
                    torch.testing.assert_close(ex.mtp_kc[0, slot, 0], key(40 + slot * 3))
                    self.assertTrue((ex.mtp_vc[0, slot, 0] == retained).all())

    def test_streaming_new_reasoning_resets_and_overflow_only_slides_actions(self):
        # Streaming fixture starts warm; no real tokenizer/weights required.
        with patch.dict(ns, _action_window_frames=120):
            helper, _, _ = fixture.StreamingSlidingTests().run_stream(
                new_thought=True, scheme='reasoning_reprefill_action_sliding')
        self.assertEqual(helper.executor.resets, 2)
        self.assertFalse(helper.state.context_initialized)
        with patch.dict(ns, _action_window_frames=120):
            helper, tokenised, checks = fixture.StreamingSlidingTests().run_stream(
                overflow=True, scheme='reasoning_reprefill_action_sliding')
        self.assertEqual(checks, [False, False])
        self.assertEqual(tokenised, [[fixture.user(2)], [fixture.user(2)]])
        self.assertEqual(helper.executor.resets, 1)
        self.assertEqual(helper.state.history[2:], fixture.pair(2, '<|action_start|>W<|action_end|>'))
        self.assertEqual(helper.state.turn_kv_counts[0], 100)
        self.assertEqual(len(helper.state.turn_kv_counts), 2)


if __name__ == '__main__':
    unittest.main()
