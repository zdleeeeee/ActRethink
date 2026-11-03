"""CPU regression checks for rebuilding sparse reasoning instead of rotating KV."""
import ast
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import test_reasoning_sliding as fixture

ns = fixture._SERVER_NS


class ReasoningReprefillTests(unittest.TestCase):
    def setUp(self):
        self.helper = fixture.ServerSlidingTests()
        self.helper.setUp()
        ns['_context_scheme'] = 'reasoning_reprefill'
        self.state = self.helper.state

    def test_repeated_boundaries_prefill_all_retained_images_and_preserve_counters(self):
        self.state.episode_turns = 40
        self.state.steps_since_thinking = 7
        for frame in range(20):
            self.helper.record(frame, text=str(frame))
            self.assertTrue(ns['_advance_context_window']())
            self.assertFalse(ns['_advance_context_window']())
            self.assertEqual(self.state.req.pos, 0)
            self.assertEqual(self.state.req.rope_pos, 0)
            self.assertEqual(self.state.turn_kv_counts, [])
            self.assertEqual(self.state.turn_rope_counts, [])
            self.assertEqual(self.state.turn_mtp_counts, [])
            self.assertFalse(self.state.pending_close)
            self.assertIsNone(self.state.pending_tail)
            self.assertFalse(self.state.context_initialized)
            self.assertEqual(self.state.episode_turns, 40)
            self.assertEqual(self.state.steps_since_thinking, 7)
            expected_frames = list(range(max(0, frame - 2), frame + 1))
            for streaming in (False, True):
                messages, images, _, evicted, cold = ns['_prepare_chat'](
                    self.helper.requests(frame + 1), streaming=streaming)
                self.assertTrue(cold)
                self.assertEqual(evicted, 0)
                self.assertEqual(messages, self.helper.requests(frame + 1))
                self.assertEqual(images, [(f'frame:{i}'.encode(), False)
                                          for i in expected_frames + [frame + 1]])
        self.assertEqual(self.helper.executor.evictions, [])
        self.assertEqual(self.helper.executor.resets, 20)
        self.assertTrue(all(not e['kv_reused'] for e in self.helper.events
                            if e['event'] == 'reasoning_segment'))

    def test_duplicate_thought_is_incremental_until_cycle_boundary(self):
        ns['_force_thinking_steps'] = 2
        self.helper.record(0, text='plan')
        ns['_advance_context_window']()
        self.helper.record(1, text='plan')
        self.assertFalse(ns['_advance_context_window']())
        messages, images, _, _, cold = ns['_prepare_chat'](self.helper.requests(2))
        self.assertFalse(cold)
        self.assertEqual(messages, [fixture.user(2)])
        self.assertEqual(len(images), 1)
        self.helper.record(2)
        self.assertTrue(ns['_advance_context_window']())
        self.assertEqual(self.state.history, fixture.pair(0, fixture.thought(0, 'plan')))
        self.assertEqual(self.helper.executor.resets, 2)
        self.assertEqual(self.helper.executor.evictions, [])

    def test_overflow_discards_execution_segment_and_rebuilds_thoughts(self):
        self.helper.record(0, text='plan')
        ns['_advance_context_window']()
        self.helper.record(1)
        ns['_reset_reasoning_segment']()
        messages, images, _, _, cold = ns['_prepare_chat'](self.helper.requests(2))
        self.assertTrue(cold)
        self.assertEqual(messages[1:-1], fixture.pair(0, fixture.thought(0, 'plan')))
        self.assertEqual(len(images), 2)
        self.assertEqual(self.state.req.pos, 0)
        self.assertEqual(self.helper.executor.evictions, [])

    def test_zero_history_restarts_with_only_current_frame(self):
        ns['_reasoning_history_rounds'] = 0
        self.helper.record(0, text='plan')
        self.assertTrue(ns['_advance_context_window']())
        messages, images, _, _, cold = ns['_prepare_chat'](self.helper.requests(1))
        self.assertTrue(cold)
        self.assertEqual(messages[1:], [fixture.user(1)])
        self.assertEqual(len(images), 1)

    def test_nonstreaming_aggregate_prefill_survives_multiple_segments(self):
        node = next(n for n in fixture._SERVER_TREE.body
                    if getattr(n, 'name', None) == '_run_turn')
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'server.py', 'exec'), ns)
        seen = []
        executor = self.helper.executor

        def prefill(messages, images, max_tokens, image_wh, **kwargs):
            seen.append(messages)
            count = len(messages) * 20
            self.state.req.pos += count
            self.state.req.rope_pos += count
            executor.kv_seq.value += count
            executor.mtp_seq.value += 2
            self.state.context_initialized = True
            return fixture.thought(len(seen)), count, dict(
                started_thinking=True, net_rope=count, carried_prev=0, net_mtp=2)

        with patch.dict(ns, _prefill_and_decode=prefill,
                        _should_force_thinking=lambda: False,
                        _record_thinking_result=lambda started: None,
                        _account_pending_close=lambda kv, rope, carried: (kv, rope),
                        time=SimpleNamespace(time=lambda: 100., perf_counter=lambda: 1.)):
            for frame in range(8):
                reply, extras = ns['_run_turn'](self.helper.requests(frame), 32, 0.)
                self.assertTrue(extras['cold_start'])
                self.assertEqual(len(self.state.turn_kv_counts), 1)
                self.assertEqual(len(seen[-1]), 2 + 2 * min(frame, 3))
                ns['_record_history'](fixture.user(frame), reply)
                self.assertTrue(ns['_advance_context_window']())
        self.assertEqual(executor.evictions, [])

    def test_startup_accepts_reprefill_and_reports_frame_limit(self):
        startup = fixture.StartupArgumentsTests().run_main([
            '--context-scheme', 'reasoning_reprefill', '--force-thinking-steps', '120'])
        self.assertEqual(startup['context_scheme'], 'reasoning_reprefill')
        self.assertEqual(startup['continuous_frame_limit'], 120)

    def test_streaming_new_thought_flushes_cache(self):
        helper, _, _ = fixture.StreamingSlidingTests().run_stream(
            new_thought=True, scheme='reasoning_reprefill')
        self.assertEqual(helper.executor.resets, 2)
        self.assertEqual(helper.executor.evictions, [])
        self.assertEqual(helper.state.req.pos, 0)
        self.assertEqual(len(helper.state.reasoning_context.reasoning), 2)

    def test_streaming_overflow_reprefills_full_history(self):
        helper, tokenised, checks = fixture.StreamingSlidingTests().run_stream(
            overflow=True, scheme='reasoning_reprefill')
        self.assertEqual(checks, [False, False])
        self.assertEqual(tokenised[0], [fixture.user(2)])
        self.assertEqual(tokenised[1], [dict(role='system', content='system')]
                         + fixture.pair(0, fixture.thought(0, 'old plan'))
                         + [fixture.user(2)])
        self.assertEqual(helper.executor.evictions, [])
        self.assertEqual(len(helper.state.turn_kv_counts), 1)
        self.assertEqual(helper.state.req.pos,
                         helper.state.system_prefix + sum(helper.state.turn_kv_counts))


if __name__ == '__main__':
    unittest.main()
