"""CPU checks for sparse reasoning history and continuous execution boundaries."""
import ast
import argparse
import asyncio
import copy
import importlib.util
import io
import json
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


_SPEC = importlib.util.spec_from_file_location(
    "reasoning_sliding", Path(__file__).with_name("reasoning_sliding.py"))
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
ReasoningSlidingHistory = _MODULE.ReasoningSlidingHistory

_SERVER_TREE = ast.parse(Path(__file__).with_name("server.py").read_text())
_SERVER_NS = {"copy": copy, "io": io, "CONTEXT_PROTOCOL": "persistent_user_prefix_v1", "json": json,
              "ReasoningSlidingHistory": ReasoningSlidingHistory}
for _NAME in ("SessionState", "_do_reset", "_check_idle_reset", "_slide_reasoning_turns", "_record_history",
              "_advance_context_window", "_prepare_chat", "_reasoning_messages",
              "_slide_oldest_action", "_prefill_action_sliding", "_prefill_reasoning_sliding",
              "_reset_reasoning_segment", "_snapshot_reasoning_context", "_check_capacity", "_handle_chat", "main"):
    _NODE = next(node for node in _SERVER_TREE.body
                 if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == _NAME)
    exec(compile(ast.Module(body=[_NODE], type_ignores=[]), "server.py", "exec"),
         _SERVER_NS)

_SERVER_CAPACITY = _SERVER_NS["_check_capacity"]

_HEALTH = copy.deepcopy(next(node for node in _SERVER_TREE.body
                            if isinstance(node, ast.AsyncFunctionDef) and node.name == "health"))
_HEALTH.decorator_list = []
exec(compile(ast.Module(body=[_HEALTH], type_ignores=[]), "server.py", "exec"), _SERVER_NS)


def user(frame):
    return {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "frame:" + str(frame)}},
        {"type": "text", "text": "next action"},
    ]}


def action(frame):
    return "<|action_start|>W " + str(frame) + "<|action_end|>"


def thought(frame, text=None):
    return ("<|thought_start|>" + (str(frame) if text is None else text)
            + "<|thought_end|>" + action(frame))


def pair(frame, reply=None):
    return [user(frame), {"role": "assistant", "content":
                         action(frame) if reply is None else reply}]


class ReasoningSlidingTests(unittest.TestCase):
    def test_new_thought_keeps_only_its_frame_and_clears_execution_segment(self):
        history = ReasoningSlidingHistory()
        self.assertEqual(history.append_turn(user(0), thought(0)),
                         "reasoning_new_thought")
        for frame in range(1, 4):
            self.assertIsNone(history.append_turn(user(frame), action(frame)))
        self.assertEqual(history.messages,
                         pair(0, thought(0)) + pair(1) + pair(2) + pair(3))
        self.assertEqual(history.append_turn(user(4), thought(4)),
                         "reasoning_new_thought")
        self.assertEqual(history.continuous, [])
        self.assertEqual(history.messages, pair(0, thought(0)) + pair(4, thought(4)))
        self.assertEqual(len(history.reasoning[1]), 2)
        # A new history turn must never recursively include the earlier prefix.
        self.assertEqual(history.reasoning[0], pair(0, thought(0)))
        self.assertEqual(history.reasoning[1], pair(4, thought(4)))

    def test_reasoning_round_limit_is_configurable_and_evicts_oldest(self):
        for capacity in (1, 15, 19):
            with self.subTest(history_rounds=capacity):
                history = ReasoningSlidingHistory(history_rounds=capacity)
                for frame in range(capacity + 3):
                    history.append_turn(user(frame), thought(frame))
                self.assertEqual(len(history.reasoning), capacity)
                expected = [message for frame in range(3, capacity + 3)
                            for message in pair(frame, thought(frame))]
                self.assertEqual(history.messages, expected)

    def test_zero_history_disables_retention_but_preserves_new_thought_boundary(self):
        history = ReasoningSlidingHistory(history_rounds=0)
        history.append_turn(user(0), action(0))
        self.assertEqual(history.append_turn(user(1), thought(1)),
                         "reasoning_new_thought")
        self.assertEqual(history.messages, [])
        self.assertEqual(history.reasoning, [])
        self.assertEqual(history.last_reasoning, "1")
        self.assertIsNone(history.append_turn(user(2), thought(2, text="1")))
        self.assertEqual(history.messages, pair(2, thought(2, text="1")))

    def test_repeated_thought_is_continuous_and_does_not_clear_or_promote(self):
        history = ReasoningSlidingHistory()
        history.append_turn(user(0), thought(0, text="move forward"))
        history.append_turn(user(1), action(1))
        repeated = thought(2, text="  move\n\t forward\n")
        self.assertIsNone(history.append_turn(user(2), repeated))
        self.assertEqual(history.reasoning, [pair(0, thought(0, text="move forward"))])
        self.assertEqual(history.continuous, pair(1) + pair(2, repeated))
        self.assertEqual(history.last_reasoning, "move forward")

    def test_previous_thought_can_be_promoted_again_after_a_different_thought(self):
        history = ReasoningSlidingHistory()
        for frame, text in enumerate(("A", "B", "A")):
            self.assertEqual(history.append_turn(user(frame), thought(frame, text=text)),
                             "reasoning_new_thought")
        self.assertEqual(history.reasoning,
                         [pair(frame, thought(frame, text=text))
                          for frame, text in enumerate(("A", "B", "A"))])
        self.assertEqual(history.last_reasoning, "A")

    def test_explicit_120_frame_cycle_retains_reasoning_and_restarts_execution(self):
        history = ReasoningSlidingHistory(continuous_limit=120)
        history.append_turn(user(0), thought(0))
        for frame in range(1, 120):
            self.assertIsNone(history.append_turn(user(frame), action(frame)))
        self.assertEqual(len(history.continuous), 238)
        self.assertEqual(history.append_turn(user(120), action(120)), "reasoning_cycle")
        self.assertEqual(history.messages, pair(0, thought(0)))
        self.assertEqual(history.last_reasoning, "0")
        self.assertIsNone(history.append_turn(user(121), action(121)))
        self.assertEqual(history.continuous, pair(121))

    def test_new_thought_at_frame_limit_promotes_instead_of_plain_cycle(self):
        history = ReasoningSlidingHistory(continuous_limit=2)
        history.append_turn(user(0), thought(0))
        history.append_turn(user(1), action(1))
        self.assertEqual(history.append_turn(user(2), thought(2)),
                         "reasoning_new_thought")
        self.assertEqual(history.messages, pair(0, thought(0)) + pair(2, thought(2)))

    def test_empty_and_incomplete_thought_do_not_trigger_a_boundary(self):
        history = ReasoningSlidingHistory()
        history.append_turn(user(0), thought(0))
        replies = [thought(1, text=" \n "),
                   "<|thought_start|>unfinished" + action(2),
                   "<|thought_end|>orphan" + action(3)]
        for frame, reply in enumerate(replies, 1):
            self.assertIsNone(history.append_turn(user(frame), reply))
        self.assertEqual(history.last_reasoning, "0")
        self.assertEqual(history.reasoning, [pair(0, thought(0))])
        self.assertEqual(history.continuous,
                         [message for frame, reply in enumerate(replies, 1)
                          for message in pair(frame, reply)])

    def test_copied_image_message_cannot_be_changed_by_the_caller(self):
        history = ReasoningSlidingHistory()
        message = user(0)
        before = copy.deepcopy(message)
        reply = thought(0) + "<|im_end|>"
        history.append_turn(message, reply)
        message["content"][0]["image_url"]["url"] = "mutated"
        message["content"].append({"type": "text", "text": "late addition"})
        self.assertEqual(history.reasoning[0][0], before)
        self.assertEqual(history.reasoning[0][1]["content"], thought(0))

    def test_explicit_continuous_clear_keeps_reasoning_and_duplicate_detection(self):
        history = ReasoningSlidingHistory()
        history.append_turn(user(0), thought(0))
        history.append_turn(user(1), action(1))
        history.clear_continuous()
        self.assertEqual(history.messages, pair(0, thought(0)))
        self.assertEqual(history.last_reasoning, "0")
        self.assertIsNone(history.append_turn(user(2), thought(2, text="0")))

    def test_no_frame_limit_retains_execution_until_new_reasoning(self):
        history = ReasoningSlidingHistory()
        history.append_turn(user(0), thought(0))
        for frame in range(1, 151):
            self.assertIsNone(history.append_turn(user(frame), action(frame)))
        self.assertEqual(len(history.continuous), 300)
        self.assertEqual(history.append_turn(user(151), thought(151)), "reasoning_new_thought")
        self.assertEqual(history.messages, pair(0, thought(0)) + pair(151, thought(151)))

    def test_invalid_configuration_is_rejected(self):
        for kwargs in ({"history_rounds": -1}, {"continuous_limit": 0},
                       {"continuous_limit": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ReasoningSlidingHistory(**kwargs)


class ServerSlidingTests(unittest.TestCase):
    """Exercise actual server bookkeeping against CPU fakes, without loading weights."""

    def setUp(self):
        def new_req():
            return SimpleNamespace(pos=0, rope_pos=0)

        _SERVER_NS["Req"] = new_req
        self.state = _SERVER_NS["SessionState"]()
        self.state.system_prompt = "system"
        self.events = []
        class Counter:
            def __init__(self, value=0):
                self.value = value
            def item(self):
                return self.value
        self.executor = SimpleNamespace(
            kv_seq=Counter(),
            mtp_seq=Counter(),
            resets=0,
            evictions=[],
            reasoning_temperature=0.6, reasoning_top_p=0.95, action_temperature=1.0,
        )

        def reset_executor():
            self.executor.resets += 1
            self.executor.kv_seq.value = self.executor.mtp_seq.value = 0

        def evict_span(req, evict_count, offset, rope_count=None,
                       mtp_count=None, mtp_offset=0):
            self.executor.evictions.append((offset, evict_count, rope_count,
                                            mtp_offset, mtp_count))
            req.pos -= evict_count
            req.rope_pos -= rope_count
            self.executor.kv_seq.value -= evict_count
            self.executor.mtp_seq.value -= mtp_count
            return True

        def parse_content(content):
            if not isinstance(content, list):
                return str(content), None
            url = content[0]["image_url"]["url"]
            return "", (url.encode(), False)

        def fail_eviction(*args, **kwargs):
            self.fail("reasoning_sliding must not evict an aggregate prefill bucket")

        self.executor.reset = reset_executor
        self.executor.evict_turn_span = evict_span
        class HttpError(Exception):
            def __init__(self, status_code, detail):
                self.status_code = status_code
                self.detail = detail
        class Overflow(Exception):
            pass
        _SERVER_NS.update(
            _state=self.state, _executor=self.executor,
            _emit=self.events.append,
            _context_scheme="reasoning_sliding", _reasoning_history_rounds=3,
            _cycle_images=30, _max_context_images=16, _force_thinking_steps=120,
            _measure_system_prefix=lambda system: 10,
            _parse_user_content=parse_content, _evict_one=fail_eviction,
            Image=SimpleNamespace(open=lambda stream: SimpleNamespace(size=(4, 3))),
            _idle_secs=10.0, time=SimpleNamespace(time=lambda: 100.0),
            _check_capacity=_SERVER_CAPACITY, HTTPException=HttpError,
            _KVOverflow=Overflow,
        )

    def record(self, frame, text=None):
        reply = action(frame) if text is None else thought(frame, text=text)
        # The actual decoder commits one bucket per completed turn before it
        # publishes history. Keep that order in the CPU fixture.
        if not self.state.context_initialized:
            self.state.system_prefix = 10
            self.state.req.pos = self.state.req.rope_pos = 10
            self.executor.kv_seq.value = 10
            self.state.context_initialized = True
        self.replay()
        self.state.turn_kv_counts.append(100)
        self.state.turn_rope_counts.append(40)
        self.state.turn_mtp_counts.append(8)
        self.state.req.pos += 100
        self.state.req.rope_pos += 40
        self.executor.kv_seq.value += 100
        self.executor.mtp_seq.value += 8
        self.state.pending_close = True
        self.state.pending_tail = 42
        _SERVER_NS["_record_history"](user(frame), reply)

    def replay(self):
        # Simulate the pair portion of the next prefill. Dedicated tests below
        # exercise the real prefill helper and its image/token accounting.
        if self.state.reasoning_replay:
            self.state.turn_kv_counts.append(100)
            self.state.turn_rope_counts.append(40)
            self.state.turn_mtp_counts.append(0)
            self.state.req.pos += 100
            self.state.req.rope_pos += 40
            self.executor.kv_seq.value += 100
            self.state.reasoning_replay = False

    def requests(self, current):
        return ([{"role": "system", "content": "system"}]
                + copy.deepcopy(self.state.history) + [user(current)])

    def seed_cache(self):
        self.state.context_initialized = True
        self.state.pending_close = True
        self.state.pending_tail = 42

    def test_server_reads_configured_reasoning_round_count(self):
        for frame in range(5):
            self.record(frame, text=str(frame))
        self.assertEqual(self.state.reasoning_context.history_rounds, 3)
        self.assertEqual(self.state.history,
                         [message for frame in (2, 3, 4)
                          for message in pair(frame, thought(frame))])

    def test_continuous_frame_limit_uses_only_force_thinking_steps(self):
        for steps in (1, 7, 120):
            with self.subTest(steps=steps):
                self.setUp()
                _SERVER_NS.update(_force_thinking_steps=steps, _cycle_images=1)
                for frame in range(steps - 1):
                    self.record(frame)
                    self.assertFalse(_SERVER_NS["_advance_context_window"]())
                self.record(steps - 1)
                self.assertEqual(self.state.reasoning_context.continuous_limit, steps)
                self.assertFalse(_SERVER_NS["_advance_context_window"]())
                self.assertEqual(self.state.reasoning_context.continuous, [])

    def test_nonpositive_force_thinking_has_no_continuous_frame_cap(self):
        for steps in (-1, 0):
            with self.subTest(steps=steps):
                self.setUp()
                _SERVER_NS.update(_force_thinking_steps=steps, _cycle_images=1)
                for frame in range(151):
                    self.record(frame)
                    self.assertFalse(_SERVER_NS["_advance_context_window"]())
                self.assertIsNone(self.state.reasoning_context.continuous_limit)
                self.assertEqual(len(self.state.reasoning_context.continuous), 302)

    def test_new_thought_discards_latest_cache_and_replays_pair_with_observation(self):
        self.record(0, text="first")
        _SERVER_NS["_advance_context_window"]()
        self.record(1)
        self.record(2)
        self.seed_cache()
        self.record(3, text="next")
        expected = pair(0, thought(0, "first")) + pair(3, thought(3, "next"))
        self.assertFalse(_SERVER_NS["_advance_context_window"]())
        self.assertEqual(self.state.history, expected)
        self.assertEqual(self.state.reasoning_boundary, None)
        self.assertEqual(self.state.turn_kv_counts, [100])
        self.assertEqual(self.state.turn_rope_counts, [40])
        self.assertEqual(self.state.turn_mtp_counts, [0])
        self.assertEqual(self.state.req.pos, 110)
        self.assertEqual(self.state.req.rope_pos, 50)
        self.assertFalse(self.state.pending_close)
        self.assertIsNone(self.state.pending_tail)
        self.assertTrue(self.state.reasoning_replay)
        self.assertEqual(self.executor.resets, 0)
        self.assertEqual(self.executor.evictions, [(10, 100, 40, 0, 8),
                                                  (110, 300, 120, 0, 24)])
        for streaming in (False, True):
            messages, images, _, _, cold = _SERVER_NS['_prepare_chat'](
                self.requests(4), streaming=streaming)
            self.assertEqual(messages, pair(3, thought(3, 'next')) + [user(4)])
            self.assertEqual(images, [(b'frame:3', False), (b'frame:4', False)])
            self.assertFalse(cold)
        self.assertTrue(self.events[-1]["kv_reused"])
        self.assertFalse(_SERVER_NS["_advance_context_window"]())
        self.assertEqual(self.executor.resets, 0)

    def test_cold_prefix_reconstructs_all_retained_images_in_order(self):
        self.record(0, text="first")
        self.record(2, text="second")
        self.record(3)
        _SERVER_NS["_do_reset"](source="stateless")
        prefill, images, image_wh, evicted, cold = _SERVER_NS["_prepare_chat"](
            self.requests(4))
        self.assertEqual(prefill, self.requests(4))
        self.assertEqual(images, [(b"frame:0", False), (b"frame:2", False),
                                  (b"frame:3", False), (b"frame:4", False)])
        self.assertEqual((image_wh, evicted, cold), ((4, 3), 0, True))

    def test_warm_per_turn_cache_prefills_only_current_image(self):
        self.record(0, text="first")
        self.record(2, text="second")
        self.record(3)
        self.seed_cache()
        for streaming in (False, True):
            with self.subTest(streaming=streaming):
                prefill, images, image_wh, evicted, cold = _SERVER_NS["_prepare_chat"](
                    self.requests(4), streaming=streaming)
                self.assertEqual(prefill, [user(4)])
                self.assertEqual(images, [(b"frame:4", False)])
                self.assertEqual((image_wh, evicted, cold), ((4, 3), 0, False))
                self.assertEqual(self.executor.resets, 0)
                self.assertEqual(self.state.turn_kv_counts, [100, 100, 100])

    def test_api_reset_starts_an_empty_new_session(self):
        self.record(0, text="first")
        self.record(1)
        self.seed_cache()
        _SERVER_NS["_do_reset"](source="api")
        self.assertEqual(self.state.history, [])
        self.assertIsNone(self.state.reasoning_context)
        self.assertIsNone(self.state.reasoning_boundary)
        self.assertEqual(self.state.turn_kv_counts, [])
        self.record(2, text="first")
        self.assertEqual(self.state.reasoning_boundary, "reasoning_new_thought")
        self.assertEqual(self.state.history, pair(2, thought(2, "first")))

    def test_idle_timeout_resets_history_even_when_segment_boundary_left_cache_empty(self):
        self.record(0, text="first")
        _SERVER_NS["_advance_context_window"]()
        self.state.last_request_ts = 80.0
        self.assertTrue(_SERVER_NS["_check_idle_reset"]())
        self.assertEqual(self.state.history, [])
        self.assertIsNone(self.state.reasoning_context)
        self.assertEqual(self.events[-1]["source"], "idle_timeout")

    def test_zero_history_idle_reset_clears_duplicate_thought_detection(self):
        _SERVER_NS["_reasoning_history_rounds"] = 0
        self.record(0, text="first")
        _SERVER_NS["_advance_context_window"]()
        self.assertEqual(self.state.history, [])
        self.assertEqual(self.state.turn_kv_counts, [])
        self.state.last_request_ts = 80.0
        self.assertTrue(_SERVER_NS["_check_idle_reset"]())
        self.assertIsNone(self.state.reasoning_context)
        self.record(1, text="first")
        self.assertEqual(self.state.reasoning_boundary, "reasoning_new_thought")

    def test_zero_history_system_change_clears_duplicate_thought_detection(self):
        _SERVER_NS["_reasoning_history_rounds"] = 0
        self.record(0, text="first")
        _SERVER_NS["_advance_context_window"]()
        messages = [{"role": "system", "content": "new system"}, user(1)]
        self.assertEqual(_SERVER_NS["_prepare_chat"](messages)[0], messages)
        self.assertIsNone(self.state.reasoning_context)
        self.assertEqual(self.state.system_prompt, "new system")
        self.record(1, text="first")
        self.assertEqual(self.state.reasoning_boundary, "reasoning_new_thought")

    def test_kv_pressure_discards_execution_tail_and_schedules_latest_replay(self):
        self.record(0, text="first")
        self.record(1)
        self.record(2)
        stale_request = self.requests(3)
        self.seed_cache()
        _SERVER_NS["_reset_reasoning_segment"]()
        rebuilt = _SERVER_NS["_reasoning_messages"](stale_request)
        self.assertEqual(rebuilt,
                         [{"role": "system", "content": "system"}]
                         + pair(0, thought(0, "first")) + [user(3)])
        self.assertEqual(self.state.reasoning_context.continuous, [])
        self.assertEqual(self.state.turn_kv_counts, [])
        self.assertEqual(self.state.req.pos, 10)
        self.assertTrue(self.state.reasoning_replay)
        self.assertEqual(self.executor.resets, 0)
        self.assertFalse(self.state.pending_close)
        self.assertIsNone(self.state.pending_tail)
        self.assertIsNone(self.state.reasoning_boundary)

    def test_system_prompt_change_clears_reasoning_without_stale_prefix(self):
        self.record(0, text="first")
        # A boundary may clear KV bookkeeping before the next changed prompt.
        messages = self.requests(1)
        messages[0]["content"] = "new system"
        prefill, images, image_wh, evicted, cold = _SERVER_NS["_prepare_chat"](messages)
        self.assertEqual(prefill,
                         [{"role": "system", "content": "new system"}, user(1)])
        self.assertEqual(images, [(b"frame:1", False)])
        self.assertTrue(cold)
        self.assertEqual(self.state.history, [])
        self.assertIsNone(self.state.reasoning_context)
        self.assertEqual(self.state.system_prompt, "new system")

    def test_nonstream_request_rebuilds_after_idle_reset_instead_of_stale_snapshot(self):
        self.record(0, text="first")
        self.record(1)
        stale_request = self.requests(2)
        self.state.last_request_ts = 80.0
        calls = []
        _SERVER_NS.update(_stateless=False,
                          _run_turn=lambda messages, *args: (calls.append(messages), {}))
        _SERVER_NS["_handle_chat"](stale_request, 64)
        self.assertEqual(calls,
                         [[{"role": "system", "content": "system"}, user(2)]])

    def test_nonstream_overflow_retries_only_thought_history_and_current_frame(self):
        class Overflow(Exception):
            pass

        self.record(0, text="first")
        self.record(1)
        self.record(2)
        self.state.last_request_ts = 99.0
        self.seed_cache()
        calls = []

        def run_turn(messages, *args):
            calls.append(copy.deepcopy(messages))
            if len(calls) == 1:
                raise Overflow
            return "ok", {}

        _SERVER_NS.update(_stateless=False, _KVOverflow=Overflow, _run_turn=run_turn)
        self.assertEqual(_SERVER_NS["_handle_chat"](self.requests(3), 64), ("ok", {}))
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1],
                         [{"role": "system", "content": "system"}]
                         + pair(0, thought(0, "first")) + [user(3)])

    def test_context_snapshot_contains_only_prior_rounds_and_is_not_mutated_by_current_thought(self):
        self.record(0, text="old plan")
        _SERVER_NS["_advance_context_window"]()
        self.record(1)
        snapshot = _SERVER_NS["_snapshot_reasoning_context"]()
        self.record(2, text="new plan")
        self.assertEqual(snapshot["history"], [pair(0, thought(0, "old plan"))])
        self.assertEqual(snapshot["continuous_frames_before_current"], 1)
        self.assertEqual(snapshot["continuous_frame_limit"], 120)
        self.assertEqual(len(self.state.reasoning_context.reasoning), 2)

    def test_twenty_reasoning_rounds_rotate_old_history_and_replay_only_latest(self):
        _SERVER_NS["_reasoning_history_rounds"] = 15
        frame = 0
        for reasoning_index in range(20):
            if reasoning_index:
                for _ in range(2):
                    frame += 1
                    self.record(frame)
            if reasoning_index:
                frame += 1
            self.record(frame, text="plan " + str(reasoning_index))
            self.assertFalse(_SERVER_NS["_advance_context_window"]())
            expected_count = min(reasoning_index + 1, 15)
            cached_count = expected_count - 1
            self.assertEqual(self.state.turn_kv_counts, [100] * cached_count)
            self.assertEqual(self.state.turn_rope_counts, [40] * cached_count)
            self.assertEqual(self.state.turn_mtp_counts, [0] * cached_count)
            self.assertEqual(self.state.req.pos, 10 + cached_count * 100)
            self.assertEqual(self.state.req.rope_pos, 10 + cached_count * 40)
            prefill, images, _, _, cold = _SERVER_NS["_prepare_chat"](
                self.requests(frame + 1))
            self.assertEqual(prefill, pair(frame, thought(frame, 'plan ' + str(reasoning_index)))
                             + [user(frame + 1)])
            self.assertEqual(images, [(f"frame:{frame}".encode(), False),
                                      (f"frame:{frame + 1}".encode(), False)])
            self.assertFalse(cold)
            self.assertFalse(self.state.pending_close)
            self.assertIsNone(self.state.pending_tail)
            if reasoning_index >= 15:
                # Expired reasoning is removed before the action/current tail.
                self.assertEqual(self.executor.evictions[-2], (10, 100, 40, 0, 0))
                self.assertEqual(self.executor.evictions[-1], (1410, 300, 120, 0, 24))
        self.assertEqual([p[1]["content"] for p in self.state.reasoning_context.reasoning],
                         [thought(i * 3, "plan " + str(i)) for i in range(5, 20)])
        self.assertEqual(self.executor.resets, 0)

    def test_zero_history_preserves_system_cache_without_pending_reply_debt(self):
        _SERVER_NS["_reasoning_history_rounds"] = 0
        self.record(0, text="new plan")
        self.assertEqual(self.state.turn_kv_counts, [])
        self.assertEqual(self.state.req.pos, 10)
        self.assertTrue(self.state.context_initialized)
        self.assertFalse(self.state.pending_close)
        self.assertIsNone(self.state.pending_tail)
        prefill, images, _, _, cold = _SERVER_NS["_prepare_chat"](self.requests(1))
        self.assertEqual(prefill, [user(1)])
        self.assertEqual(images, [(b"frame:1", False)])
        self.assertFalse(cold)
        self.assertEqual(self.executor.resets, 0)

    def test_cycle_discards_latest_reply_debt_but_keeps_reasoning_and_system(self):
        _SERVER_NS["_force_thinking_steps"] = 2
        self.record(0, text="new plan")
        self.record(1)
        self.record(2)
        self.assertEqual(self.state.turn_kv_counts, [])
        self.assertFalse(self.state.pending_close)
        self.assertIsNone(self.state.pending_tail)
        self.assertEqual(self.state.req.pos, 10)
        self.assertTrue(self.state.reasoning_replay)
        self.assertEqual(self.executor.resets, 0)

    def test_capacity_returns_507_if_only_reasoning_prefix_remains(self):
        self.record(0, text="new plan")
        self.executor.max_len = 115
        with self.assertRaises(_SERVER_NS["HTTPException"]) as caught:
            _SERVER_CAPACITY(110)  # replay pair plus observation
        self.assertEqual(caught.exception.status_code, 507)
        self.assertEqual(self.state.turn_kv_counts, [])
        self.assertEqual(self.executor.resets, 0)

    def test_capacity_discards_tail_and_replays_latest_pair(self):
        self.record(0, text="new plan")
        self.record(1)
        self.executor.max_len = 215
        with self.assertRaises(_SERVER_NS["_KVOverflow"]):
            _SERVER_CAPACITY(10)
        _SERVER_NS["_reset_reasoning_segment"]()
        _SERVER_CAPACITY(10)
        self.assertEqual(_SERVER_NS["_prepare_chat"](self.requests(2))[0],
                         pair(0, thought(0, 'new plan')) + [user(2)])
        self.assertEqual(self.executor.resets, 0)

    def test_context_snapshot_reflects_actual_system_and_overflow_resets(self):
        self.record(0, text="old plan")
        self.record(1)
        self.seed_cache()
        _SERVER_NS["_reset_reasoning_segment"]()
        snapshot = _SERVER_NS["_snapshot_reasoning_context"]()
        self.assertEqual(snapshot["history"], [pair(0, thought(0, "old plan"))])
        self.assertEqual(snapshot["continuous_frames_before_current"], 0)
        _SERVER_NS["_prepare_chat"]([{"role": "system", "content": "new goal"}, user(2)])
        self.assertEqual(_SERVER_NS["_snapshot_reasoning_context"]()["history"], [])

    def test_health_reports_configured_rounds_and_separate_execution_count(self):
        self.record(0, text="first")
        self.record(1)
        self.record(2)
        self.executor.max_len = 1024
        _SERVER_NS["_force_thinking_steps"] = -1
        result = asyncio.run(_SERVER_NS["health"]())
        self.assertEqual(result["context_scheme"], "reasoning_sliding")
        self.assertEqual(result["reasoning_history_rounds"], 3)
        self.assertEqual(result["reasoning_rounds"], 1)
        self.assertEqual(result["continuous_frames"], 2)

    def test_capacity_evicts_multiple_oldest_rounds_before_latest_replay(self):
        for frame in range(3):
            self.record(frame, text=str(frame))
        self.executor.max_len = 130
        seen = []

        def run(messages, *args):
            prefill, _, _, _, _ = _SERVER_NS['_prepare_chat'](messages)
            seen.append(len(self.state.reasoning_context.reasoning))
            self.assertEqual(prefill, pair(2, thought(2)) + [user(3)])
            _SERVER_CAPACITY(110)
            return 'ok', {}

        with patch.dict(_SERVER_NS, _stateless=False, _run_turn=run):
            self.assertEqual(_SERVER_NS['_handle_chat'](self.requests(3), 10), ('ok', {}))
        self.assertEqual(seen, [3, 2, 1])
        self.assertEqual(self.state.reasoning_context.reasoning, [pair(2, thought(2))])
        self.assertEqual(self.state.req.pos, 10)
        self.assertEqual(self.state.req.rope_pos, 10)
        self.assertEqual(self.executor.evictions[-2:], [(10, 100, 40, 0, 0)] * 2)
        self.executor.max_len = 119
        with self.assertRaises(_SERVER_NS['HTTPException']) as caught:
            _SERVER_CAPACITY(110)
        self.assertEqual(caught.exception.status_code, 507)

    def test_one_round_limit_evicts_old_history_before_current_tail(self):
        _SERVER_NS['_reasoning_history_rounds'] = 1
        self.record(0, text='first')
        self.record(1)
        self.record(2, text='next')
        self.assertEqual(self.executor.evictions[-2:],
                         [(10, 100, 40, 0, 0), (10, 200, 80, 0, 16)])
        self.assertEqual(self.state.req.pos, 10)
        self.assertTrue(self.state.reasoning_replay)
        self.assertEqual(_SERVER_NS['_prepare_chat'](self.requests(3))[0],
                         pair(2, thought(2, 'next')) + [user(3)])

    def test_replay_prefill_accounts_expanded_image_and_compressed_rope(self):
        self.record(0, text='plan')
        raw = [90, 99, 91, 20, 21]
        expanded = [90] + [99] * 6 + [91, 20, 21]
        ids = SimpleNamespace(_cpu_token_ids=expanded + [30, 31], shape=(1, 12))
        processor = SimpleNamespace(
            apply_chat_template=lambda messages, **kwargs: 'pair',
            tokenizer=lambda text, **kwargs: SimpleNamespace(input_ids=raw))
        calls = []

        def prefill(req, token_ids, **kwargs):
            calls.append((req.pos, req.rope_pos, token_ids, kwargs))
            req.pos += 12
            req.rope_pos += 9
            self.executor.kv_seq.value = req.pos
            self.executor.mtp_seq.value += 2
            return 'logits', 'draft'

        self.executor.prefill = prefill
        grid = SimpleNamespace(_cpu_grid=[[1, 4, 6]])
        messages = pair(0, thought(0, 'plan')) + [user(1)]
        with patch.dict(_SERVER_NS, _processor=processor, infer=SimpleNamespace(IMAGE_TOKEN_ID=99), _ms=2):
            result = _SERVER_NS['_prefill_reasoning_sliding'](messages, ids, 'pixels', grid)
        self.assertEqual(result, ('logits', 'draft'))
        self.assertEqual(calls, [(10, 10, ids, dict(pixel_values='pixels', grid_thw=grid))])
        self.assertEqual(self.state.turn_kv_counts, [10])
        self.assertEqual(self.state.turn_rope_counts, [7])
        self.assertEqual(self.state.turn_mtp_counts, [0])
        self.assertFalse(self.state.reasoning_replay)
        self.assertFalse(self.state.pending_close)

    def test_failed_prefill_keeps_replay_pending_without_committing_bucket(self):
        self.record(0, text='plan')
        ids = SimpleNamespace(_cpu_token_ids=[90, 91, 30])
        processor = SimpleNamespace(
            apply_chat_template=lambda messages, **kwargs: 'pair',
            tokenizer=lambda text, **kwargs: SimpleNamespace(input_ids=[90, 91]))
        def fail(*args, **kwargs):
            raise RuntimeError('prefill failed')
        self.executor.prefill = fail
        with patch.dict(_SERVER_NS, _processor=processor, infer=SimpleNamespace(IMAGE_TOKEN_ID=99)):
            with self.assertRaisesRegex(RuntimeError, 'prefill failed'):
                _SERVER_NS['_prefill_reasoning_sliding'](
                    pair(0, thought(0, 'plan')) + [user(1)], ids, None, None)
        self.assertTrue(self.state.reasoning_replay)
        self.assertEqual(self.state.turn_kv_counts, [])

    def test_nonstreaming_replay_books_old_history_latest_pair_and_current_separately(self):
        self.record(0, text='old')
        self.record(1, text='latest')
        node = next(n for n in _SERVER_TREE.body if getattr(n, 'name', None) == '_run_turn')
        namespace = dict(_SERVER_NS)
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'server.py', 'exec'), namespace)
        processor = SimpleNamespace(
            apply_chat_template=lambda messages, **kwargs: 'pair',
            tokenizer=lambda text, **kwargs: SimpleNamespace(input_ids=[90, 91]))

        def prefill(req, ids, **kwargs):
            self.assertEqual((req.pos, req.rope_pos), (110, 50))
            req.pos += 7
            req.rope_pos += 7
            self.executor.kv_seq.value = req.pos
            self.executor.mtp_seq.value += 2
            return None, None
        self.executor.prefill = prefill

        def decode(messages, images, *args, **kwargs):
            self.assertEqual(messages, pair(1, thought(1, 'latest')) + [user(2)])
            self.assertEqual(images, [(b'frame:1', False), (b'frame:2', False)])
            ids = SimpleNamespace(_cpu_token_ids=[90, 91] + [30] * 5, shape=(1, 7))
            _SERVER_NS['_prefill_reasoning_sliding'](messages, ids, None, None)
            self.state.req.pos += 3
            self.state.req.rope_pos += 3
            self.executor.kv_seq.value += 3
            self.executor.mtp_seq.value += 1
            return action(2), 10, dict(started_thinking=False, net_rope=10, carried_prev=0, net_mtp=3)

        namespace.update(_prefill_and_decode=decode, _should_force_thinking=lambda: False,
                         _record_thinking_result=lambda started: None,
                         _account_pending_close=lambda kv, rope, carried: (kv, rope),
                         time=SimpleNamespace(time=lambda: 100., perf_counter=lambda: 1.))
        with patch.dict(_SERVER_NS, _processor=processor, infer=SimpleNamespace(IMAGE_TOKEN_ID=99)):
            reply, _ = namespace['_run_turn'](self.requests(2), 32, 0.)
        _SERVER_NS['_record_history'](user(2), reply)
        self.assertEqual(self.state.turn_kv_counts, [100, 2, 8])
        self.assertEqual(self.state.turn_rope_counts, [40, 2, 8])
        self.assertEqual(self.state.turn_mtp_counts, [0, 0, 3])
        self.assertEqual(self.state.req.pos, 120)
        self.assertEqual(self.state.req.rope_pos, 60)
        self.assertFalse(self.state.reasoning_replay)


class StartupArgumentsTests(unittest.TestCase):
    """Run the actual argument parser with model, logging and serving calls replaced."""

    def run_main(self, arguments=(), environment=None):
        events = []
        serve_calls = []
        task_environment = {"MAX_LEN": "4096", "MAX_CONTEXT_IMAGES": "135"}
        task_environment.update(environment or {})
        _SERVER_NS.update(
            argparse=argparse,
            os=SimpleNamespace(environ=task_environment, getpid=lambda: 1),
            _JsonlHandler=lambda path: None,
            _log=SimpleNamespace(addHandler=lambda handler: None),
            _emit=events.append,
            infer=SimpleNamespace(ATTENTION_BACKEND="fake", VIT_CUDA_GRAPH=False,
                                  MTP_ROLLBACK=False, FUSED_DECODE_NSPLIT=1),
            runtime_settings=lambda: {}, MODEL_PATH="fake-model", DEVICE="cpu", DTYPE="float",
            _executor=SimpleNamespace(max_len=4096, mtp_max_len=512),
            _git_commit=lambda: "test",
            uvicorn=SimpleNamespace(run=lambda *args, **kwargs: serve_calls.append(kwargs)),
            app=object(),
        )
        with patch("sys.argv", ["server.py", *arguments]), patch.dict(
                "sys.modules", {"cpu_layout": SimpleNamespace(install=lambda infer: None)}):
            _SERVER_NS["main"]()
        self.assertEqual(len(serve_calls), 1)
        return events[-1]

    def test_reasoning_defaults_are_15_rounds_without_an_independent_frame_cap(self):
        startup = self.run_main(["--context-scheme", "reasoning_sliding"])
        self.assertEqual(startup["context_scheme"], "reasoning_sliding")
        self.assertEqual(startup["reasoning_history_rounds"], 15)
        self.assertEqual(startup["force_thinking_steps"], -1)
        self.assertIsNone(startup["continuous_frame_limit"])
        self.assertEqual(startup["cycle_images"], 30)

    def test_startup_force_thinking_controls_limit_and_can_disable_it(self):
        for steps in (-1, 0, 1, 7, 120):
            with self.subTest(steps=steps):
                startup = self.run_main(["--context-scheme", "reasoning_sliding",
                                         "--force-thinking-steps", str(steps)])
                self.assertEqual(startup["continuous_frame_limit"], steps if steps > 0 else None)

    def test_explicit_round_argument_overrides_environment_including_zero(self):
        for rounds in (0, 23):
            with self.subTest(rounds=rounds):
                startup = self.run_main(
                    ["--context-scheme", "reasoning_sliding", "--reasoning-history-rounds",
                     str(rounds), "--force-thinking-steps", "23", "--cycle-images", "60"],
                    {"REASONING_HISTORY_ROUNDS": "7"})
                self.assertEqual(startup["reasoning_history_rounds"], rounds)
                self.assertEqual(startup["cycle_images"], 60)
                self.assertEqual(startup["continuous_frame_limit"], 23)

    def test_environment_round_default_and_existing_mode_cycle_default(self):
        startup = self.run_main(["--context-scheme", "reasoning_sliding"],
                                {"REASONING_HISTORY_ROUNDS": "7"})
        self.assertEqual(startup["reasoning_history_rounds"], 7)
        for scheme in ("sliding", "sawtooth"):
            with self.subTest(scheme=scheme):
                self.assertEqual(self.run_main(["--context-scheme", scheme])["cycle_images"], 30)

    def test_negative_history_round_count_is_rejected_before_serving(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            self.run_main(["--context-scheme", "reasoning_sliding",
                           "--reasoning-history-rounds", "-1"])
        self.assertEqual(caught.exception.code, 2)

    def test_reasoning_sliding_rejects_stateless_aggregate_reprefill(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            self.run_main(["--context-scheme", "reasoning_sliding", "--stateless"])
        self.assertEqual(caught.exception.code, 2)


class StreamingSlidingTests(unittest.TestCase):
    """Run the actual SSE handler with a tiny CPU decoder and cache counters."""

    def run_stream(self, *, new_thought=False, overflow=False, scheme="reasoning_sliding"):
        import json
        import threading
        import traceback
        helper = ServerSlidingTests()
        helper.setUp()
        _SERVER_NS["_context_scheme"] = scheme
        helper.record(0, text="old plan")
        _SERVER_NS["_advance_context_window"]()
        if scheme == "reasoning_reprefill_action_sliding":
            # Simulate the protected history bucket written by cold prefill.
            helper.state.system_prefix = 10
            helper.state.context_initialized = True
            helper.state.turn_kv_counts = [100]
            helper.state.turn_rope_counts = [40]
            helper.state.turn_mtp_counts = [0]
            helper.state.req.pos = helper.executor.kv_seq.value = 110
            helper.state.req.rope_pos = 50
        helper.record(1)
        helper.seed_cache()
        state = helper.state
        executor = helper.executor
        class Counter:
            def __init__(self, value=0):
                self.value = value
            def item(self):
                return self.value
        executor.kv_seq = Counter(state.req.pos)
        executor.mtp_seq = Counter(sum(state.turn_mtp_counts))
        def reset():
            executor.resets += 1
            executor.kv_seq.value = executor.mtp_seq.value = 0
        executor.reset = reset
        def prefill(req, ids, **kwargs):
            req.pos += ids.shape[1]
            req.rope_pos += ids.shape[1]
            executor.kv_seq.value = req.pos
            executor.mtp_seq.value += 2
            return None, None
        executor.prefill = prefill
        executor.tail_unbacked = False
        executor._stream_accept_rate = 1.0
        executor._stream_slot_accepts = [1.0]
        executor._stream_n_steps = 1
        first_id = 248080 if new_thought else 248077
        pieces = {248080: "<|thought_start|>", 248077: "<|action_start|>",
                  1: "new plan", 2: "<|thought_end|>", 3: "<|action_start|>",
                  4: "W", 5: "<|action_end|>"}
        rest = [1, 2, 3, 4, 5] if new_thought else [4, 5]
        def run_streaming(req, first, draft, **kwargs):
            for token_id in [first_id, *rest]:
                req.pos += 1
                req.rope_pos += 1
                executor.kv_seq.value = req.pos
            executor.mtp_seq.value += 1
            yield from rest
        executor.run_streaming = run_streaming
        capacity_calls = []
        tokenised = []
        class Overflow(Exception):
            pass
        def capacity(size, auto_evict=False):
            capacity_calls.append(auto_evict)
            self.assertFalse(auto_evict, "cannot evict an aggregate reasoning prefix")
            if overflow and len(capacity_calls) == 1:
                raise Overflow()
        def tokenise(messages, images):
            tokenised.append(copy.deepcopy(messages))
            tokens = ([90, 91] if state.reasoning_replay else []) + [1] * 5
            return SimpleNamespace(shape=(1, len(tokens)), _cpu_token_ids=tokens), None, None
        event = SimpleNamespace(record=lambda: None, elapsed_time=lambda other: 0.1)
        _SERVER_NS.update(
            _parse_user_content=lambda content: ("", None),
            _stateless=False, _kv_window=1, _check_capacity=capacity,
            _tokenise=tokenise, _pending_prefix_len=lambda: 0,
            _prepend_pending_close=lambda ids: ids,
            _sample_first_token=lambda *args, **kwargs: {(0, 0): Counter(first_id)},
            _account_pending_close=lambda kv, rope, carried: (kv, rope),
            _should_force_thinking=lambda: False,
            _record_thinking_result=lambda thinking: setattr(
                state, "steps_since_thinking", 0 if thinking else state.steps_since_thinking + 1),
            _processor=SimpleNamespace(tokenizer=type('Tokenizer', (), {
                '__call__': lambda self, text, **kwargs: SimpleNamespace(input_ids=[90, 91]),
                'decode': lambda self, ids, **kwargs: "".join(pieces[i] for i in ids)})(),
                apply_chat_template=lambda messages, **kwargs: 'pair'),
            infer=SimpleNamespace(IMAGE_TOKEN_ID=99),
            _ev=[event] * 5, torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None)),
            _THOUGHT_START_ID=248080, _IM_END_ID=99,
            _inference_lock=threading.Lock(), _KVOverflow=Overflow,
            HTTPException=type("HTTPException", (Exception,), {}),
            time=SimpleNamespace(time=lambda: 100.0, perf_counter=lambda: 1.0),
            json=json, traceback=traceback,
        )
        node = next(node for node in _SERVER_TREE.body
                    if isinstance(node, ast.FunctionDef) and node.name == "_stream_chat_sync")
        exec(compile(ast.Module(body=[node], type_ignores=[]), "server.py", "exec"), _SERVER_NS)
        chunks = list(_SERVER_NS["_stream_chat_sync"](helper.requests(2), 16, "test", "fake"))
        errors = [json.loads(chunk.decode()[6:]) for chunk in chunks
                  if chunk != b"data: [DONE]\n\n" and "error" in chunk.decode()]
        self.assertEqual(errors, [])
        self.assertIn(b"data: [DONE]\n\n", chunks)
        return helper, tokenised, capacity_calls

    def test_streaming_new_thought_slides_ordinary_frames_without_reset(self):
        helper, tokenised, _ = self.run_stream(new_thought=True)
        self.assertEqual(helper.state.history,
                         pair(0, thought(0, "old plan"))
                         + pair(2, "<|thought_start|>new plan<|thought_end|>"
                                   "<|action_start|>W<|action_end|>"))
        self.assertEqual(helper.state.turn_kv_counts, [100])
        self.assertEqual(helper.state.req.pos, 110)
        self.assertTrue(helper.state.reasoning_replay)
        self.assertEqual(helper.executor.resets, 0)
        self.assertEqual(tokenised, [[user(2)]])

    def test_streaming_action_preserves_reasoning_even_above_generic_kv_window(self):
        helper, _, _ = self.run_stream()
        self.assertEqual(helper.state.reasoning_context.reasoning,
                         [pair(0, thought(0, "old plan"))])
        self.assertEqual(len(helper.state.reasoning_context.continuous), 4)
        self.assertGreater(helper.state.req.pos, 1)
        self.assertEqual(len(helper.state.turn_kv_counts), 3)

    def test_streaming_overflow_replays_latest_reasoning_and_observation(self):
        helper, tokenised, checks = self.run_stream(overflow=True)
        self.assertEqual(checks, [False, False])
        self.assertEqual(tokenised, [[user(2)], pair(0, thought(0, 'old plan')) + [user(2)]])
        self.assertEqual(helper.state.turn_kv_counts, [2, 8])
        self.assertEqual(helper.state.turn_mtp_counts, [0, 3])
        self.assertEqual(helper.executor.resets, 0)
        self.assertEqual(len(helper.state.reasoning_context.continuous), 2)
        self.assertEqual(helper.state.reasoning_context.continuous[0], user(2))


if __name__ == "__main__":
    unittest.main()
