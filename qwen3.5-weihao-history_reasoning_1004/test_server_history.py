"""CPU tests for server-owned history alignment — no model load, no server start.

The functions under test are lifted out of server.py by AST and run against fakes,
so this covers the bookkeeping that test_server.py cannot reach cheaply: the
streaming path, which used to write a turn's KV without ever recording the turn.
"""
import ast
import copy
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

_TREE = ast.parse(Path(__file__).with_name("server.py").read_text())

NS: dict = {"copy": copy}
for _name in ("_record_history", "_evict_one", "_prepare_chat", "_advance_context_window"):
    _node = next(n for n in _TREE.body
                 if isinstance(n, ast.FunctionDef) and n.name == _name)
    exec(compile(ast.Module(body=[_node], type_ignores=[]), "server.py", "exec"), NS)


def user(i):
    return {"role": "user", "content": str(i)}


def pair(i):
    return [user(i), {"role": "assistant", "content": "a" + str(i)}]


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.state = SimpleNamespace(
            history=[], turn_kv_counts=[], turn_rope_counts=[], turn_mtp_counts=[],
            system_prefix=10, system_prompt="system", total_turns=0,
            episode_turns=0, req=SimpleNamespace(pos=100, rope_pos=40),
        )
        self.ex = SimpleNamespace(kv_seq=torch.tensor([100]), mtp_seq=torch.tensor([90]))
        self.evicted_mtp = []
        def _evict(req, n, prefix, rope_count=None, mtp_count=None):
            self.evicted_mtp.append(mtp_count)
            self.ex.mtp_seq.sub_(mtp_count or 0)
            return self.ex.kv_seq.sub_(n)
        self.ex.evict_oldest_turn = _evict
        self.resets = []
        NS.update(
            _state=self.state, _executor=self.ex, _emit=lambda event: None,
            _parse_user_content=lambda content: ("", None),
            _do_reset=lambda source="api": (self.resets.append(source),
                                            setattr(self.state, "history", []),
                                            setattr(self.state, "turn_kv_counts", []),
                                            setattr(self.state, "turn_rope_counts", []),
                                            setattr(self.state, "turn_mtp_counts", [])),
            _max_context_images=3, _context_scheme="sliding", _cycle_images=135,
        )

    # ── _record_history ──────────────────────────────────────────────────────
    def test_user_message_is_copied_not_aliased(self):
        msg = user(0)
        NS["_record_history"](msg, "a0")
        msg["content"] = "mutated"
        self.assertEqual(self.state.history[0]["content"], "0")

    def test_chat_envelope_is_not_stored_in_assistant_content(self):
        NS["_record_history"](user(0), "<|action_start|>x<|action_end|><|im_end|>")
        self.assertEqual(self.state.history[-1]["content"],
                         "<|action_start|>x<|action_end|>")

    # ── the context scheme does the bounding, not _record_history ────────────
    def test_sliding_window_bounds_history(self):
        for i in range(4):
            NS["_record_history"](user(i), "a" + str(i))
            NS["_advance_context_window"]()
        self.assertEqual(self.state.history, pair(2) + pair(3))

    def test_sawtooth_cycle_boundary_clears_history(self):
        NS.update(_context_scheme="sawtooth", _cycle_images=2)
        for i in range(2):
            NS["_record_history"](user(i), "a" + str(i))
            self.state.episode_turns += 1
            cycle_reset = NS["_advance_context_window"]()
        self.assertTrue(cycle_reset)
        self.assertEqual(self.state.history, [])
        self.assertEqual(self.resets, ["sawtooth_cycle"])

    # ── eviction ─────────────────────────────────────────────────────────────
    def test_eviction_retains_matching_tail_and_both_books(self):
        self.state.history = pair(0) + pair(1) + pair(2)
        self.state.turn_kv_counts   = [20, 30, 40]
        self.state.turn_rope_counts = [12, 13, 14]
        self.state.turn_mtp_counts  = [21, 33, 36]
        NS["_evict_one"](3)
        self.assertEqual(self.state.history, pair(1) + pair(2))
        self.assertEqual(self.state.turn_kv_counts, [30, 40])
        self.assertEqual(self.state.turn_rope_counts, [13, 14])
        self.assertEqual(self.ex.kv_seq.item(), 80)
        # The MTP book is the third of three that must move together: it is what
        # tells the executor which draft entries belonged to the evicted turn, and
        # a book that drifts from the cache shifts it wrongly for ever after.
        self.assertEqual(self.state.turn_mtp_counts, [33, 36])
        self.assertEqual(self.evicted_mtp, [21])
        self.assertEqual(self.ex.mtp_seq.item(), 69)

    # ── the streaming bug this file exists for ───────────────────────────────
    def test_cache_alignment_is_identical_in_both_modes(self):
        """Streaming used to skip alignment entirely, so a mode switch evicted
        live context to match a history that streaming had never appended to."""
        outcomes = []
        for streaming in (False, True):
            self.setUp()
            self.state.turn_kv_counts   = [20, 30, 40]
            self.state.turn_rope_counts = [12, 13, 14]
            self.state.turn_mtp_counts  = [21, 33, 36]
            # Oldest KV turn is already outside the bounded text history.
            self.state.history = pair(1) + pair(2)
            messages = ([{"role": "system", "content": "system"}]
                        + copy.deepcopy(self.state.history) + [user(3)])
            prefill, images, wh, evicted, cold = NS["_prepare_chat"](
                messages, streaming=streaming)
            outcomes.append((prefill, evicted, cold,
                             list(self.state.turn_kv_counts),
                             list(self.state.turn_rope_counts),
                             list(self.state.turn_mtp_counts)))
        self.assertEqual(outcomes[0], outcomes[1])
        prefill, evicted, cold, kv, rope, mtp = outcomes[0]
        self.assertEqual((prefill, evicted, cold), ([user(3)], 1, False))
        self.assertEqual((kv, rope, mtp), ([30, 40], [13, 14], [33, 36]))


if __name__ == "__main__":
    unittest.main()
