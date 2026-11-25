"""CPU regression for in-place processor normalization during KV recovery."""
import ast
import copy
import unittest
from pathlib import Path
from types import SimpleNamespace
import torch


def namespace():
    tree = ast.parse(Path(__file__).with_name('server.py').read_text(encoding='utf-8'))
    ns = dict(copy=copy, torch=torch, DEVICE='cpu', infer=SimpleNamespace(IMAGE_TOKEN_ID=99), _ms=1)
    for name in ('_parse_user_content', '_tokenise', '_reasoning_messages', '_handle_chat'):
        node = next(n for n in tree.body if getattr(n, 'name', None) == name)
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'server.py', 'exec'), ns)
    ns['_decode_image'] = lambda url: (url.encode(), False)
    ns['_image_preprocess'] = lambda *args: (torch.ones(1, 1), torch.ones(1, 3, dtype=torch.long), 1, 1)
    def template(messages, **kwargs):
        count = 0
        for msg in messages:
            if not isinstance(msg['content'], list):
                continue
            for part in msg['content']:
                if part['type'] == 'image_url':
                    part.update(type='image', url=part.pop('image_url')['url'])
                count += part['type'] == 'image'
        return 'I' * count
    def tokenize(text, **kwargs):
        return SimpleNamespace(input_ids=torch.tensor([[99] * text.count('I') + [1]]))
    ns['_processor'] = SimpleNamespace(apply_chat_template=template, tokenizer=tokenize)
    return ns


def user(frame, normalized=False):
    image = {'type': 'image', 'url': str(frame)} if normalized else {'type': 'image_url', 'image_url': {'url': str(frame)}}
    return {'role': 'user', 'content': [image]}


class OverflowImageTests(unittest.TestCase):
    def test_tokenization_preserves_input_and_accepts_both_image_formats(self):
        ns = namespace()
        for normalized in (False, True):
            messages = [user(0, normalized), user(1, normalized)]
            before = copy.deepcopy(messages)
            for _ in range(2):
                images = [ns['_parse_user_content'](m['content'])[1] for m in messages]
                ids, _, grid = ns['_tokenise'](messages, images)
                self.assertEqual((ids == 99).sum().item(), 2)
                self.assertEqual(grid.shape[0], 2)
                self.assertEqual(messages, before)

    def test_overflow_rebuild_keeps_history_and_current_image(self):
        ns = namespace()
        class Overflow(Exception):
            pass
        history = [user(0), {'role': 'assistant', 'content': 'thought'}]
        state = SimpleNamespace(history=history)
        ns.update(_state=state, _stateless=False, _context_scheme='reasoning_reprefill',
                  _KVOverflow=Overflow, _check_idle_reset=lambda: None,
                  _reset_reasoning_segment=lambda: None)
        calls = []
        def run(messages, *args):
            # First attempt is warm (current frame only); recovery is cold.
            prefill = messages[-1:] if not calls else messages
            images = [ns['_parse_user_content'](m['content'])[1] for m in prefill if m['role']=='user']
            ns['_tokenise'](prefill, images)
            calls.append(copy.deepcopy(messages))
            if len(calls) == 1:
                raise Overflow
            return 'ok', {}
        ns['_run_turn'] = run
        current = user(1)
        self.assertEqual(ns['_handle_chat']([current], 64), ('ok', {}))
        self.assertEqual(calls, [history + [current]] * 2)
        self.assertEqual(state.history, history)

if __name__ == '__main__':
    unittest.main()
