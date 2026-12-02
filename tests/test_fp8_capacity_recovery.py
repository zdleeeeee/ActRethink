"""Exercise original server capacity/retry functions without loading CUDA or weights."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

class Tests(unittest.TestCase):
    def test_sparse_history_is_evicted_until_cold_request_fits(self):
        path = Path(__file__).resolve().parents[1] / 'qwen3.5-weihao-history_reasoning_1004/server.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        names = {'_check_capacity', '_reset_reasoning_segment', '_handle_chat'}
        code = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names], type_ignores=[])
        class Overflow(Exception): pass
        class HTTPError(Exception):
            def __init__(self, **kw): self.status_code=kw['status_code']
        context = SimpleNamespace(continuous=[], reasoning=[['old1'], ['old2'], ['old3']])
        state = SimpleNamespace(reasoning_context=context, req=SimpleNamespace(pos=0), turn_kv_counts=[], total_turns=0)
        # messages is recomputed by the helper after each eviction.
        context.messages=[]
        ns = dict(_state=state, _executor=SimpleNamespace(max_len=10), _context_scheme='reasoning_reprefill',
                  _stateless=False, _KVOverflow=Overflow, HTTPException=HTTPError,
                  _emit=lambda e:None, _do_reset=lambda **kw:None, _check_idle_reset=lambda:None,
                  _reasoning_messages=lambda m:m)
        context.clear_continuous=lambda:context.continuous.clear()
        exec(compile(code,str(path),'exec'),ns)
        calls=[]
        def run(*args):
            calls.append(len(context.reasoning))
            ns['_check_capacity'](4 + len(context.reasoning)*4)
            return 'ok', {}
        ns['_run_turn']=run
        self.assertEqual(ns['_handle_chat']([], 10)[0], 'ok')
        self.assertEqual(calls,[3,2,1])
        context.reasoning=[]
        with self.assertRaises(HTTPError) as caught:
            ns['_check_capacity'](11)
        self.assertEqual(caught.exception.status_code,507)

if __name__=='__main__': unittest.main()
