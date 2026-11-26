"""Fixed system prefix and original server warm/cold preparation regression."""
import ast
import copy
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'evaluation-main'))
from eval.minecraft.coordination import SegmentContext

class Tests(unittest.TestCase):
    def test_session_reset_clears_old_control_anchor(self):
        tree=ast.parse((ROOT/'qwen3.5-weihao-history_reasoning_1004/server.py').read_text(encoding='utf-8'))
        node=next(n for n in tree.body if getattr(n,'name',None)=='SessionState')
        ns={'Req':lambda:SimpleNamespace(pos=0,rope_pos=0)}
        exec(compile(ast.Module(body=[node],type_ignores=[]),'server.py','exec'),ns)
        state=ns['SessionState']();state.persistent_user_prefix='old guidance'
        state.reset()
        self.assertIsNone(state.persistent_user_prefix)
        self.assertEqual(state.history,[])

    def test_segment_three_requests_and_unchanged_control_deduplication(self):
        segment=SegmentContext('rules <instruction>', 'dig')
        g1={'focus':'mine','strategy':'hold attack'}
        g2={'focus':'move','strategy':'change side'}
        first=segment.prepare(g1)
        second=segment.prepare(dict(reversed(list(g1.items()))))
        third=segment.prepare(g2)
        self.assertEqual(first[0],second[0]);self.assertEqual(second[0],third[0])
        self.assertEqual(json.loads(first[1]),{'segment_guidance':g1})
        self.assertIsNone(second[1]);self.assertFalse(second[2])
        self.assertTrue(third[2]);self.assertEqual(json.loads(third[1]),{'segment_guidance':g2})
        self.assertNotIn('guidance_version',third[1]);self.assertNotIn('s1_thought',third[1])
        self.assertFalse(first[2])

    def test_original_server_keeps_warm_history_and_replays_updated_user_text_after_reset(self):
        tree = ast.parse((ROOT/'qwen3.5-weihao-history_reasoning_1004/server.py').read_text(encoding='utf-8'))
        node = next(n for n in tree.body if getattr(n,'name',None)=='_prepare_chat')
        system = 'fixed rules and final goal'
        old_user={'role':'user','content':[{'type':'text','text':'version 1'}, {'type':'image_url','image_url':'old'}]}
        history=[old_user,{'role':'assistant','content':'action'}]
        state=SimpleNamespace(turn_kv_counts=[100],reasoning_context=object(),system_prompt=system,context_initialized=True)
        def parse(content): return '', (b'image',True)
        def unexpected_reset(*args,**kwargs): self.fail('dynamic guidance must not reset system/cache')
        ns=dict(copy=copy,json=json,io=io,_state=state,_context_scheme='reasoning_reprefill',_parse_user_content=parse,
                Image=SimpleNamespace(open=lambda _:SimpleNamespace(size=(1280,720))),
                _do_reset=unexpected_reset,_emit=lambda _:None,_measure_system_prefix=lambda _:2)
        exec(compile(ast.Module(body=[node],type_ignores=[]),'server.py','exec'),ns)
        current={'role':'user','content':[{'type':'text','text':'version 2 replaces version 1'}, {'type':'image_url','image_url':'current'}]}
        messages=[{'role':'system','content':system}]+copy.deepcopy(history)+[current]
        before=copy.deepcopy(messages)
        warm,images,_,_,cold=ns['_prepare_chat'](messages)
        self.assertFalse(cold);self.assertEqual(warm,[current]);self.assertEqual(len(images),1)
        self.assertEqual(state.turn_kv_counts,[100])
        # The existing KV-pressure path clears caches and retains selected history.
        state.context_initialized=False;state.turn_kv_counts=[]
        rebuilt,images,_,_,cold=ns['_prepare_chat'](messages)
        self.assertTrue(cold);self.assertEqual(rebuilt,messages);self.assertEqual(len(images),2)
        self.assertEqual(messages,before)
        self.assertIn('version 2',rebuilt[-1]['content'][0]['text'])
        state.persistent_user_prefix=json.dumps({'segment_guidance':{'strategy':'mine'}})
        rebuilt,_,_,_,_=ns['_prepare_chat'](messages)
        anchor_parts=[p for m in rebuilt if m['role']=='user' for p in m['content'] if p.get('text')==state.persistent_user_prefix]
        self.assertEqual(len(anchor_parts),1)
        self.assertEqual(messages,before)
        state.context_initialized=True;state.turn_kv_counts=[100]
        warm,_,_,_,_=ns['_prepare_chat'](messages)
        self.assertEqual(warm,[current])
        state.context_initialized=False;state.turn_kv_counts=[];state.persistent_user_prefix=None
        rebuilt,_,_,_,_=ns['_prepare_chat'](messages)
        self.assertEqual(rebuilt,messages)


if __name__=='__main__': unittest.main()
