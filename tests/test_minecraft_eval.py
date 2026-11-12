import base64
import json
import sys
import tempfile
import unittest
from unittest.mock import Mock
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'evaluation-main'))
from eval.minecraft.run_eval import encode_rgb_frame, run_episode
from env.minecraft.minecraft_env import MinecraftEnvAdapter

ACTION = '<|action_start|>0 0 0' + '<|action_sep|>W'*6 + '<|action_end|>'
class Env:
    def __init__(self, events, done=False, fail=False):
        self.events=events; self.done=done; self.fail=fail; self.closed=False
        self.validator=MinecraftEnvAdapter(simulator=SimpleNamespace(noop_action=lambda:{}), action_mapping="legacy")
    def reset(self, task):
        self.events.append('env.reset'); return np.full((8,8,3),[255,0,0],np.uint8),{}
    def validate_actions(self, actions): self.validator.validate_actions(actions)
    def step(self, action, thought=None):
        self.events.append('step')
        if self.fail: raise RuntimeError('step failed')
        return np.zeros((8,8,3),np.uint8),0.,self.done,False,{'adapter':{'executed_ticks':4}}
    def close(self): self.closed=True
class Client:
    def __init__(self, events, replies): self.events=events; self.replies=iter(replies); self.messages=[]
    def reset(self): self.events.append('client.reset')
    def complete(self, messages):
        self.events.append('complete'); self.messages.append(messages)
        value=next(self.replies)
        if isinstance(value,BaseException): raise value
        return value
class Tests(unittest.TestCase):
    def args(self, **kw): return SimpleNamespace(max_steps=kw.get('max_steps',2),reasoning=kw.get('reasoning',True), action_mapping=kw.get('action_mapping','legacy'))
    def test_main_uses_frozen_prompt_in_episode_configuration(self):
        from unittest.mock import patch
        from eval.minecraft.run_eval import main
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); task=root/'task.yaml'; task.write_text('text: use shield\n')
            snapshot=root/'prompt.txt';snapshot.write_text('FROZEN <thinking_mode> GOAL <instruction>')
            with patch.dict('os.environ',{'MINECRAFT_SYSTEM_PROMPT_FILE':str(snapshot)}), \
                 patch('eval.genshin.model_client.make_model_client',side_effect=RuntimeError('offline')):
                with self.assertRaisesRegex(RuntimeError,'offline'):
                    main(['--task-config',str(task),'--output-dir',str(root/'out'),'--direct-output','--reasoning'])
            config=json.loads((root/'out/config.json').read_text())
            self.assertEqual(config['initial_system_prompt'],'FROZEN Adaptive Thinking GOAL use shield')
            self.assertEqual(config['system_prompt_sha256'],hashlib.sha256(snapshot.read_bytes()).hexdigest())

    def test_rgb(self):
        image=np.zeros((8,8,3),np.uint8); image[:]=[255,0,0]
        jpg=base64.b64decode(encode_rgb_frame(image))
        decoded=cv2.imdecode(np.frombuffer(jpg,np.uint8),cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape,(720,1280,3)); self.assertGreater(decoded[100,100,2],240); self.assertLess(decoded[100,100,0],10)
    def run_case(self,replies,**kw):
        events=[]; env=Env(events,done=kw.pop('done',False),fail=kw.pop('fail',False)); client=Client(events,replies)
        with tempfile.TemporaryDirectory() as d:
            summary=run_episode(env,client,self.args(**kw),Path(d),'<thinking_mode> TARGET=<instruction>',{'text':'original'})
            records=[json.loads(x) for x in (Path(d)/'execution.jsonl').read_text().splitlines()]
            self.assertTrue((Path(d)/'final.png').exists())
        return summary,records,events,client,env
    def test_sync_thought_and_final_action(self):
        s,r,e,c,env=self.run_case(['<|thought_start|>new<|thought_end|>'+ACTION,ACTION])
        self.assertEqual(e,['client.reset','env.reset','complete','step','complete','step'])
        self.assertEqual(s['valid_actions'],2); self.assertTrue(env.closed)
        self.assertIn('TARGET=new',c.messages[1][0]['content'])
        self.assertEqual([m['role'] for m in c.messages[0]],['system','user'])
        self.assertIsNotNone(r[-1]['executed_action']); self.assertEqual(r[0]['observation_index'],0)
    def test_no_reasoning_keeps_goal(self):
        _,_,_,c,_=self.run_case(['<|thought_start|>new<|thought_end|>'+ACTION,ACTION],reasoning=False)
        self.assertIn('TARGET=original',c.messages[1][0]['content'])
    def test_empty_thought_keeps_goal(self):
        _,_,_,c,_=self.run_case([ACTION,ACTION]); self.assertIn('TARGET=original',c.messages[1][0]['content'])
    def test_three_bad_outputs(self):
        bad=ACTION.replace('>W','>F12')
        s,r,e,_,_=self.run_case(['invalid',bad,'invalid'],max_steps=20)
        self.assertEqual(s['stop_reason'],'consecutive_invalid_outputs'); self.assertEqual(s['fallback_actions'],3)
        self.assertEqual(e.count('step'),3); self.assertEqual(r[1]['raw_output'],bad)
        self.assertEqual(r[1]['executed_action'][0][1],[])
    def test_done_stops(self):
        s,r,e,_,_=self.run_case([ACTION],done=True)
        self.assertEqual(len(r),1); self.assertEqual(s['stop_reason'],'environment_terminated')
    def test_http_and_env_errors_cleanup(self):
        for reply,fail in [(RuntimeError('http failed'),False),(ACTION,True),(KeyboardInterrupt(),False)]:
            events=[]; env=Env(events,fail=fail); client=Client(events,[reply])
            with tempfile.TemporaryDirectory() as d:
                with self.assertRaises((RuntimeError,KeyboardInterrupt)):
                    run_episode(env,client,self.args(),Path(d),'TARGET=<instruction>',{'text':'original'})
                records=[json.loads(x) for x in (Path(d)/'execution.jsonl').read_text().splitlines()]
                self.assertIn('error',records[-1]); self.assertTrue((Path(d)/'report.json').exists())
            self.assertTrue(env.closed)
    def test_bad_mouse_is_not_silently_accepted(self):
        s,r,_,_,_=self.run_case([ACTION.replace('0 0 0','bad mouse'),ACTION])
        self.assertEqual(s['fallback_actions'],1)
        self.assertEqual(r[0]['fallback'],'empty_action')

    def test_mouse_whitespace_matches_shared_parser(self):
        for mouse in ['60  0 0','60\t0\t0']:
            s,r,_,_,_=self.run_case([ACTION.replace('0 0 0',mouse),ACTION])
            self.assertEqual(s['fallback_actions'],1)
            self.assertEqual(r[0]['fallback'],'empty_action')

    def test_v2_parser_preserves_mouse_totals_and_scroll_once(self):
        for dx,dy,wheel in [(1,-1,1),(7,-7,-1),(24,-12,7)]:
            reply = ACTION.replace('0 0 0', f'{dx} {dy} {wheel}')
            summary, records, _, _, _ = self.run_case([reply], max_steps=1, action_mapping='v2')
            self.assertEqual(summary['valid_actions'], 1)
            mouse = np.array([a[0] for a in records[0]['executed_action']])
            np.testing.assert_allclose(mouse.sum(axis=0), [dx,dy,wheel])
            self.assertEqual(np.count_nonzero(mouse[:,2]), 1)

    def test_video_is_saved_between_control_finish_and_environment_close(self):
        events=[];env=Env(events);client=Client(events,[ACTION])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            class Recorder:
                def save(self):
                    self_test.assertTrue((root/'episode_finished.json').exists())
                    self_test.assertFalse(env.closed)
                    events.append('save_video')
                    return {'status':'complete','decoded_frames':4}
            self_test=self
            def close():
                self.assertTrue((root/'video_saved.json').exists())
                events.append('close');env.closed=True
            env.close=close
            run_episode(env,client,self.args(max_steps=1),root,'<instruction>',{'text':'go'},recorder=Recorder())
            self.assertEqual(events[-2:],['save_video','close'])
            self.assertEqual(json.loads((root/'report.json').read_text())['video']['status'],'complete')

    def test_close_error_is_reported(self):
        events=[]; env=Env(events); client=Client(events,[ACTION])
        def fail_close(): raise RuntimeError('close failed')
        env.close=fail_close
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(RuntimeError,'close failed'):
                run_episode(env,client,self.args(max_steps=1),Path(d),'TARGET=<instruction>',{'text':'original'})
            self.assertEqual(json.loads((Path(d)/'report.json').read_text())['status'],'failed')

    def test_existing_http_client_payload(self):
        from eval.genshin.model_client import GenshinModelClient
        client=GenshinModelClient('http://unused/v1/chat/completions','stage3')
        response=Mock(); response.content=json.dumps({'choices':[{'message':{'content':ACTION}}]}).encode()
        client._session=Mock(); client._session.post.return_value=response
        messages=[{'role':'system','content':'prompt'},{'role':'user','content':[]}]
        self.assertEqual(client.complete(messages),ACTION)
        payload=json.loads(client._session.post.call_args.kwargs['data'])
        self.assertEqual(payload['messages'],messages)
        self.assertEqual(payload['chat_template_kwargs'],{'enable_thinking':False})

if __name__=='__main__': unittest.main()
