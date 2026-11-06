import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from model_serving.bf16_server import create_app, ContextLimit
class Backend:
    model_path='/stage3'; max_len=131072
    last_prompt_tokens=10; last_completion_tokens=3
    def __init__(self): self.calls=[]
    def generate(self,messages,max_tokens,force):
        self.calls.append((messages,max_tokens,force))
        return '<|action_start|>0 0 0<|action_sep|><|action_end|>'
class ApiTests(unittest.TestCase):
    def test_contract_and_reset(self):
        b=Backend(); c=TestClient(create_app(b,force_thinking_steps=2))
        h=c.get('/health').json()
        self.assertEqual(h['backend'],'transformers_bf16_sdpa')
        self.assertEqual(h['context_scheme'],'reasoning_reprefill')
        body={'messages':[{'role':'system','content':'goal'}, {'role':'user','content':[]}]}
        for _ in range(2): self.assertEqual(c.post('/v1/chat/completions',json=body).status_code,200)
        self.assertFalse(b.calls[0][2]); self.assertTrue(b.calls[1][2])
        self.assertEqual(len(b.calls[1][0]),4)
        body['messages'][0]['content']='new goal'
        c.post('/v1/chat/completions',json=body)
        self.assertEqual(len(b.calls[-1][0]),2)
        self.assertFalse(b.calls[-1][2])
        self.assertEqual(c.post('/reset').status_code,200)
        self.assertEqual(c.get('/health').json()['total_turns'],0)
    def test_bad_requests(self):
        c=TestClient(create_app(Backend()))
        self.assertEqual(c.post('/v1/chat/completions',json={'messages':[]}).status_code,400)
        self.assertEqual(c.post('/v1/chat/completions',json={'stream':True}).status_code,400)
    def test_compaction_retry(self):
        b=Backend(); original=b.generate
        def generate(messages,max_tokens,force):
            if len(messages)>2: raise ContextLimit()
            return original(messages,max_tokens,force)
        b.generate=generate; c=TestClient(create_app(b))
        body={'messages':[{'role':'system','content':'goal'}, {'role':'user','content':[]}]}
        for _ in range(2): self.assertEqual(c.post('/v1/chat/completions',json=body).status_code,200)
        self.assertEqual(len(b.calls[-1][0]),2)
if __name__=='__main__': unittest.main()
