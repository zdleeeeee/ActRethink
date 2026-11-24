import copy
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'evaluation-main'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from minecraft_fixtures import RULES, INFO, Client, ACTION, ScoredEnv
from eval.minecraft.run_eval import run_episode
class Tests(unittest.TestCase):
    def run_test(self,env,client,rules=RULES,steps=5):
        with tempfile.TemporaryDirectory() as d:
            args=SimpleNamespace(max_steps=steps,reasoning=True)
            result=run_episode(env,client,args,Path(d),'target=<instruction>',{'text':'kill','evaluation':rules})
            initial=json.loads((Path(d)/'initial_state.json').read_text())
            self.assertTrue((Path(d)/'episode_started.json').exists())
            terminal=json.loads((Path(d)/'episode_finished.json').read_text())
            self.assertEqual(terminal['task_outcome'],result['task_outcome'])
        return result,initial
    def test_success_and_private_metadata(self):
        events=[];env=ScoredEnv(events);client=Client(events,[ACTION])
        result,initial=self.run_test(env,client)
        self.assertEqual(result['task_outcome']['status'],'success');self.assertEqual(result['steps'],1)
        self.assertTrue(initial['passed']);self.assertTrue(env.closed)
        self.assertNotIn('kill_entity',str(client.messages))
    def test_invalid_initial_state_never_requests_action(self):
        events=[];env=ScoredEnv(events,invalid=True);client=Client(events,[])
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):run_episode(env,client,SimpleNamespace(max_steps=5,reasoning=True),Path(d),'target=<instruction>',{'text':'kill','evaluation':RULES})
            self.assertEqual(json.loads((Path(d)/'report.json').read_text())['task_outcome']['status'],'invalid_initial_state')
        self.assertNotIn('complete',events);self.assertTrue(env.closed)
    def test_game_budget(self):
        events=[];result,_=self.run_test(ScoredEnv(events,success=False),Client(events,[ACTION]*5))
        self.assertEqual(result['task_outcome']['reason'],'game_timeout')
        self.assertEqual(result['task_outcome']['game_ticks'],20)
    def test_no_action_if_deadline_passes_during_validation(self):
        events=[]
        class SlowValidate(ScoredEnv):
            def validate_actions(self,actions):time.sleep(.2)
        rules=copy.deepcopy(RULES);rules['limits']['wall_seconds']=.1
        result,_=self.run_test(SlowValidate(events),Client(events,[ACTION]),rules)
        self.assertEqual(result['task_outcome']['reason'],'wall_timeout')
        self.assertNotIn('step',events)
    def test_wall_budget_while_http_pending(self):
        events=[];env=ScoredEnv(events,success=False)
        class SlowClient(Client):
            def complete(self,messages):time.sleep(.2);return ACTION
        rules=copy.deepcopy(RULES);rules['limits']['wall_seconds']=.01
        result,_=self.run_test(env,SlowClient(events,[]),rules)
        self.assertEqual(result['task_outcome']['reason'],'wall_timeout')
        self.assertNotIn('step',events);self.assertTrue(env.closed)
if __name__=='__main__':unittest.main()
