import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'evaluation-main'))
from eval.minecraft.task_evaluation import TaskEvaluator

RULES={'task_id':'zombie_test','success':{'stat':'kill_entity','key':'zombie','delta':1},
       'limits':{'game_seconds':1.,'wall_seconds':10.},
       'initial':{'location':{'xpos':.5,'ypos':100.,'zpos':.5,'yaw':0.,'pitch':0.},
                  'position_tolerance':.1,'angle_tolerance':1.,'health':20.,
                  'equipment':{'mainhand':'diamond_sword'}}}
INFO={'location_stats':dict(xpos=.5,ypos=100.,zpos=.5,yaw=0.,pitch=0.),
      'health':20.,'equipped_items':{'mainhand':{'type':'diamond_sword','damage':0}},
      'kill_entity':{'zombie':4},'custom':{}}
class Tests(unittest.TestCase):
    def make(self):
        e=TaskEvaluator(RULES); e.begin(copy.deepcopy(INFO),now=100.); return e
    def test_kills_use_delta_and_success_before_budget(self):
        e=self.make(); info=copy.deepcopy(INFO)
        self.assertEqual(e.update(info,4,now=101.)['status'],'running')
        info['kill_entity']['zombie']=5
        self.assertEqual(e.update(info,16,now=102.)['status'],'success')
    def test_initial_conditions_rejected(self):
        e=TaskEvaluator(RULES); bad=copy.deepcopy(INFO);bad['location_stats']['xpos']=2
        with self.assertRaises(ValueError):e.begin(bad,now=0.)
        self.assertFalse(e.initial_check['passed'])
    def test_missing_telemetry_rejected(self):
        bad=copy.deepcopy(INFO);bad.pop('kill_entity')
        with self.assertRaises(ValueError):TaskEvaluator(RULES).begin(bad,now=0.)
    def test_budget_requires_complete_action_chunks(self):
        rules=copy.deepcopy(RULES);rules['limits']['game_seconds']=.05
        with self.assertRaisesRegex(ValueError,'0.2'):TaskEvaluator(rules)
    def test_marker_must_pass(self):
        rules=copy.deepcopy(RULES);rules['initial']['marker']={'type':'gold_block'}
        bad=copy.deepcopy(INFO);bad['voxels']=[{'type':'minecraft:redstone_block'}]
        with self.assertRaises(ValueError):TaskEvaluator(rules).begin(bad)
        bad['voxels']=[{'type':'minecraft:gold_block'}]
        self.assertTrue(TaskEvaluator(rules).begin(bad)['passed'])
    def test_death(self):
        e=self.make();bad=copy.deepcopy(INFO);bad['health']=0
        self.assertEqual(e.update(bad,4,now=101.)['reason'],'player_dead')
    def test_game_timeout(self):
        e=self.make(); result=e.update(INFO,20,now=101.)
        self.assertEqual(result['status'],'timeout');self.assertEqual(result['reason'],'game_timeout')
    def test_wall_timeout(self):
        e=self.make();self.assertEqual(e.check_wall(now=110.)['reason'],'wall_timeout')
    def test_counter_regression_is_error(self):
        e=self.make();bad=copy.deepcopy(INFO);bad['kill_entity']['zombie']=0
        with self.assertRaises(ValueError): e.update(bad,4,now=101.)
if __name__=='__main__':unittest.main()
