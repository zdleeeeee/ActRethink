import json
from pathlib import Path
import sys
import time
import threading
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'evaluation-main'))
from eval.minecraft.coordination import load_config
from eval.minecraft.event_coordination import EventCoordinator
from eval.minecraft.r2_coordination import R2Coordinator

ROOT=Path(__file__).resolve().parents[1]

class Client:
    model='fake'
    def __init__(self, blocked=False):
        self.release=threading.Event()
        if not blocked: self.release.set()
    def complete(self, body):
        self.release.wait(2)
        return {'choices':[{'finish_reason':'stop','message':{'content':'继续当前任务。'}}]}

class Tests(unittest.TestCase):
    def make(self, cls=R2Coordinator, blocked=False, execution_mode='realtime'):
        config=load_config(ROOT/'configs/r2/failure_v1/event.json')
        self.now=[0.];self.events=[];self.client=Client(blocked)
        self.c=cls(config,'goal',self.events.append,lambda im:'AA==',client=self.client,clock=lambda:self.now[0])
        self.c.execution_time_mode=execution_mode
        self.add_frame(0)
        self.c.advance(0,'')
        return self.c
    def add_frame(self,tick):
        self.c.observe(tick,np.zeros((8,8,3),dtype=np.uint8))
        self.c.evidence.queue.join()
    def finish(self):
        for _ in range(200):
            if self.c.pending and not self.c.pending['queue'].empty():
                self.c.poll();return
            time.sleep(.001)
        self.fail('worker did not finish')
    def tearDown(self):
        if hasattr(self,'c'):
            self.client.release.set();self.c.close()
    def test_wall_clock_deadline_and_each_send_restarts_timer(self):
        c=self.make();self.finish()
        self.now[0]=19.99;self.add_frame(100);c.advance(100,'');self.assertEqual(c.calls,1)
        self.now[0]=20.;c.advance(101,'');self.assertEqual(c.calls,2);self.finish()
        self.now[0]=39.99;self.add_frame(120);c.advance(120,'');self.assertEqual(c.calls,2)
        self.now[0]=40.;c.advance(121,'');self.assertEqual(c.calls,3)
    def test_event_send_resets_fallback_timer(self):
        c=self.make();self.finish()
        self.now[0]=10.;self.add_frame(220);c.advance(220,'求助：目前受阻');self.assertEqual(c.calls,2);self.finish()
        self.now[0]=20.;self.add_frame(420);c.advance(420,'求助：目前受阻');self.assertEqual(c.calls,2)
        self.now[0]=30.;c.advance(421,'求助：目前受阻');self.assertEqual(c.calls,3)
    def test_busy_request_defers_without_concurrent_or_catchup_burst(self):
        c=self.make(blocked=True)
        self.now[0]=25.;self.add_frame(500);c.advance(500,'');self.assertEqual(c.calls,1)
        self.client.release.set()
        for _ in range(200):
            if not c.pending['queue'].empty():break
            time.sleep(.001)
        c.advance(501,'');self.assertEqual(c.calls,2);self.finish()
        c.advance(502,'');self.assertEqual(c.calls,2)
    def test_plain_event_variant_has_no_periodic_fallback(self):
        c=self.make(EventCoordinator);self.finish()
        self.now[0]=40.;self.add_frame(800);c.advance(800,'');self.assertEqual(c.calls,1)
    def test_request_and_evidence_have_no_categories(self):
        c=self.make();self.finish()
        request=next(e['request'] for e in self.events if e.get('event')=='s2_completed')
        text=json.loads(request['messages'][1]['content'][0]['text'])
        self.assertNotIn('kind',text['本次求助'])

    def test_pause_uses_400_actual_ticks_not_wall_wait_and_accepts_fresh_game_observation(self):
        c=self.make(execution_mode='pause')
        self.now[0]=10000.
        self.finish()
        self.assertEqual(c.version,1)
        self.add_frame(399);c.advance(399,'');self.assertEqual(c.calls,1)
        self.add_frame(400);c.advance(400,'');self.assertEqual(c.calls,2);self.finish()
        self.now[0]=20000.
        c.advance(799,'');self.assertEqual(c.calls,2)
        self.add_frame(800);c.advance(800,'');self.assertEqual(c.calls,3)

    def test_pause_help_resets_tick_timer(self):
        c=self.make(execution_mode='pause');self.finish()
        self.add_frame(220);c.advance(220,'求助：目前受阻');self.assertEqual(c.calls,2);self.finish()
        self.add_frame(619);c.advance(619,'求助：目前受阻');self.assertEqual(c.calls,2)
        self.add_frame(620);c.advance(620,'求助：目前受阻');self.assertEqual(c.calls,3)

    def test_pause_busy_request_defers_review_without_burst(self):
        c=self.make(blocked=True,execution_mode='pause')
        self.add_frame(400);c.advance(400,'');self.assertEqual(c.calls,1)
        self.client.release.set()
        for _ in range(200):
            if not c.pending['queue'].empty():break
            time.sleep(.001)
        c.advance(401,'');self.assertEqual(c.calls,2);self.finish()
        c.advance(402,'');self.assertEqual(c.calls,2)

if __name__=='__main__':unittest.main()
