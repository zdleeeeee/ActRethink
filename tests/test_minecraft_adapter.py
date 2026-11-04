import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'evaluation-main'))
from env.minecraft.minecraft_env import MinecraftEnvAdapter

class FakeSim:
    def __init__(self):
        self.actions = []
        self.callbacks = []
    def noop_action(self):
        return dict.fromkeys(['forward','back','left','right','jump','sneak','sprint','attack','use','inventory','drop','pickItem', *[f'hotbar.{i}' for i in range(1,10)]], 0) | {'camera': np.zeros(2)}
    def reset(self):
        return {'image': np.zeros((4, 8, 3), dtype=np.uint8)}, {}
    def step(self, action):
        self.actions.append(action)
        return {'image': np.zeros((4,8,3), dtype=np.uint8)}, 1., False, False, {}
    def close(self):
        self.closed = True

class AdapterTests(unittest.TestCase):
    def make(self):
        sim = FakeSim()
        return MinecraftEnvAdapter(simulator=sim, settle_ticks=0), sim
    def test_duration_camera_and_release(self):
        env, sim = self.make(); env.reset(); sim.actions.clear()
        image, reward, term, trunc, info = env.step([((10, -2, 0), ['w', 'LMB'])] * 6)
        self.assertEqual(len(sim.actions), 4)
        np.testing.assert_allclose(np.sum([a['camera'] for a in sim.actions],axis=0), [-1.8,9.])
        self.assertTrue(all(a['forward'] and a['attack'] for a in sim.actions))
        self.assertEqual(reward, 4.)
        self.assertEqual(image.shape,(4,8,3))
        env.step([((0,0,0),[])]*6)
        self.assertTrue(all(not a['forward'] and not a['attack'] for a in sim.actions[4:]))
        self.assertAlmostEqual(info['adapter']['simulated_seconds'], .2)
    def test_invalid_chunk_is_atomic(self):
        env, sim = self.make(); env.reset(); sim.actions.clear()
        with self.assertRaises(ValueError):
            env.step([((0,0,0),[])]*5 + [((0,0,0),['f12'])])
        self.assertEqual(sim.actions, [])
    def test_hotbar_scroll_and_reset(self):
        env, sim = self.make(); env.reset(); sim.actions.clear()
        env.step([((0,0,0),['3'])]*6)
        self.assertEqual(env.hotbar_slot,3)
        env.step([((0,0,1),[])]*6)
        self.assertEqual(env.hotbar_slot,6)  # six wheel-up notches, wrapping
        env.reset(); sim.actions.clear(); self.assertEqual(env.hotbar_slot,1)
    def test_midpoint_keys(self):
        env, sim = self.make(); env.reset(); sim.actions.clear()
        env.step([((0,0,0),['w'] if i<3 else ['s']) for i in range(6)])
        self.assertEqual([a['forward'] for a in sim.actions],[1,1,0,0])
        self.assertEqual([a['back'] for a in sim.actions],[0,0,1,1])

    def test_termination_stops_chunk(self):
        env, sim = self.make(); env.reset(); sim.actions.clear()
        original = sim.step
        def done(action):
            obs, reward, _, _, info = original(action)
            return obs, reward, True, False, info
        sim.step = done
        _, reward, terminated, _, info = env.step([((0,0,0),[])]*6)
        self.assertTrue(terminated)
        self.assertEqual(len(sim.actions),1)
        self.assertEqual(info['adapter']['executed_ticks'],1)
        with self.assertRaises(RuntimeError): env.step([((0,0,0),[])]*6)
        env.close(); env.close()

    def test_invalid_mouse_and_length(self):
        env, sim = self.make(); env.reset(); sim.actions.clear()
        for chunk in ([((0,0,0),[])]*5,
                      [((float('nan'),0,0),[])]*6,
                      [((0,0,0),['1','2'])]*6):
            with self.assertRaises(ValueError): env.step(chunk)
        self.assertEqual(sim.actions,[])

    def test_commands_after_world_warmup(self):
        env, sim = self.make()
        env.settle_ticks = 2
        events = []
        class Commands:
            commands = []
            def after_reset(self, simulator, obs, info):
                events.append((len(simulator.actions), self.commands))
                return obs, info
        env._commands = Commands()
        env.reset({'custom_init_commands':['/time set day','/weather clear'], 'text':'test'})
        self.assertEqual(events,[(2,['/time set day']), (4,['/weather clear'])])
        self.assertEqual(len(sim.actions),7)

if __name__ == '__main__': unittest.main()
