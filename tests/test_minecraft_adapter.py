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

    def test_v2_preserves_short_buttons_in_every_source_slice(self):
        # Every 33ms pulse must reach at least one 50ms tick, including slices 2/5.
        for source in range(6):
            sim = FakeSim()
            env = MinecraftEnvAdapter(simulator=sim, settle_ticks=0, action_mapping='v2')
            env.reset(); sim.actions.clear()
            env.step([((0,0,0), ['e','LMB'] if i == source else []) for i in range(6)])
            self.assertTrue(any(a['inventory'] for a in sim.actions), source)
            self.assertTrue(any(a['attack'] for a in sim.actions), source)
            self.assertEqual(len(sim.actions), 4)

    def test_v2_reports_actual_ticks_and_rejects_missing_engine_key(self):
        sim = FakeSim()
        env = MinecraftEnvAdapter(simulator=sim, settle_ticks=0, action_mapping='v2')
        env.reset(); sim.actions.clear()
        _,_,_,_,info = env.step([((1/6,-1/6,0), [])]*6)
        np.testing.assert_allclose([a['camera'] for a in sim.actions], [[-.0375,.0375]]*4)
        self.assertEqual(info['adapter']['action_mapping'], 'v2')
        self.assertEqual(len(info['adapter']['tick_actions']), 4)
        # Installed HumanSurvival has no drop; never silently pretend Q worked.
        original = sim.noop_action
        def without_drop():
            action = original(); action.pop('drop'); return action
        sim.noop_action = without_drop
        sim.actions.clear()
        with self.assertRaisesRegex(ValueError, 'drop'):
            env.step([((0,0,0), ['q'])]*6)
        self.assertEqual(sim.actions, [])

    def test_v2_model_reply_reaches_ticks_without_mouse_or_wheel_loss(self):
        from eval.minecraft.actions import parse_minecraft_output
        for dx,dy,wheel,slot in [(1,-1,1,9),(7,-7,-1,2),(24,-12,7,3)]:
            sim = FakeSim()
            env = MinecraftEnvAdapter(simulator=sim, settle_ticks=0, action_mapping='v2')
            env.reset(); sim.actions.clear()
            raw = '<|action_start|>'+f'{dx} {dy} {wheel}'+'<|action_sep|>W'*6+'<|action_end|>'
            thought, actions = parse_minecraft_output(raw, 'v2')
            env.validate_actions(actions)
            self.assertEqual(sim.actions, [])  # Validation has no side effects.
            env.step(actions)
            np.testing.assert_allclose(np.sum([a['camera'] for a in sim.actions], axis=0), [dy*.15,dx*.15])
            self.assertTrue(all(a['forward'] for a in sim.actions))
            self.assertTrue(all(a[f'hotbar.{slot}'] for a in sim.actions))
            self.assertEqual(env.hotbar_slot,slot)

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
