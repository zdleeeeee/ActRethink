"""Run with python -m unittest eval.stop_control_checks; no live game needed."""

import threading
import unittest
from unittest.mock import Mock, patch

from eval.general_game.runtime import StopController
from eval.stop_control import (
    StoppableModel, current_stop, register_cleanup,
    stoppable_evaluation, stopping_executor,
)


class StopControlTests(unittest.TestCase):
    def test_global_hotkey_sets_event_without_foreground_window(self):
        with patch('ctypes.windll.user32.GetAsyncKeyState', return_value=0x8000):
            with StopController() as stop:
                self.assertTrue(stop.event.wait(1))
                with self.assertRaises(KeyboardInterrupt):
                    stop.check()

    def test_model_reset_runs_for_every_task(self):
        client = Mock()
        model = StoppableModel(client, StopController())
        model.reset()
        model.reset()
        self.assertEqual(client.reset.call_count, 2)

    def test_ctrl_c_during_action_abandons_async_http_and_cleans_up(self):
        started, release = threading.Event(), threading.Event()
        cleaned = Mock()

        def complete(_):
            started.set()
            release.wait(5)
            return 'late action'

        @stoppable_evaluation
        def run():
            register_cleanup(cleaned)
            model = StoppableModel(Mock(complete=complete), current_stop())
            with stopping_executor(max_workers=1) as executor:
                executor.submit(model.complete, [])
                self.assertTrue(started.wait(1))
                raise KeyboardInterrupt

        try:
            with patch('ctypes.windll.user32.GetAsyncKeyState', return_value=0):
                run()
            cleaned.assert_called_once()
            self.assertFalse(release.is_set())
            self.assertIsNone(current_stop())
        finally:
            release.set()

    def test_hotkey_abandons_pending_model_result(self):
        started, release = threading.Event(), threading.Event()
        stop = StopController()

        def complete(_):
            started.set()
            release.wait(5)
            return 'late action'

        def trigger():
            started.wait(1)
            stop.event.set()

        trigger_thread = threading.Thread(target=trigger)
        trigger_thread.start()
        try:
            with self.assertRaises(KeyboardInterrupt):
                StoppableModel(Mock(complete=complete), stop).complete([])
        finally:
            release.set()
            trigger_thread.join()

    def test_game_environments_stop_before_sending_input(self):
        from env.genshin.genshin_env import GenshinEnv
        from env.cyberpunk.cyberpunk_env import CyberpunkEnv
        for cls in (GenshinEnv, CyberpunkEnv):
            with self.subTest(environment=cls.__name__):
                game = cls.__new__(cls)
                game.stop_controller = StopController()
                game.stop_controller.event.set()
                with self.assertRaises(KeyboardInterrupt):
                    game._execute_one_step(((0, 0, 0), ['w']))

    def test_genshin_close_resumes_paused_game_once(self):
        from env.genshin.genshin_env import GenshinEnv
        game = GenshinEnv.__new__(GenshinEnv)
        game.running = True
        game.suspend_time = 1
        game.game_pid = 123
        game.capture = 'none'
        game._message_monitor = Mock()
        game._execute_no_op_action = Mock()
        game.resume_env = Mock()
        with patch('env.genshin.genshin_env.disconnect_from_proxy'), \
             patch('env.genshin.genshin_env.cv2.destroyAllWindows'):
            game.close()
            game.close()
        game.resume_env.assert_called_once()
        game._execute_no_op_action.assert_called_once()
        self.assertFalse(game.running)


if __name__ == '__main__':
    unittest.main()
