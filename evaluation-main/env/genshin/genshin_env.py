import gymnasium as gym
from gymnasium import spaces
import numpy as np
import cv2
import threading
import time

from env import input_wrapper as pydirectinput
from eval.stop_control import current_stop, register_cleanup
from env.game_suspend import (
    GENSHIN_PROCESS_NAMES,
    list_game_processes,
    resume_process,
    suspend_process,
)
from env.genshin.onekey_reset import restore
from env.const_var import *
from env.genshin.message_monitor import MessageMonitor
from env.utils import run_with_timeout
from env.genshin.proxy_settings import disconnect_from_proxy

suspend_lock = threading.RLock()

MOUSE_BUTTON_MAPPING = {
    "LMB": "left",
    "MMB": "middle",
    "RMB": "right",
}

class GenshinEnv(gym.Env):
    process_names = GENSHIN_PROCESS_NAMES

    def __init__(self, obs_fps = 5, action_fps = 30, pause_waiting = False, max_step = 500, task = None, capture_device=0, capture='wgc', monitor_index=1):
        super(GenshinEnv, self).__init__()

        self.stop_controller = current_stop()
        self.obs_fps = obs_fps
        self.action_fps = action_fps
        self.action_duration = 1 / action_fps
        self.max_step = max_step
        self.cur_step = 0
        self.pause_waiting = pause_waiting

        obs_size = (1920, 1080)
        self.capture = capture

        # Observation space: A 1080P image (1920, 1080), pixel values in [0, 255]
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(obs_size[0], obs_size[1], 3), dtype=np.uint8
        )

        self.frame_num = 0
        self.active_keys = []
        self.frame_buffer = (0, None)
        self.running = True
        self.task = task
        self.challenge = False
        self.suspend_time = 0
        self.breathing_thread = None

        try:
            if capture == 'obs':
                # Initialize the video capture for streaming
                self.cap = cv2.VideoCapture(capture_device, cv2.CAP_DSHOW)
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, obs_size[0])
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, obs_size[1])

                # Verify camera setup
                if not self.cap.isOpened():
                    raise RuntimeError("Unable to open video stream")

                self.capture_thread = threading.Thread(target=self._capture_obs_frames)
                self.capture_thread.daemon = True
                self.capture_thread.start()
            elif capture == 'dxcam':
                import dxcam

                self.camera = dxcam.create(output_idx=0)
                self.camera.start(target_fps=60, video_mode=True)
            elif capture == 'wgc':
                from windows_capture import WindowsCapture, Frame, InternalCaptureControl

                capture = WindowsCapture(
                    cursor_capture=True,
                    monitor_index=monitor_index
                )
                
                @capture.event
                def on_frame_arrived(frame: Frame, capture_control: InternalCaptureControl):
                    self.frame_buffer = frame

                @capture.event
                def on_closed():
                    pass

                self.capture_control = capture.start_free_threaded()
        except Exception as e:
            raise RuntimeError("init capture failed")

        try:
            self._message_monitor = MessageMonitor()
            self._message_monitor.start()
        except Exception as e:
            raise RuntimeError("init message monitor failed")
        
        import ctypes
        VK_CAPITAL = 0x14
        if bool(ctypes.windll.user32.GetKeyState(VK_CAPITAL) & 1):
            pydirectinput.press("capslock")
        pydirectinput.keyUp('shift')
        pydirectinput.keyUp('alt')

        time.sleep(1)

        register_cleanup(self.close)

    def _check_stop(self):
        stop = getattr(self, "stop_controller", None)
        if stop is not None:
            stop.check()

    def _wait_action(self, seconds):
        stop = getattr(self, "stop_controller", None)
        if stop is not None:
            stop.wait(seconds)
        else:
            time.sleep(max(0, seconds))

    def resume_env(self):
        if not hasattr(self, "game_pid") or self.game_pid is None:
            raise RuntimeError("game_pid is not initialized")
        
        if self.pause_waiting:
            with suspend_lock:
                self.suspend_time = 0
                run_with_timeout(resume_process, 5, self.game_pid, self.challenge)

    def pause_env(self):
        if not hasattr(self, "game_pid") or self.game_pid is None:
            raise RuntimeError("game_pid is not initialized")
        
        if self.pause_waiting:
            with suspend_lock:
                if not self.running:
                    return
                self.suspend_time = time.time()
                run_with_timeout(suspend_process, 5, self.game_pid)

    def _ensure_breathing_thread(self):
        """Keep one watchdog alive whenever pause-waiting is enabled."""
        if not self.pause_waiting:
            return
        if self.breathing_thread and self.breathing_thread.is_alive():
            return

        self.breathing_thread = threading.Thread(
            target=self._breathing,
            name="genshin-pause-breathing",
            daemon=True,
        )
        self.breathing_thread.start()
        print("[pause-waiting] breathing watchdog started", flush=True)

    def _breathing(self):
        while self.running:
            try:
                with suspend_lock:
                    if self.running and self.suspend_time != 0 and time.time() - self.suspend_time > 15:
                        paused_for = time.time() - self.suspend_time
                        self.resume_env()
                        print(
                            f"[pause-waiting] paused for {paused_for:.1f}s; "
                            "resume for 0.05s",
                            flush=True,
                        )
                        time.sleep(0.05)
                        self.pause_env()
            except Exception as exc:
                # A transient OpenProcess/timeout failure must not permanently
                # disable the watchdog during a long first model inference.
                print(f"[pause-waiting] breathing cycle failed: {exc}", flush=True)
            time.sleep(0.1)

    def _capture_obs_frames(self):
        while self.running:
            try:
                ret, frame = self.cap.read()
                if ret:
                    self.frame_buffer = (self.frame_num, frame)
                    self.frame_num += 1
            except Exception as e:
                print("Error capturing frame")

    def _get_obs(self):
        self._check_stop()
        frame = None
        if self.capture == 'obs':
            _, frame = self.frame_buffer
        elif self.capture == 'dxcam' and self.running:
            frame = self.camera.get_latest_frame()
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        elif self.capture == 'wgc':
            frame = self.frame_buffer.convert_to_bgr().frame_buffer
        return frame

    def restore(self, backup_dir, account="test0423", password="test0423"):
        result = restore(backup_dir, False, account, password, self._message_monitor)
        if result != 0:
            print(f"restore failed with code: {result}")
            return result
        try:
            self.game_pid = list_game_processes(self.process_names)
            if self.pause_waiting:
                self.suspend_time = 0
                self._ensure_breathing_thread()
        except Exception as exc:
            raise RuntimeError("pause waiting init failed") from exc

        return 0

    def reset(self, task=None, seed=None, options=None):
        self._check_stop()
        super().reset(seed=seed)
        if task and task.task_name.startswith("TimedChallenge"):
            self.challenge = True
        else:
            self.challenge = False

        self.game_pid = list_game_processes(self.process_names)
        self._ensure_breathing_thread()
        
        self.resume_env()

        self.task = task
        if task:
            self.max_step = task.max_step * (self.obs_fps // 5)
            print("task.max_step", task.max_step)
            task.init_task()
            self._message_monitor.clear_messages()

        self.cur_step = 0
        obs = self._get_obs()

        self.pause_env()

        return obs

    def qidong(self, task=None, seed=None, options=None):
        return self.reset(task=task, seed=seed, options=options)

    def _refocus_game_window(self):
        import win32gui, win32process
        game_pid = getattr(self, "game_pid", None)
        if not game_pid:
            return
        def _find(hwnd, found):
            if win32gui.IsWindowVisible(hwnd):
                _, pid = win32process.GetWindowThreadProcessId(hwnd)
                if pid == game_pid:
                    found.append(hwnd)
            return True
        found = []
        win32gui.EnumWindows(_find, found)
        if found and win32gui.GetForegroundWindow() != found[0]:
            try:
                win32gui.SetForegroundWindow(found[0])
            except Exception:
                pass

    def step(self, action, *args, **kwargs):
        self._check_stop()
        self._refocus_game_window()
        self.resume_env()

        executed_step = 1
        protect_keys = kwargs.get("protect_keys", [])
        one_step = kwargs.get("one_step", False)
        if one_step:
            self._execute_one_step(action, protect_keys, *args)
        else:
            executed_step = self._execute(action, *args)

        self.pause_env()

        immediate = kwargs.get("immediate", False)
        if immediate:
            return

        # if self.pause_waiting:
        #     # Let in-flight capture frames arrive while the game stays paused.
        #     time.sleep(0.1)
        # elif self.capture == 'obs':
        #     time.sleep(0.05)


        if self.capture == 'obs':
            time.sleep(0.05)

        obs = self._get_obs()
        reward = 0
        self.cur_step += executed_step
        truncated = self.cur_step >= self.max_step
        done = False
        info = {}

        if self.task:
            message_list = self._message_monitor.get_all_messages()
            done, info = self.task.auto_finish(message_list, thought = kwargs.get("thought", ""))

        if info.get("died", False):
            truncated = True

        if done or truncated:
            self.resume_env()

            self._execute_no_op_action()
            
            if self.task:
                if "NPC" in self.task.prompt and truncated:
                    for _ in range(5):
                        pydirectinput.press('SPACE')
                        time.sleep(1)
                        finish, finish_info = self.task.auto_finish(self._message_monitor.get_all_messages())
                        done = finish or done
                        info.update(finish_info)
                        if done:
                            break
                time.sleep(2)
                screen_width, screen_height = pydirectinput.size()
                pydirectinput.moveTo(screen_width // 10 * 5, screen_height // 10 * 9)
                pydirectinput.click()
                time.sleep(2)

        return obs, reward, done, truncated, info

    def _execute(self, actions):
        for action in actions:
            self._execute_one_step(action)

        return len(actions) / (self.action_fps // self.obs_fps)

    def _execute_one_step(self, action, protect_keys=[]):
        self._check_stop()
        start_time = time.time()
        cur_mouse, cur_key = action[0], set(action[1])
        if {key.lower() for key in cur_key} & {"ctrl", "ctrlleft", "ctrlright"}:
            cur_key = {key for key in cur_key if key.lower() != "f12"}

        for k in protect_keys:
            if k in self.active_keys:
                cur_key.add(k)

        self.active_keys = set(self.active_keys)

        to_release = {x: 0 for x in self.active_keys - cur_key}
        to_press = {x: 1 for x in cur_key}
        self.active_keys = cur_key
        key_change = to_release.copy()
        key_change.update(to_press)
        for k, v in key_change.items():
            self._check_stop()
            if k in MOUSE_BUTTON_MAPPING:
                mouse_button = MOUSE_BUTTON_MAPPING[k]
                if v == 1:
                    pydirectinput.mouseDown(button=mouse_button)
                else:
                    pydirectinput.mouseUp(button=mouse_button)
            else:
                if v == 1:
                    pydirectinput.keyDown(k.lower())
                else:
                    pydirectinput.keyUp(k.lower())

        x ,y, w = cur_mouse
        if x!=0 or y!=0:
            pydirectinput.moveRel(x, y, relative=True)
        if w!=0:
            t = abs(w)
            for _ in range(t):
                pydirectinput.scroll(clicks=w//t)

        t = time.time()
        to_sleep = (start_time - t) + self.action_duration
        self._wait_action(max(0, to_sleep))


    def _execute_no_op_action(self):
        for key in self.active_keys:
            if key in MOUSE_BUTTON_MAPPING:
                pydirectinput.mouseUp(button=MOUSE_BUTTON_MAPPING[key])
            else:
                pydirectinput.keyUp(key.lower())

    def render(self, obs=None):
        if obs is not None:
            cv2.imshow('OBS Virtual Camera Frame', obs)
        else:
            cv2.imshow('OBS Virtual Camera Frame', self.frame_buffer[1])
        cv2.waitKey(1)

    def close(self):
        if getattr(self, "_closed", False):
            return
        self._closed = True
        # Stop the capture thread and release resources
        self.running = False
        self._execute_no_op_action()
        with suspend_lock:
            if self.suspend_time and getattr(self, "game_pid", None):
                self.resume_env()
        if self.capture == 'obs':
            if self.cap.isOpened():
                self.cap.release()
        elif self.capture == 'dxcam':
            self.camera.stop()
        elif self.capture == 'wgc':
            self.capture_control.stop()
        self._message_monitor.end()
        disconnect_from_proxy()
        cv2.destroyAllWindows()
