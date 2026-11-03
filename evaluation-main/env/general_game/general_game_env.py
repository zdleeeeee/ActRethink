"""General game environment following the Genshin/Cyberpunk environment API.

The operator opens the game. Attach by process name for automatic focus and
optional suspension, or use the foreground window in real-time mode.
"""

import threading
import time

import cv2
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from env import input_wrapper as pydirectinput


MOUSE_BUTTON_MAPPING = {"LMB": "left", "MMB": "middle", "RMB": "right"}


class GeneralGameEnv(gym.Env):
    def __init__(self, obs_fps=5, action_fps=30, pause_waiting=False,
                 max_step=500, task=None, capture_device=0, capture='wgc',
                 action_duration=None, enable_input=True, monitor_index=1,
                 *, stop_event=None, process_name=None):
        super().__init__()
        if obs_fps <= 0 or action_fps < obs_fps:
            raise ValueError("Expected action_fps >= obs_fps > 0")
        if pause_waiting and not process_name:
            raise ValueError("pause_waiting=True requires process_name")
        if task is not None:
            raise ValueError("GeneralGameEnv uses manual setup; task must be None")
        if capture not in {'wgc', 'dxcam', 'obs', 'none'}:
            raise ValueError(f"Unsupported capture backend: {capture}")
        self.obs_fps = obs_fps
        self.action_fps = action_fps
        self.action_duration = action_duration if action_duration is not None else 1 / action_fps
        self.max_step = max_step
        self.cur_step = 0
        self.pause_waiting = pause_waiting
        self.enable_input = enable_input
        self.task = task
        self.capture = capture
        self.monitor_index = monitor_index
        self.observation_space = spaces.Box(low=0, high=255, shape=(1080, 1920, 3), dtype=np.uint8)
        self.active_keys = set()
        self.frame_buffer = None
        self.frame_num = 0
        self.frame_lock = threading.Lock()
        self.running = True
        self.stop_event = stop_event if stop_event is not None else threading.Event()
        self.capture_closed = threading.Event()
        self.capture_control = None
        self.cap = None
        self.camera = None
        self.capture_thread = None
        self.game_hwnd = None
        self.game_pid = None
        self.process_name = process_name
        self.game_process = None
        self.process_suspended = False
        try:
            self._init_capture(capture_device)
        except BaseException:
            self.close()
            raise

    def _check_stop(self):
        if self.stop_event.is_set():
            raise KeyboardInterrupt
        if not self.running:
            raise RuntimeError("Environment is closed")

    def _wait(self, seconds):
        if self.stop_event.wait(max(0, seconds)):
            raise KeyboardInterrupt

    def _init_capture(self, capture_device):
        if self.capture == 'wgc':
            from windows_capture import WindowsCapture, Frame, InternalCaptureControl
            capture = WindowsCapture(cursor_capture=True, monitor_index=self.monitor_index)

            @capture.event
            def on_frame_arrived(frame: Frame, capture_control: InternalCaptureControl):
                with self.frame_lock:
                    self.frame_buffer = frame.convert_to_bgr().frame_buffer.copy()
                    self.frame_num += 1

            @capture.event
            def on_closed():
                self.capture_closed.set()

            self.capture_control = capture.start_free_threaded()
        elif self.capture == 'dxcam':
            import dxcam
            self.camera = dxcam.create(output_idx=self.monitor_index - 1, output_color="BGR")
            self.camera.start(target_fps=60, video_mode=True)
            self.capture_thread = threading.Thread(target=self._capture_dxcam_frames, daemon=True)
            self.capture_thread.start()
        elif self.capture == 'obs':
            self.cap = cv2.VideoCapture(capture_device, cv2.CAP_DSHOW)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            if not self.cap.isOpened():
                raise RuntimeError("Unable to open video stream")
            self.capture_thread = threading.Thread(target=self._capture_obs_frames, daemon=True)
            self.capture_thread.start()

    def _capture_obs_frames(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                with self.frame_lock:
                    self.frame_buffer = frame
                    self.frame_num += 1
            else:
                time.sleep(0.01)

    def _capture_dxcam_frames(self):
        while self.running:
            frame = self.camera.get_latest_frame()
            if frame is not None:
                with self.frame_lock:
                    self.frame_buffer = frame.copy()
                    self.frame_num += 1

    def _get_obs(self):
        self._check_stop()
        if self.capture == 'none':
            return None
        deadline = time.monotonic() + 10
        while True:
            self._check_stop()
            if self.capture_closed.is_set():
                raise RuntimeError("Screen capture closed")
            with self.frame_lock:
                if self.frame_buffer is not None:
                    return self.frame_buffer.copy()
            if time.monotonic() >= deadline:
                raise RuntimeError("No screenshot received within 10 seconds")
            self._wait(0.01)

    def reset(self, task=None, seed=None, options=None):
        super().reset(seed=seed)
        self._check_stop()
        if task is not None:
            raise ValueError("GeneralGameEnv uses manual setup; task must be None")
        self._execute_no_op_action()
        self.resume_env()
        if self.process_name:
            self._attach_game()
            self._refocus_game_window()
        if self.enable_input:
            import win32gui
            import win32process
            if not self.process_name:
                self.game_hwnd = win32gui.GetForegroundWindow()
                _, self.game_pid = win32process.GetWindowThreadProcessId(self.game_hwnd)
            import ctypes
            if ctypes.windll.user32.GetKeyState(0x14) & 1:
                pydirectinput.press("capslock")
            pydirectinput.keyUp('shift')
            pydirectinput.keyUp('alt')
        self.task = task
        self.cur_step = 0
        self.resume_env()
        if self.process_name and self.capture != 'none':
            # Discard the terminal frame captured before focusing the game.
            with self.frame_lock:
                self.frame_buffer = None
        obs = self._get_obs()
        self.pause_env()
        return obs

    def qidong(self, task=None, seed=None, options=None):
        return self.reset(task=task, seed=seed, options=options)

    def _attach_game(self):
        import psutil
        import win32gui
        import win32process

        processes = {}
        for process in psutil.process_iter(['name']):
            try:
                if (process.info['name'] or '').casefold() == self.process_name.casefold():
                    processes[process.pid] = process
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        windows = []

        def collect(hwnd, _):
            if win32gui.IsWindowVisible(hwnd):
                _, pid = win32process.GetWindowThreadProcessId(hwnd)
                if pid in processes:
                    windows.append((pid, hwnd))
            return True

        win32gui.EnumWindows(collect, None)
        if not windows:
            raise RuntimeError(f"No visible window for running game process {self.process_name!r}")
        if len({pid for pid, _ in windows}) > 1:
            raise RuntimeError(f"Multiple games match {self.process_name!r}; keep only one instance open")
        self.game_pid, self.game_hwnd = windows[0]
        self.game_process = processes[self.game_pid]
        print(f"Attached to {self.process_name} (PID {self.game_pid})", flush=True)

    def _refocus_game_window(self):
        self._check_stop()
        if self.enable_input and self.game_hwnd:
            import win32gui
            if not win32gui.IsWindow(self.game_hwnd):
                raise RuntimeError("The selected game window has closed")
            if win32gui.GetForegroundWindow() != self.game_hwnd:
                if win32gui.IsIconic(self.game_hwnd):
                    import win32con
                    win32gui.ShowWindow(self.game_hwnd, win32con.SW_RESTORE)
                win32gui.SetForegroundWindow(self.game_hwnd)
                if win32gui.GetForegroundWindow() != self.game_hwnd:
                    raise RuntimeError("Unable to focus the game window")

    def pause_env(self):
        if self.pause_waiting and self.game_process and not self.process_suspended:
            self.game_process.suspend()
            self.process_suspended = True

    def resume_env(self):
        if self.process_suspended:
            import psutil
            try:
                self.game_process.resume()
            except psutil.NoSuchProcess:
                pass
            self.process_suspended = False

    def step(self, action, *args, **kwargs):
        try:
            self.resume_env()
            self._refocus_game_window()
            executed_step = 1
            if kwargs.get("one_step", False):
                self._execute_one_step(action, kwargs.get("protect_keys", []))
            else:
                executed_step = self._execute(action)
            self.pause_env()
            if kwargs.get("immediate", False):
                return
            if self.capture == 'obs':
                self._wait(0.05)
            obs = self._get_obs()
            self.cur_step += executed_step
            truncated = self.cur_step >= self.max_step
            if truncated:
                self.resume_env()
                self._execute_no_op_action()
            return obs, 0, False, truncated, {}
        except BaseException:
            try:
                self.resume_env()
            finally:
                self._execute_no_op_action()
            raise

    def _execute(self, actions):
        for action in actions:
            self._execute_one_step(action)
        return len(actions) / (self.action_fps // self.obs_fps)

    def _set_key(self, key, pressed):
        if key in MOUSE_BUTTON_MAPPING:
            function = pydirectinput.mouseDown if pressed else pydirectinput.mouseUp
            function(button=MOUSE_BUTTON_MAPPING[key])
        else:
            function = pydirectinput.keyDown if pressed else pydirectinput.keyUp
            function(key.lower())

    def _execute_one_step(self, action, protect_keys=None):
        self._check_stop()
        if not self.enable_input:
            self._wait(self.action_duration)
            return
        started = time.monotonic()
        mouse, keys = action
        desired = {key if key in MOUSE_BUTTON_MAPPING else key.lower() for key in keys}
        desired.update(set(protect_keys or []) & self.active_keys)
        # Reserve the stop chord for the operator.
        if desired & {"ctrl", "ctrlleft", "ctrlright"}:
            desired.discard("f12")
        for key in self.active_keys - desired:
            self._check_stop()
            self._set_key(key, False)
        self.active_keys &= desired
        # Match the existing environments: repeat keyDown for held keys and
        # retain the final slice's keys until the next action or cleanup.
        for key in desired:
            self._check_stop()
            self.active_keys.add(key)
            self._set_key(key, True)
        x, y, wheel = mouse
        self._check_stop()
        if x or y:
            pydirectinput.moveRel(x, y, relative=True)
        for _ in range(abs(wheel)):
            self._check_stop()
            pydirectinput.scroll(clicks=1 if wheel > 0 else -1)
        self._wait(self.action_duration - (time.monotonic() - started))

    def _execute_no_op_action(self):
        for key in list(self.active_keys):
            self._set_key(key, False)
            self.active_keys.discard(key)

    def render(self, obs=None):
        if obs is None:
            obs = self._get_obs()
        if obs is not None:
            cv2.imshow('OBS Virtual Camera Frame', obs)
            cv2.waitKey(1)

    def close(self):
        self.running = False
        try:
            try:
                self.resume_env()
            finally:
                self._execute_no_op_action()
        finally:
            if self.capture_control is not None:
                self.capture_control.stop()
                self.capture_control = None
            if self.camera is not None:
                self.camera.stop()
            if self.cap is not None:
                self.cap.release()
            if self.capture_thread is not None:
                self.capture_thread.join(timeout=1)
