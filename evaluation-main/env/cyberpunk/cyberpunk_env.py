import gymnasium as gym
from gymnasium import spaces
import numpy as np
import cv2
import threading
import time
import psutil

from env import input_wrapper as pydirectinput
from eval.stop_control import current_stop, register_cleanup
from env.game_suspend import (
    CYBERPUNK_PROCESS_NAMES,
    list_game_processes,
    resume_process,
    suspend_process,
)
from env.const_var import EMPTY_KEYBOARD_ACTION, EMPTY_MOUSE_ACTION, NUM_CHUNK
from env.utils import run_with_timeout
from .cet_bridge import CyberpunkBridge
from .onekey_reset import restore as restore_game

suspend_lock = threading.RLock()

MOUSE_BUTTON_MAPPING = {
    "LMB": "left",
    "MMB": "middle",
    "RMB": "right",
}

class GameProcessExited(RuntimeError):
    """The game process disappeared; the current task can be reloaded."""


class CyberpunkEnv(gym.Env):
    def __init__(
        self,
        obs_fps=5,
        action_fps=30,
        pause_waiting=False,
        max_step=500,
        task=None,
        capture_device=0,
        capture='wgc',
        action_duration=None,
        enable_input=True,
        monitor_index=1,
    ):
        super(CyberpunkEnv, self).__init__()

        self.stop_controller = current_stop()
        self.obs_fps = obs_fps
        self.action_fps = action_fps
        self.action_duration = action_duration if action_duration is not None else 1 / action_fps
        self.max_step = max_step
        self.cur_step = 0
        self.pause_waiting = pause_waiting
        self.enable_input = enable_input

        obs_size = (1920, 1080)
        self.capture = capture

        # Observation space: A 1080P image (1920, 1080), pixel values in [0, 255]
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(obs_size[0], obs_size[1], 3), dtype=np.uint8
        )

        self.frame_num = 0
        self.active_keys = set()
        self.input_lock = threading.RLock()
        self.input_error = None
        self.input_process = None
        self.input_monitor_stop = threading.Event()
        self.input_thread = None
        self.frame_buffer = (0, None)
        self.running = True
        self.task = task
        self.challenge = False
        self.suspend_time = 0
        self.breathing_thread = None

        self.bridge = CyberpunkBridge()
        self.event_offset = self.bridge.event_log.size()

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
                    draw_border=False,
                    monitor_index=monitor_index
                )
                
                @capture.event
                def on_frame_arrived(frame: Frame, capture_control: InternalCaptureControl):
                    self.frame_buffer = frame

                @capture.event
                def on_closed():
                    pass

                self.capture_control = capture.start_free_threaded()
            elif capture == 'none':
                pass
        except Exception as e:
            raise RuntimeError("init capture failed")
        time.sleep(1)

        register_cleanup(self.close)

    def _check_stop(self):
        stop = getattr(self, "stop_controller", None)
        if stop is not None:
            stop.check()

    def _check_input_target(self):
        import win32gui
        import win32process
        if self.input_error:
            raise self.input_error
        process = self.input_process
        try:
            alive = process is not None and process.is_running() and process.name() in CYBERPUNK_PROCESS_NAMES
        except psutil.Error:
            alive = False
        if not alive:
            self.input_error = GameProcessExited("Game process exited; evaluation input stopped.")
            self._execute_no_op_action()
            raise self.input_error
        try:
            foreground = win32process.GetWindowThreadProcessId(win32gui.GetForegroundWindow())[1] == process.pid
        except Exception:
            foreground = False
        if not foreground:
            self._execute_no_op_action()
        return foreground

    def _monitor_input(self):
        # Independent of model requests and the potentially long restore lock.
        while not self.input_monitor_stop.wait(0.05):
            with self.input_lock:
                if self.input_process is None:
                    continue
                try:
                    self._check_input_target()
                except Exception as exc:
                    self.input_error = exc
                    self._execute_no_op_action()
                    print(f"Input safety monitor stopped evaluation: {exc}", flush=True)
                    return

    def _send_input(self, function=None, *args, held_key=None, **kwargs):
        waiting = False
        while not self.input_monitor_stop.is_set():
            self._check_stop()
            with self.input_lock:
                if self._check_input_target():
                    if waiting:
                        print("[input-safety] Game foreground restored; continuing evaluation.", flush=True)
                    if function is not None:
                        result = function(*args, **kwargs)
                        if held_key is not None:
                            self.active_keys.add(held_key)
                        return result
                    return
            if not waiting:
                print("[input-safety] Game lost focus; inputs released. Waiting for game foreground.", flush=True)
                waiting = True
            # Never hold the input lock while waiting: the watchdog must still
            # detect a crash, and close() must be able to release inputs.
            self.input_monitor_stop.wait(0.05)
        raise RuntimeError("Evaluation input stopped.")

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
            name="cyberpunk-pause-breathing",
            daemon=True,
        )
        self.breathing_thread.start()
        print("[pause-waiting] breathing watchdog started", flush=True)

    def _breathing(self):
        while self.running:
            try:
                with suspend_lock:
                    if self.running and not self.input_error and self.suspend_time != 0 and time.time() - self.suspend_time > 15:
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
        with self.input_lock:
            if self.input_process is not None:
                self._check_input_target()
        frame = None
        if self.capture == 'obs':
            _, frame = self.frame_buffer
        elif self.capture == 'dxcam' and self.running:
            frame = self.camera.get_latest_frame()
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        elif self.capture == 'wgc':
            frame = self.frame_buffer.convert_to_bgr().frame_buffer
        return frame

    def restore(self, backup_name, target_slot=None, launch_timeout=120.0, load_wait=8.0, load_retries=3):
        if load_retries < 0:
            raise ValueError("load_retries must be non-negative")
        with self.input_lock:
            if self.input_error:
                raise self.input_error
            self._execute_no_op_action()
            self.input_process = None
        self.last_restore_attempts = []
        # A previous task may leave suspend_time set. load_save resumes the
        # process directly, so without this guard the watchdog can re-suspend
        # it halfway through loading. Exclude breathing for the entire load.
        with suspend_lock:
            self.suspend_time = 0
            for attempt in range(load_retries + 1):
                result_code, message = restore_game(
                    backup_name, target_slot=target_slot, bridge=self.bridge,
                    launch_timeout=launch_timeout, load_wait=load_wait,
                )
                self.last_restore_attempts.append({"attempt": attempt + 1, "code": result_code, "message": message})
                if result_code == 0:
                    break
                if attempt < load_retries:
                    pid = list_game_processes(CYBERPUNK_PROCESS_NAMES)
                    self.game_pid = pid
                    action = "Restarting game and retrying" if pid is None else "Retrying load in running game"
                    print(f"[restore-recovery] {backup_name!r}: {message}. {action} "
                          f"({attempt + 1}/{load_retries}).", flush=True)
            if len(self.last_restore_attempts) > 1:
                message += f"; recovery_attempts={len(self.last_restore_attempts) - 1}; initial_error={self.last_restore_attempts[0]['message']}"
        if result_code != 0:
            print(f"restore failed with code: {result_code}, message: {message}")
            return result_code, message

        try:
            self.game_pid = list_game_processes(CYBERPUNK_PROCESS_NAMES)
            self.event_offset = self.bridge.event_log.size()
            if self.pause_waiting:
                self.suspend_time = 0
                self._ensure_breathing_thread()
                self.pause_env()
        except Exception as exc:
            raise RuntimeError("pause waiting init failed") from exc

        return result_code, message

    def reset(self, task=None, seed=None, options=None):
        self._check_stop()
        super().reset(seed=seed)
        self.game_pid = list_game_processes(CYBERPUNK_PROCESS_NAMES)
        self._ensure_breathing_thread()
        
        self.resume_env()

        self.task = task
        if task:
            self.max_step = task.max_step * (self.obs_fps // 5)
            self.task.init_task(self.bridge)

        self.cur_step = 0
        obs = self._get_obs()
        self.event_offset = self.bridge.event_log.size()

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
        if self.enable_input:
            with self.input_lock:
                if self.input_error:
                    raise self.input_error
                if self.input_process is None:
                    try:
                        self.input_process = psutil.Process(self.game_pid)
                    except psutil.NoSuchProcess as exc:
                        raise GameProcessExited("Game exited before action execution.") from exc
                    self._refocus_game_window()
                if self.input_thread is None:
                    self.input_thread = threading.Thread(target=self._monitor_input, daemon=True,
                                                         name="cyberpunk-input-safety")
                    self.input_thread.start()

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

        if self.capture == 'obs':
            time.sleep(0.05)

        obs = self._get_obs()
        reward = 0
        state = self.bridge.read_state()
        events, self.event_offset = self.bridge.read_events_since(self.event_offset)

        self.cur_step += executed_step
        truncated = self.cur_step >= self.max_step
        done = False
        info = {}

        if self.task:
            done, info = self.task.auto_finish(
                events,
                state=state,
                thought=kwargs.get("thought", ""),
            )

        if info.get("died", False):
            truncated = True

        if done or truncated:
            self.resume_env()

            self._execute_no_op_action()

        return obs, reward, done, truncated, info

    def _execute(self, actions):
        for action in actions:
            self._execute_one_step(action)

        return len(actions) / (self.action_fps // self.obs_fps)

    def _execute_one_step(self, action, protect_keys=[]):
        self._check_stop()
        if not self.enable_input:
            self._wait_action(self.action_duration)
            return
        self._send_input()
        start_time = time.time()
        cur_mouse, cur_key = action[0], set(action[1])
        if {key.lower() for key in cur_key} & {"ctrl", "ctrlleft", "ctrlright"}:
            cur_key = {key for key in cur_key if key.lower() != "f12"}

        for k in protect_keys:
            if k in self.active_keys:
                cur_key.add(k)

        to_release = {x: 0 for x in self.active_keys - cur_key}
        to_press = {x: 1 for x in cur_key}
        key_change = to_release.copy()
        key_change.update(to_press)
        for k, v in key_change.items():
            if k in MOUSE_BUTTON_MAPPING:
                mouse_button = MOUSE_BUTTON_MAPPING[k]
                if v == 1:
                    self._send_input(pydirectinput.mouseDown, button=mouse_button, held_key=k)
                else:
                    with self.input_lock:
                        pydirectinput.mouseUp(button=mouse_button)
                        self.active_keys.discard(k)
            else:
                if v == 1:
                    self._send_input(pydirectinput.keyDown, k.lower(), held_key=k)
                else:
                    with self.input_lock:
                        pydirectinput.keyUp(k.lower())
                        self.active_keys.discard(k)

        x ,y, w = cur_mouse
        if x!=0 or y!=0:
            self._send_input(pydirectinput.moveRel, x, y, relative=True)
        if w!=0:
            t = abs(w)
            for _ in range(t):
                self._send_input(pydirectinput.scroll, clicks=w//t)

        t = time.time()
        to_sleep = (start_time - t) + self.action_duration
        self._wait_action(max(0, to_sleep))


    def _execute_no_op_action(self):
        if not self.enable_input:
            return
        with self.input_lock:
            for key in list(self.active_keys):
                if key in MOUSE_BUTTON_MAPPING:
                    pydirectinput.mouseUp(button=MOUSE_BUTTON_MAPPING[key])
                else:
                    pydirectinput.keyUp(key.lower())
                self.active_keys.discard(key)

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
        self.input_monitor_stop.set()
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
        cv2.destroyAllWindows()
