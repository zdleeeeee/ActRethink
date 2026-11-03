import argparse
import ctypes
import time
from ctypes import wintypes

import psutil
import requests


ntdll = ctypes.WinDLL("ntdll.dll")
NtSuspendProcess = ntdll.NtSuspendProcess
NtResumeProcess = ntdll.NtResumeProcess

_suspend_start_time = None

GENSHIN_PROCESS_NAMES = ["YuanShen.exe", "GenshinImpact.exe"]
CYBERPUNK_PROCESS_NAMES = [
    "Cyberpunk2077.exe",
    "Cyberpunk 2077.exe",
    "Cyberpunk2077",
    "Cyberpunk 2077",
]


def send_request(action="", server="", data=None):
    json_request = {
        "token": "wPtlVMYedZDAvUKKAOYj5m3mlGZOVqrK",
        "action": action,
        "server": server,
        "data": data,
    }

    try:
        response = requests.post(
            "http://127.0.0.1:443/opencommand/api",
            json=json_request,
            verify=False,
        )
        return response.json()
    except Exception as exc:
        print(f"请求发生错误: {exc}")
        return None


def suspend_process(pid):
    global _suspend_start_time
    _suspend_start_time = time.time()
    try:
        process_handle = ctypes.windll.kernel32.OpenProcess(
            wintypes.DWORD(0x1F0FFF),
            wintypes.BOOL(False),
            wintypes.DWORD(pid),
        )

        if process_handle:
            NtSuspendProcess(process_handle)
        else:
            print(f"无法获取进程 {pid} 的句柄")

        ctypes.windll.kernel32.CloseHandle(process_handle)
    except Exception as exc:
        print(f"挂起进程时出错: {exc}")


def resume_process(pid, challenge_task=False):
    global _suspend_start_time
    if challenge_task and _suspend_start_time is not None:
        suspend_duration = time.time() - _suspend_start_time
        duration_milliseconds = int(suspend_duration * 1000)

        response = send_request(
            action="command",
            server="",
            data=f"/addvalue pauseTimeMs {duration_milliseconds} @10006",
        )

        if response:
            print(f"已发送暂停时长数据: {duration_milliseconds}ms")
        else:
            print("发送暂停时长数据失败")

        _suspend_start_time = None

    try:
        process_handle = ctypes.windll.kernel32.OpenProcess(
            wintypes.DWORD(0x1F0FFF),
            wintypes.BOOL(False),
            wintypes.DWORD(pid),
        )

        if process_handle:
            NtResumeProcess(process_handle)
        else:
            print(f"无法获取进程 {pid} 的句柄")

        ctypes.windll.kernel32.CloseHandle(process_handle)
    except Exception as exc:
        print(f"恢复进程时出错: {exc}")


def resume_game(bridge):
    return bridge.resume()


def list_game_processes(process_names):
    process_names = set(process_names)
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            if proc.info["name"] in process_names:
                return proc.info["pid"]
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return None


def _process_names_for_game(game):
    if game == "cyberpunk":
        return CYBERPUNK_PROCESS_NAMES, "赛博朋克2077"
    return GENSHIN_PROCESS_NAMES, "原神"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Suspend or resume a game process")
    parser.add_argument("--game", choices=["genshin", "cyberpunk"], default="genshin")
    args = parser.parse_args()

    process_names, game_label = _process_names_for_game(args.game)
    target_pid = None

    while True:
        print("\n1. 挂起进程")
        print("2. 恢复进程")

        if target_pid is None:
            target_pid = list_game_processes(process_names)
            if target_pid is None:
                print(f"未检测到{game_label}进程，程序退出")
                exit(1)
            print(f"\n已自动选择{game_label}进程 PID: {target_pid}")

        choice = input("\n请选择操作 (1-2): ")

        if choice == "1":
            suspend_process(target_pid)
        elif choice == "2":
            resume_process(target_pid)
        else:
            print("无效的选择，请重试")
