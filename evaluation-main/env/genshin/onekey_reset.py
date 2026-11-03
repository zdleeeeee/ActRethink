import os
import sys
import psutil
import time
import subprocess
from threading import Thread
from http.server import HTTPServer, BaseHTTPRequestHandler
import json
from queue import Queue
from threading import Event
from concurrent.futures import ThreadPoolExecutor
from env.genshin.proxy_settings import connect_to_proxy

# 设置根目录
ROOT_PATH = None
if ROOT_PATH is None:
    current_path = os.path.dirname(os.path.abspath(__file__))
    ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(current_path)))
    ROOT_PATH = os.path.join(ROOT_DIR, "GC-Hui")
print(f"ROOT_PATH: {ROOT_PATH}")

# 设置工具和脚本的路径
MONGORESTORE_PATH = f"{ROOT_PATH}\\Environment\\mongodb\\mongorestore.exe"
MONGOD_PATH = f"{ROOT_PATH}\\Environment\\mongodb\\mongod.exe"
DB_PATH = f"{ROOT_PATH}\\Environment\\db"
CULTIVATION_PATH = f"{ROOT_PATH}\\Cultivation\\Cultivation.exe"
CULTIVATION_ARGS = "-G -A -p -P -a \" -debug -popupwindow -screen-width 1920 -screen-height 1080\""
GRASSCUTTER_BAT_PATH = f"{ROOT_PATH}\\2.grasscutter.bat"
BAKUP_DIR = f"{ROOT_PATH}\\Environment\\bakup"
GC_PATH = f"{ROOT_PATH}\\grasscutter"
JAVA_PATH = f"{ROOT_PATH}\\Environment\\jdk-17.0.12\\bin\\java.exe"

# 查找游戏窗口的最大重试次数
MAX_RETRY_COUNT = 30
RETRY_INTERVAL = 1  # 重试间隔（秒）

def reset_grasscutter_config(quest):
    grasscutter_config = None
    with open(os.path.join(GC_PATH, "config.json"), "r") as f:
        grasscutter_config = json.load(f)

    grasscutter_config["server"]["game"]["gameOptions"]["questing"]["enabled"] = quest

    with open(os.path.join(GC_PATH, "config.json"), "w") as f:
        json.dump(grasscutter_config, f, indent=4)


def find_game_window(max_retries=MAX_RETRY_COUNT):
    """
    查找游戏窗口，如果没找到会重试多次
    Args:
        max_retries: 最大重试次数，默认15次
    Returns:
        找到的窗口句柄，如果未找到则返回None
    """
    import win32gui
    def callback(hwnd, windows):
        if win32gui.IsWindowVisible(hwnd):
            title = win32gui.GetWindowText(hwnd)
            if title in ['原神', 'Genshin Impact']:
                windows.append(hwnd)
        return True
    
    retry_count = 0
    while retry_count < max_retries:
        windows = []
        win32gui.EnumWindows(callback, windows)
        
        if windows:
            print(f"找到游戏窗口，重试次数: {retry_count}")
            return windows[0]
        
        print(f"未找到游戏窗口，正在重试... ({retry_count + 1}/{max_retries})")
        time.sleep(RETRY_INTERVAL)
        retry_count += 1
    
    print(f"在{max_retries}次尝试后仍未找到游戏窗口")
    return None

def kill_genshin_process():
    """查找并终止原神进程"""
    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            if proc.info['name'] in ['YuanShen.exe', "GenshinImpact.exe"]:
                print(f"找到原神进程 (PID: {proc.info['pid']})，正在终止...")
                proc.terminate()
                proc.wait(timeout=5)  # 等待进程终止
                print("原神进程已终止")
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.TimeoutExpired):
            continue
    print("未找到运行中的原神进程")
    return False

def kill_grasscutter_process():
    """查找并终止 Grasscutter 服务器进程"""
    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            if proc.info['name'] == 'java.exe' and any('grasscutter.jar' in cmd.lower() for cmd in proc.info['cmdline']):
                print(f"找到 Grasscutter 进程 (PID: {proc.info['pid']})，正在终止...")
                proc.terminate()
                proc.wait(timeout=5)  # 等待进程终止
                print("Grasscutter 进程已终止")
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.TimeoutExpired):
            continue
    print("未找到运行中的 Grasscutter 进程")
    return False

def kill_cultivation_process():
    """查找并终止 Cultivation.exe 进程"""
    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            if proc.info['name'] == 'Cultivation.exe':
                print(f"找到 Cultivation 进程 (PID: {proc.info['pid']})，正在终止...")
                proc.terminate()
                proc.wait(timeout=5)  # 等待进程终止
                print("Cultivation 进程已终止")
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.TimeoutExpired):
            continue
    print("未找到运行中的 Cultivation 进程")
    return False

def set_display_resolution(width, height):
    import win32api, win32con
    dm = win32api.EnumDisplaySettings(None, win32con.ENUM_CURRENT_SETTINGS)
    dm.PelsWidth  = width
    dm.PelsHeight = height
    win32api.ChangeDisplaySettings(dm, win32con.CDS_UPDATEREGISTRY)
    print(f"Display resolution set to {width}x{height}")


def launch_genshin():
    """启动原神游戏"""
    try:
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        subprocess.Popen(
            f'\"{CULTIVATION_PATH}\" {CULTIVATION_ARGS}',
            shell=True,
            startupinfo=startupinfo
        )
        print("已启动原神")
        return True
    except Exception as e:
        print(f"启动原神失败: {e}")
        return False

def click_window(hwnd, stop_event, special_case1=False, account="test0423", password="test0423"):
    """在指定位置使用PostMessage模拟点击"""
    from env import input_wrapper as pydirectinput
    waited_times = 0
    screen_width, screen_height = pydirectinput.size()
    # 计算屏幕中心的坐标
    center_x = screen_width // 2
    center_y = screen_height // 2
    while not stop_event.is_set():
        try:
            if waited_times != 0 and waited_times % 10 == 0:
                # 切换账号
                if special_case1:
                    pydirectinput.moveTo(screen_width // 2, screen_height // 28 * 21)
                    pydirectinput.click()
                    time.sleep(1)

                # 输入账号
                account_x = screen_width // 2
                account_y = screen_height // 20 * 7
                pydirectinput.moveTo(account_x, account_y)
                pydirectinput.click()
                time.sleep(1)
                pydirectinput.typewrite(account)
                time.sleep(1)

                # 输入密码
                password_x = screen_width // 2
                password_y = screen_height // 20 * 9
                pydirectinput.moveTo(password_x, password_y)
                pydirectinput.click()
                time.sleep(1)
                pydirectinput.typewrite(password)
                time.sleep(1)


                # 用户协议
                user_agreement_x = screen_width // 20 * 7
                if special_case1:
                    user_agreement_y = int(screen_height / 7 * 4)
                else:
                    user_agreement_y = screen_height // 12 * 7
                pydirectinput.moveTo(user_agreement_x, user_agreement_y)
                pydirectinput.click()
                time.sleep(1)

                # 登录
                login_x = screen_width // 2
                login_y = screen_height // 20 * 13
                pydirectinput.moveTo(login_x, login_y)
                pydirectinput.click()
                time.sleep(1)

            else:
                # 移动鼠标到屏幕中心
                pydirectinput.moveTo(center_x, center_y)
                # 模拟鼠标左键点击
                pydirectinput.click()
                
                time.sleep(3)
            waited_times += 1
            
        except Exception as e:
            print(f"点击操作出错: {e}")
            return -1
    return 0

def monitor_network(stop_event, message_monitor=None):
    """通过message_monitor监听PlayerUseSkillEvent事件"""
    # 清空队列中的历史消息，确保只响应本轮游戏产生的事件
    if message_monitor:
        message_monitor.clear_messages()
    print("开始监听网络流量...")
    current_time = time.time()
    WAIT_TIME = 240
    result = -1
    while not stop_event.is_set() and time.time() - current_time < WAIT_TIME:
        try:
            if message_monitor:
                messages = message_monitor.get_all_messages()
                if any(msg['eventName'] == 'PlayerUseSkillEvent' for msg in messages):
                    print("检测到PlayerUseSkillEvent事件，玩家已成功进入游戏！")
                    stop_event.set()
                    result = 0
                    break
            time.sleep(0.5)
        except Exception as e:
            print(f"监听出错: {e}")
            break
    
    if time.time() - current_time >= WAIT_TIME:
        print(f"已超过{WAIT_TIME}秒，停止监听网络流量")

    if not stop_event.is_set():
        print("未检测到PlayerUseSkillEvent事件，玩家可能未成功进入游戏")
        stop_event.set()
    return result

def run_grasscutter():
    # 定义路径（方便后续维护）
    jar_path = "grasscutter.jar"
    
    # 构建命令
    commands = [
        f'cd /d "{GC_PATH}"',  # 使用常量 GC_PATH
        f'"{JAVA_PATH}" -jar --add-opens java.base/java.lang=ALL-UNNAMED {jar_path}' # 使用常量 JAVA_PATH
    ]
    
    # 使用 && 连接命令
    final_command = ' && '.join(commands)
    
    # 在新窗口中执行
    subprocess.Popen(f'start cmd /K "{final_command}"', shell=True)

def import_registry_from_backup(backup_dir):
    """
    检查 backup_dir 下是否存在 genshin_cn.reg 或 genshin_oversea.reg，
    如果存在则静默导入注册表。
    """
    reg_files = ["genshin_cn.reg", "genshin_oversea.reg"]
    for reg_file in reg_files:
        reg_path = os.path.join(BAKUP_DIR, backup_dir, reg_file)
        if os.path.exists(reg_path):
            print(f"检测到 {reg_file}，正在导入到注册表...")
            try:
                # /s 参数表示静默
                result = subprocess.run(
                    ["reg", "import", reg_path], 
                    stdout=subprocess.PIPE, 
                    stderr=subprocess.PIPE,
                    shell=True,
                    check=True
                )
                print(f"{reg_file} 成功导入注册表。")
            except subprocess.CalledProcessError as e:
                print(f"导入 {reg_file} 到注册表失败: {e.stderr.decode('gbk')}")
            except Exception as e:
                print("出现其他错误：", e)

def launch_mongodb():
    """检查 mongod.exe 进程是否存在，不存在则启动数据库服务"""
    # 检查 mongod.exe 进程是否存在
    mongodb_running = False
    for proc in psutil.process_iter(['pid', 'name']):
        try:
            if proc.info['name'] == 'mongod.exe':
                mongodb_running = True
                print("MongoDB 服务已在运行")
                break
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    
    # 如果进程不存在，启动 MongoDB
    if not mongodb_running:
        print("MongoDB 服务未运行，正在启动...")
        try:
            # 构建命令
            mongodb_command = f'"{MONGOD_PATH}" --dbpath "{DB_PATH}"'
            # 在新窗口中执行
            subprocess.Popen(f'start cmd /K "{mongodb_command}"', shell=True)
            # 等待服务启动
            time.sleep(5)
            print("MongoDB 服务启动成功")
        except Exception as e:
            print(f"启动 MongoDB 服务失败: {e}")


def save_registry(backup_name):
    # Export Genshin Impact Chinese version registry
    subprocess.run([
        "reg", "export",
        "HKEY_CURRENT_USER\\Software\\miHoYo\\原神",
        f"{backup_name}\\genshin_cn.reg",
        "/y"
    ])
    
    # Export Genshin Impact International version registry
    subprocess.run([
        "reg", "export",
        "HKEY_CURRENT_USER\\Software\\miHoYo\\Genshin Impact",
        f"{backup_name}\\genshin_oversea.reg",
        "/y"
    ])

def restore(backup_dir, special_case1=False, account="test0423", password="test0423", message_monitor=None):
    """执行MongoDB还原并重启服务器"""
    set_display_resolution(1920, 1080)

    if account == "test0423":
        reset_grasscutter_config(False)
    else:
        reset_grasscutter_config(True)

    # 检查并关闭 Cultivation 进程
    kill_cultivation_process()
    print("等待2秒...")
    time.sleep(2)

    # 检查并关闭原神进程
    kill_genshin_process()
    print("等待2秒...")
    time.sleep(2)
    
    # 先终止 Grasscutter 进程
    kill_grasscutter_process()
    time.sleep(5)

    # 还原数据库前导入注册表
    import_registry_from_backup(backup_dir)

    # 启动 MongoDB 如果未运行
    launch_mongodb()
    time.sleep(5)
    
    # 构建还原命令
    cmd = f'{MONGORESTORE_PATH} -h localhost:27017 -d grasscutter --drop \"{BAKUP_DIR}\\{backup_dir}\\grasscutter\"'
    print("执行还原命令:", cmd)
    result = os.system(cmd)
    
    if result == 0:
        print("数据库还原成功，正在启动 Grasscutter 服务器...")
        run_grasscutter()
        
        # 等待一段时间让服务器启动
        print("等待服务器启动...")
        time.sleep(10)

        connect_to_proxy()
        
        # 启动原神
        launch_genshin()
        
        print("等待游戏窗口启动...")
        time.sleep(5)

        # 查找游戏窗口
        hwnd = find_game_window()
        if hwnd:
            print("找到游戏窗口，开始自动点击和监听网络...")
            # 创建停止事件
            stop_event = Event()

            with ThreadPoolExecutor(max_workers=2) as executor:
                click_future = executor.submit(click_window, hwnd, stop_event, special_case1, account, password)
                monitor_future = executor.submit(monitor_network, stop_event, message_monitor)
                
                monitor_result = monitor_future.result()
                if monitor_result != 0:
                    print("monitor_network 执行失败，点击操作也会被终止")
                    click_future.cancel()
                    return -1, "进入原神游戏失败"

            # save_registry(backup_dir)

        else:
            return -1, "未找到游戏窗口"
    else:
        return -1, "数据库还原失败"
    
    return result, "启动原神成功"

def print_usage():
    """打印使用说明"""
    print("用法:")
    print("还原: python onekey_reset.py <backup_dir>")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        restore("test0423_lv20")
    else:
        restore(sys.argv[1])

    
