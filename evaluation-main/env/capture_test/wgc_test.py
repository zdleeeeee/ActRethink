import cv2
import time
from windows_capture import WindowsCapture, Frame, InternalCaptureControl

# --- 初始化配置 ---
title = "[WindowsCapture] Preview"
# 创建捕获对象（模仿 dxcam.create）
capture = WindowsCapture(
    cursor_capture=True,
    draw_border=False,
    monitor_index=2
)

# 用于存储最新一帧的容器
state = {"frame": None, "active": True}

# 注册事件：仅用于把帧数据存入 state 变量
@capture.event
def on_frame_arrived(frame: Frame, capture_control: InternalCaptureControl):
    # 直接转换为 OpenCV 格式并存入 state
    state["frame"] = frame.convert_to_bgr().frame_buffer

@capture.event
def on_closed():
    state["active"] = False

# --- 开始抓帧 ---
# start_free_threaded 类似于 dxcam 的 start，在后台线程运行
control = capture.start_free_threaded()

try:
    while state["active"]:
        frame = state["frame"]
        
        if frame is None:
            time.sleep(0.001)
            continue

        # 显示
        cv2.imshow(title, frame)
        
        # 退出逻辑
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    # --- 停止并清理 ---
    control.stop()
    cv2.destroyAllWindows()