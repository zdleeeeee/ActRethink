import cv2
import time

# 打开 OBS 虚拟摄像头
cap = cv2.VideoCapture(0)  # 如果设备 ID 0 不行，尝试 1、2 等

# 设置期望的分辨率
desired_width = 1920  # 替换为你的 OBS 设置
desired_height = 1080  # 替换为你的 OBS 设置

# 设置摄像头属性
cap.set(cv2.CAP_PROP_FRAME_WIDTH, desired_width)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, desired_height)

# 检查实际设置的分辨率
actual_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
actual_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
print(f"实际分辨率: {actual_width}x{actual_height}")

# 检查摄像头是否打开成功
if not cap.isOpened():
    print("无法打开虚拟摄像头")
    exit()

step = 0
start_time = time.time()
# 读取虚拟摄像头的画面
while True:
    ret, frame = cap.read()
    if not ret:
        print("无法读取摄像头画面")
        break
    step += 1
    if step % 60 == 0:
        print(step, time.time() - start_time)

    # 显示帧
    cv2.imshow('OBS Virtual Camera Frame', frame)

    # 按 'q' 键退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
