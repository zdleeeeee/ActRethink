import cv2
import dxcam
import time

# 创建屏幕捕获对象
camera = dxcam.create(output_idx=0)  # 0 表示主显示器
# 开始异步抓帧
camera.start(target_fps=60, video_mode=True)

try:
    while True:
        # 只取最新一帧（不会积压）
        frame = camera.get_latest_frame()
        # if frame is None:
        #     time.sleep(0.001)
        #     continue

        # BGRA → BGR (OpenCV)
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        # 显示
        cv2.imshow("dxcam preview", frame_bgr)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    camera.stop()
    cv2.destroyAllWindows()