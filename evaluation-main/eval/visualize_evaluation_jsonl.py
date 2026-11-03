import platform
import os
import json
import io
import base64
import re
import cv2
import numpy as np
from PIL import Image
import matplotlib.font_manager as fm
from glob import glob
from matplotlib.font_manager import FontProperties
import matplotlib.pyplot as plt
from matplotlib.ft2font import FT2Font
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import ProcessPoolExecutor


def find_chinese_font():
    system = platform.system()
    if system == "Windows":
        font_paths = [
            "C:/Windows/Fonts/simhei.ttf",
            "C:/Windows/Fonts/msyh.ttc",
        ]
    elif system == "Darwin":
        font_paths = [
            "/System/Library/AssetsV2/com_apple_MobileAsset_Font7/aa99d0b2bad7f797f38b49d46cde28fd4b58876e.asset/AssetData/Xingkai.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/System/Library/Fonts/PingFang.ttc",
        ]
    else:
        font_paths = [
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]

    for font_path in font_paths:
        if os.path.exists(font_path):
            return font_path
    return None


font_path = find_chinese_font()
if font_path is None:
    font_path = fm.findfont(fm.FontProperties(family='SimHei'))
font_prop = fm.FontProperties(fname=font_path)
font_charmap = FT2Font(font_path).get_charmap()

def clean_text_for_title(text):
    """
    清理用于matplotlib标题的文本，避免因特殊字符导致绘制失败。
    """
    # 替换容易引发问题的特殊符号
    replace_map = {
        '$': '＄',  # 全角符号
        '#': '＃',
        '\\': '＼',
        '{': '｛',
        '}': '｝',
        '_': '＿',
        '^': '＾',
        '%': '％',
        '&': '＆'
    }
    for k, v in replace_map.items():
        text = text.replace(k, v)
    return text

def remove_unsupported_chars(text, fontname='SimHei'):
    if text is None:
        return ""
    return ''.join(
        c for c in text
        if ord(c) in font_charmap 
    )


# 生成一张带中文标题的图像
def generate_title_image(text, width=512):
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # 防止弹窗

    # 清理文本
    text = clean_text_for_title(text)

    fig, ax = plt.subplots(figsize=(width / 100, 0.4))
    ax.axis('off')
    ax.set_title(text, fontproperties=font_prop, fontsize=14, usetex=False)
    fig.canvas.draw()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    plt.close(fig)
    buf.seek(0)
    title_img = Image.open(buf).convert("RGB")
    return np.array(title_img)

def generate_text_image(text, width=512, max_chars_per_line=30):
    text = clean_text_for_title(text)
    lines = []
    
    while len(text) > max_chars_per_line:
        lines.append(text[:max_chars_per_line])
        text = text[max_chars_per_line:]
    lines.append(text)
    text = '\n'.join(lines)
    fig, ax = plt.subplots(figsize=(width / 100, 0.4))
    ax.axis('off')
    ax.set_title(text, fontproperties=font_prop, fontsize=14, usetex=False)
    fig.canvas.draw()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    plt.close(fig)
    buf.seek(0)
    text_img = Image.open(buf).convert("RGB")
    return np.array(text_img)


# 文本自动换行（保留分隔符）
def wrap_text(text, max_chars_per_line=40):
    parts = re.split(r'(。|<\|mouse_end\|>)', text)
    combined = []
    for i in range(0, len(parts) - 1, 2):
        combined.append(parts[i] + parts[i + 1])
    if len(parts) % 2 == 1:
        combined.append(parts[-1])

    return '\n'.join(combined)

def process_single_frame(data, target_height=1080):
    """将单帧处理逻辑提取出来，方便并行调用"""
    try:
        # 1. 解码与转换
        img_bytes = base64.b64decode(data['processed_frame'])
        img_pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img_np = np.array(img_pil)[..., ::-1]

        # 2. 文本处理 (逻辑保持不变)
        task_name = data.get("task_name", "")
        task_name = task_name + "\n" if task_name else ""
        output_text = wrap_text(task_name + str(data['action_string']))
        thought_text = (remove_unsupported_chars(data.get("instruction", "")) + 
                        "\n\n" + remove_unsupported_chars(data.get("thought", "")))

        # 3. 生成文本图像并对齐
        img_w = img_np.shape[1]
        title_img = generate_title_image(output_text, width=img_w)
        title_img = cv2.resize(title_img, (img_w, title_img.shape[0]))
        
        thought_img = generate_text_image(thought_text, width=img_w)
        thought_img = cv2.resize(thought_img, (img_w, thought_img.shape[0]))

        # 4. 垂直拼接
        combined_img = np.vstack((img_np, title_img, thought_img))

        # 5. 补白边
        current_h = combined_img.shape[0]
        if current_h < target_height:
            padding_h = target_height - current_h
            white_padding = np.full((padding_h, img_w, 3), 255, dtype=np.uint8)
            combined_img = np.vstack((combined_img, white_padding))
        elif current_h > target_height:
            combined_img = cv2.resize(combined_img, (img_w, target_height))

        return combined_img
    except Exception as e:
        print(f"Error processing frame: {e}")
        return None

# 读取并处理一个jsonl文件，生成视频
def process_jsonl_to_video(jsonl_path, output_dir, fps=5):
    basename = os.path.splitext(os.path.basename(jsonl_path))[0]
    video_filename = os.path.join(output_dir, f"{basename}.mp4")
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = None
    step = 0

    # --- 主循环部分 ---
    # Keep peak memory bounded: each rendered frame is several MB.
    batch_size = 64
    current_batch = []
    executor =  ProcessPoolExecutor(max_workers=8)
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            current_batch.append(json.loads(line))
            
            # 当达到批次大小时进行处理
            if len(current_batch) >= batch_size:
                frames = [f for f in executor.map(process_single_frame, current_batch) if f is not None]
                
                for frame in frames:
                    if video_writer is None:
                        # 动态初始化 video_writer
                        h, w = frame.shape[:2]
                        video_writer = cv2.VideoWriter(video_filename, fourcc, fps, (w, h))
                    video_writer.write(frame)
                
                current_batch = [] # 清空批次

        # 处理最后一批不足 batch_size 的数据
        if current_batch:
            frames = [f for f in executor.map(process_single_frame, current_batch) if f is not None]
            for frame in frames:
                if video_writer is None:
                    h, w = frame.shape[:2]
                    video_writer = cv2.VideoWriter(video_filename, fourcc, fps, (w, h))
                video_writer.write(frame)

    if video_writer:
        video_writer.release()
    print(f"已保存视频: {video_filename}")

# 主程序
def main():
    jsonl_file = os.path.join("execution_data", "reasoning_test0901.jsonl")
    output_dir = os.getcwd()

    process_jsonl_to_video(jsonl_file, output_dir)

if __name__ == "__main__":
    main()
