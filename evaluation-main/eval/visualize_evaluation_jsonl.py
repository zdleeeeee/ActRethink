"""Export legacy/base64 or Minecraft/path JSONL as an annotated review video.

Each source screenshot is paired with the decision made from it. This is a
step-by-step diagnostic video, not a rendering of real inference waiting time.
"""
import argparse
import base64
import io
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def ffmpeg_binary():
    binary = shutil.which('ffmpeg')
    if not binary:
        raise RuntimeError('ffmpeg with libx264 is required for browser-compatible H.264 annotation video')
    return binary


class BrowserVideoWriter:
    """Stream frames to H.264 and publish only after successful finalization."""
    def __init__(self, video, fps, shape):
        self.video = Path(video)
        self.directory = tempfile.TemporaryDirectory(prefix='.video-', dir=self.video.parent)
        self.temporary = Path(self.directory.name) / 'encoded.mp4'
        self.errors = tempfile.TemporaryFile()
        self.process = None
        try:
            self.process = subprocess.Popen([ffmpeg_binary(), '-nostdin', '-v', 'error', '-y',
                '-f', 'rawvideo', '-pixel_format', 'bgr24', '-video_size', f'{shape[1]}x{shape[0]}',
                '-framerate', str(fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
                '-preset', 'veryfast', '-crf', '20', '-threads', '2', '-pix_fmt', 'yuv420p',
                '-movflags', '+faststart', str(self.temporary)], stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL, stderr=self.errors)
        except BaseException:
            self.abort()
            raise

    def write(self, frame):
        try:
            self.process.stdin.write(frame.tobytes())
        except BrokenPipeError as error:
            self.errors.seek(0)
            raise RuntimeError('annotation encoder failed: ' + self.errors.read().decode(errors='replace')) from error

    def finish(self):
        self.process.stdin.close()
        code = self.process.wait(timeout=120)
        if code:
            self.errors.seek(0)
            raise RuntimeError('annotation encoder failed: ' + self.errors.read().decode(errors='replace'))
        self.temporary.replace(self.video)

    def abort(self):
        if self.process is not None and self.process.poll() is None:
            self.process.kill()
            self.process.wait()
        if self.process is not None and self.process.stdin and not self.process.stdin.closed:
            try: self.process.stdin.close()
            except BrokenPipeError: pass
        self.errors.close()
        self.directory.cleanup()


def repair_video_for_browser(video):
    """Re-encode an existing review video, preserving the original alongside it."""
    video = Path(video).resolve()
    backup = video.with_name(video.stem + '.mpeg4-original.mp4')
    if backup.exists():
        raise FileExistsError(f'original backup already exists; inspect before repeating repair: {backup}')
    with tempfile.TemporaryDirectory(prefix='.repair-', dir=video.parent) as tmp:
        encoded = Path(tmp) / 'encoded.mp4'
        subprocess.run([ffmpeg_binary(), '-nostdin', '-v', 'error', '-xerror', '-i', str(video),
            '-map', '0:v:0', '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18',
            '-threads', '2', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(encoded)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        # Preserve the original path if encoding failed; only then create backup.
        shutil.copy2(video, backup)
        encoded.replace(video)
    return video


def find_chinese_font():
    candidates = [os.environ.get('ACTRETHINK_VIDEO_FONT'),
                  str(Path.home()/'.local/share/fonts/NotoSansCJKsc-Regular.otf'),
                  '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
                  '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc',
                  '/mnt/c/Windows/Fonts/msyh.ttc',
                  'C:/Windows/Fonts/msyh.ttc', '/System/Library/Fonts/PingFang.ttc']
    return next((p for p in candidates if p and Path(p).is_file()), None)


def load_frame(data, base_dir):
    if data.get('processed_frame'):
        return Image.open(io.BytesIO(base64.b64decode(data['processed_frame']))).convert('RGB')
    if data.get('frame'):
        path = Path(data['frame'])
        if not path.is_absolute(): path = Path(base_dir)/path
        with Image.open(path) as image: return image.convert('RGB')
    raise ValueError('record has no processed_frame or frame')


def build_text_lines(data):
    step = data.get('step', '?')
    timing = data.get('inference_seconds')
    timing = f'{timing:.3f}s' if isinstance(timing,(float,int)) else '?'
    lines = [f'Step {step} | inference {timing} | decision from this screenshot',
             f"Instruction: {data.get('instruction','')}",
             f"Thought: {data.get('thought') or '(no thought emitted)'}"]
    if data.get('time_mode') == 'realtime':
        lines.append(f"Decision diagnostic (not real-time playback) | observation tick {data.get('observation_tick')} | "
                     f"execution ticks {data.get('execution_start_tick')}..{data.get('execution_end_tick')}")
    if 'parsed_action' in data:
        lines.append(f"Parsed: {data['parsed_action']}")
    if 'executed_action' in data:
        lines.append(f"Executed: {data['executed_action']}")
    else:
        lines.append(f"Model action (legacy): {data.get('action_string','unknown')}")
    if data.get('raw_output') is not None:
        lines.append(f"Raw output: {data['raw_output']}")
    if data.get('error'):
        lines.append(f"ERROR: {data['error']} | fallback: {data.get('fallback','none')}")
    return lines


def wrap_pixels(lines,font,width):
    """Wrap by measured width; keep Chinese and all raw protocol text."""
    result=[]
    for paragraph in lines:
        for source in str(paragraph).splitlines() or ['']:
            line=''
            for char in source:
                if line and font.getlength(line+char)>width:
                    result.append(line);line=''
                line+=char
            result.append(line)
    return result


def render_pages(data,base_dir,*,font_path=None,width=1280,height=1080):
    text=build_text_lines(data)
    selected=font_path or find_chinese_font()
    if selected is None:
        if any('\u3400'<=c<='\u9fff' for c in '\n'.join(text)):
            raise RuntimeError('Chinese text needs a CJK font: pass --font or set ACTRETHINK_VIDEO_FONT')
        selected='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    font=ImageFont.truetype(str(selected),20)
    small=ImageFont.truetype(str(selected),17)
    image=load_frame(data,base_dir)
    image.thumbnail((width,720),Image.Resampling.LANCZOS)
    # Fixed image area; all text is paginated rather than clipped or discarded.
    lines=wrap_pixels(text,font,width-32)
    line_height=28
    per_page=max(1,(height-720-40)//line_height)
    page_count=max(1,math.ceil(len(lines)/per_page))
    for page in range(page_count):
        canvas=Image.new('RGB',(width,height),'#f7f7f7')
        canvas.paste(image,((width-image.width)//2,(720-image.height)//2))
        draw=ImageDraw.Draw(canvas)
        draw.text((16,724),f'Review video | page {page+1}/{page_count} | not wall-clock playback',font=small,fill='#666666')
        y=754
        for line in lines[page*per_page:(page+1)*per_page]:
            draw.text((16,y),line,font=font,fill='#161616');y+=line_height
        yield cv2.cvtColor(np.array(canvas),cv2.COLOR_RGB2BGR)


def process_single_frame(data,target_height=1080,base_dir='.',font_path=None):
    """Compatibility helper returning the first page of a record."""
    return next(render_pages(data,base_dir,font_path=font_path,height=target_height))


def process_jsonl_to_video(jsonl_path,output_dir,fps=5,*,hold_seconds=None,font_path=None):
    if not math.isfinite(fps) or fps<=0: raise ValueError('fps must be finite and positive')
    if hold_seconds is not None and (not math.isfinite(hold_seconds) or hold_seconds<=0):
        raise ValueError('hold_seconds must be finite and positive')
    source=Path(jsonl_path).resolve();dest=Path(output_dir).resolve();dest.mkdir(parents=True,exist_ok=True)
    video=dest/f'{source.stem}.mp4'
    if video==source: raise ValueError('output cannot overwrite source')
    repeat=max(1,round(fps*hold_seconds)) if hold_seconds is not None else 1
    writer=None
    report={'source':str(source),'rendered_records':0,'thought_records':0,'skipped_events':0,
            'pages':0,'video_frames':0,'fps':fps,'repeat_per_page':repeat,
            'time_mode':'diagnostic decision pages; not wall-clock or raw simulator recording',
            'font':str(font_path or find_chinese_font())}
    try:
        with source.open(encoding='utf-8') as log:
            for line in log:
                if not line.strip(): continue
                data=json.loads(line)
                if not data.get('frame') and not data.get('processed_frame'):
                    report['skipped_events']+=1;continue
                for frame in render_pages(data,source.parent,font_path=font_path):
                    if writer is None:
                        writer=BrowserVideoWriter(video,fps,frame.shape)
                    for _ in range(repeat): writer.write(frame)
                    report['pages']+=1;report['video_frames']+=repeat
                report['rendered_records']+=1
                report['thought_records']+=bool(data.get('thought'))
        if writer is None: raise ValueError('no image records to export')
        writer.finish()
    finally:
        if writer is not None: writer.abort()
    report.update(codec='h264', pixel_format='yuv420p', faststart=True)
    report['video']=str(video)
    video.with_suffix('.export.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Saved {video}: {report["rendered_records"]} decisions, {report["thought_records"]} thoughts',flush=True)
    return video


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--jsonl',type=Path)
    source.add_argument('--repair-video',type=Path,help='Re-encode an existing annotation with an original backup')
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--fps',type=float,default=5)
    parser.add_argument('--hold-seconds',type=float,help='Display time per page; omit for one frame per page')
    parser.add_argument('--font',type=Path)
    args=parser.parse_args()
    if args.repair_video:
        print(repair_video_for_browser(args.repair_video),flush=True)
        return
    process_jsonl_to_video(args.jsonl,args.output_dir or args.jsonl.parent/'annotated',args.fps,
                           hold_seconds=args.hold_seconds,font_path=args.font)

if __name__=='__main__': main()
