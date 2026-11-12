"""Buffered simulator recording with verified, atomic MP4 publication."""
from pathlib import Path

from minestudio.simulator.callbacks import RecordCallback


class VerifiedRecordCallback(RecordCallback):
    """Keep upstream frame capture; replace only its final video writer."""
    def __init__(self, record_path, fps=20, frame_type='pov'):
        super().__init__(record_path, fps=fps, frame_type=frame_type)
        self.last_result = None
        self.save_failed = False

    def _encode_frames(self, frames, path):
        import av
        with av.open(str(path), mode='w', format='mp4') as container:
            stream = container.add_stream('h264', rate=self.fps)
            stream.width = frames[0].shape[1]
            stream.height = frames[0].shape[0]
            stream.pix_fmt = 'yuv420p'
            stream.codec_context.thread_count = 2
            stream.options = {'preset': 'veryfast', 'crf': '23'}
            for frame in frames:
                for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format='rgb24')):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)

    def save(self):
        import av
        if not self.frames:
            return self.last_result
        if self.save_failed:
            raise RuntimeError('previous video save failed; partial file retained')
        target = Path(self.record_path) / f'episode_{self.episode_id}.mp4'
        partial = target.with_suffix('.mp4.partial')
        try:
            if target.exists() or partial.exists():
                raise FileExistsError(f'refusing to overwrite video evidence: {target}')
            expected = len(self.frames)
            self._encode_frames(self.frames, partial)
            with av.open(str(partial)) as video:
                decoded = sum(1 for _ in video.decode(video=0))
            if decoded != expected:
                raise ValueError(f'video frame count mismatch: expected {expected}, decoded {decoded}')
            partial.replace(target)
            self.last_result = dict(status='complete', path=str(target),
                                    recorded_frames=expected, decoded_frames=decoded,
                                    fps=self.fps, duration_seconds=decoded/self.fps,
                                    codec='h264', pixel_format='yuv420p',
                                    preset='veryfast', crf=23, encoding_threads=2)
            self.frames = []
            print(f'Saved verified video {target}: {decoded} frames', flush=True)
            return self.last_result
        except BaseException:
            self.save_failed = True
            raise

    def _save_episode(self):
        # Upstream calls this before reset. The first reset has no frames.
        return self.save()

    def before_close(self, sim):
        # run_episode saves explicitly before environment teardown; never retry
        # an interrupted writer during that teardown.
        if not self.save_failed:
            self.save()
