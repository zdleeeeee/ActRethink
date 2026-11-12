"""Real CPU video encoding: only complete, verified videos become visible."""
from pathlib import Path
from unittest.mock import patch
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'evaluation-main'))


class RecordingTests(unittest.TestCase):
    def recorder(self, root):
        from eval.minecraft.recording import VerifiedRecordCallback
        recorder=VerifiedRecordCallback(str(root/'video'),fps=20,frame_type='pov')
        recorder.episode_id=1
        recorder.frames=[np.full((32,32,3),i*5,dtype=np.uint8) for i in range(24)]
        return recorder

    def test_real_video_is_complete_and_published_once(self):
        import av
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);recorder=self.recorder(root)
            result=recorder.save()
            path=root/'video/episode_1.mp4'
            with av.open(str(path)) as video:
                self.assertEqual(sum(1 for _ in video.decode(video=0)),24)
                self.assertEqual(video.streams.video[0].average_rate,20)
            self.assertEqual(result['recorded_frames'],24)
            self.assertEqual(result['decoded_frames'],24)
            self.assertEqual(recorder.frames,[])
            original=path.read_bytes()
            self.assertEqual(recorder.save(),result)
            recorder.before_close(None)
            self.assertEqual(path.read_bytes(),original)
            self.assertFalse((root/'video/episode_1.mp4.partial').exists())

    def test_interrupted_encoding_never_publishes_partial_movie(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);recorder=self.recorder(root)
            def interrupted(frames,path):
                path.write_bytes(b'partial encoder output')
                raise KeyboardInterrupt
            with patch.object(recorder,'_encode_frames',side_effect=interrupted):
                with self.assertRaises(KeyboardInterrupt):recorder.save()
                recorder.before_close(None)  # Cleanup must not retry an interrupted save.
            self.assertEqual(list((root/'video').glob('*.mp4')),[])
            self.assertTrue((root/'video/episode_1.mp4.partial').exists())

    def test_short_encoding_is_rejected_before_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);recorder=self.recorder(root)
            encode=recorder._encode_frames
            with patch.object(recorder,'_encode_frames',side_effect=lambda frames,path:encode(frames[:-1],path)):
                with self.assertRaisesRegex(ValueError,'frame count'):recorder.save()
            self.assertFalse((root/'video/episode_1.mp4').exists())


if __name__=='__main__':unittest.main()
