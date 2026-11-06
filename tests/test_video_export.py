import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'evaluation-main'))
from eval.visualize_evaluation_jsonl import load_frame, build_text_lines, process_jsonl_to_video, render_pages, wrap_pixels
class VideoTests(unittest.TestCase):
    def test_new_and_legacy_images_and_actions(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); im=np.full((12,16,3),[0,0,255],np.uint8); cv2.imwrite(str(p/'frame.jpg'),im)
            legacy={'processed_frame':base64.b64encode((p/'frame.jpg').read_bytes()).decode(),'action_string':['w']}
            modern={'frame':'frame.jpg','executed_action':['s'],'parsed_action':['w'],'thought':'real reflection'}
            np.testing.assert_array_equal(np.array(load_frame(legacy,p)),np.array(load_frame(modern,p)))
            text='\n'.join(build_text_lines(modern))
            self.assertIn('real reflection',text); self.assertIn('Executed',text); self.assertIn("s",text)
    def test_export_count_and_readability(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); cv2.imwrite(str(p/'frame.jpg'),np.full((12,16,3),120,np.uint8))
            rows=[{'frame':'frame.jpg','step':i+1,'instruction':'combat','thought':'reflect' if i==1 else '',
                   'executed_action':[], 'raw_output':'action'} for i in range(2)]
            rows[0].pop('frame'); rows[0]['processed_frame']=base64.b64encode((p/'frame.jpg').read_bytes()).decode(); rows[0]['action_string']=[]
            log=p/'execution.jsonl'; log.write_text(''.join(json.dumps(x)+'\n' for x in rows))
            result=process_jsonl_to_video(log,p/'out',fps=5,hold_seconds=1)
            cap=cv2.VideoCapture(str(result)); self.assertTrue(cap.read()[0]);self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),10);cap.release()
            report=json.loads(result.with_suffix('.export.json').read_text());self.assertEqual(report['thought_records'],1)
            self.assertEqual(report['rendered_records'],2)
    def test_missing_frame_fails(self):
        with self.assertRaises(FileNotFoundError): load_frame({'frame':'missing.jpg'},Path('/tmp'))
    def test_long_text_is_paginated(self):
        from PIL import ImageFont
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); cv2.imwrite(str(p/'frame.jpg'),np.zeros((12,16,3),np.uint8))
            text='A long reflection. '*300
            pages=list(render_pages({'frame':'frame.jpg','thought':text},p))
            self.assertGreater(len(pages),1)
            font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
            self.assertEqual(''.join(wrap_pixels([text],font,100)),text)

if __name__=='__main__': unittest.main()
