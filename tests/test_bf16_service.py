import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model_serving.bf16_server import Session

USER={'role':'user','content':[{'type':'image_url','image_url':'data:image/jpeg;base64,AA=='}]}
ACTION='<|action_start|>0 0 0<|action_sep|><|action_end|>'
class SessionTests(unittest.TestCase):
    def test_history_reset_and_thinking_schedule(self):
        s=Session(force_thinking_steps=3,history_rounds=2)
        self.assertEqual(len(s.prepare('goal',USER)),2)
        s.commit(USER,ACTION)
        self.assertEqual(len(s.prepare('goal',USER)),4)
        s.commit(USER,ACTION)
        self.assertTrue(s.force_thinking())
        s.commit(USER,'<|thought_start|>new<|thought_end|>'+ACTION)
        self.assertFalse(s.force_thinking())
        self.assertEqual(len(s.history.reasoning),1)
        self.assertEqual(len(s.prepare('new goal',USER)),2)
        self.assertEqual(len(s.history.reasoning),0)
    def test_reset_and_continuous_limit(self):
        s=Session(force_thinking_steps=2)
        s.prepare('goal',USER); s.commit(USER,ACTION); s.commit(USER,ACTION)
        self.assertEqual(s.history.continuous,[])
        s.reset(); self.assertEqual(s.steps_since_thinking,0)
        self.assertIsNone(s.system)
    def test_template_has_no_native_think(self):
        from model_serving.bf16_server import generation_text
        class Processor:
            def apply_chat_template(self,messages,**kw):
                self.kw=kw; return 'templated'
        p=Processor(); text=generation_text(p,[])
        self.assertEqual(text,'templated<|im_start|>assistant\n')
        self.assertFalse(p.kw['add_generation_prompt'])
        self.assertNotIn('<think>',text)
if __name__=='__main__': unittest.main()
