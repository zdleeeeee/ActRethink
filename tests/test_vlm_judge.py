"""Judge stopping rules without loading model weights or using a GPU."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_serving.vlm_judge_server import Backend


class JudgeTests(unittest.TestCase):
    def test_chat_end_stops_generation_and_is_reported_as_stop(self):
        class Inputs(dict):
            input_ids = SimpleNamespace(shape=(1, 4))
            def to(self, device):
                return self

        class Processor:
            tokenizer = SimpleNamespace(
                eos_token_id=248046,
                decode=lambda tokens, **kwargs: 'Overall Scores:')
            def apply_chat_template(self, *args, **kwargs):
                return 'prompt'
            def __call__(self, **kwargs):
                return Inputs()

        class Model:
            generation_config = SimpleNamespace(eos_token_id=248044)
            final_token = 248046
            def generate(self, **kwargs):
                # If chat EOS is missing, the model would keep generating.
                if 248046 not in kwargs.get('eos_token_id', []):
                    raise AssertionError('chat end token is not a generation stop')
                return np.array([[1, 2, 3, 4, 100, self.final_token]])

        backend = Backend.__new__(Backend)
        backend.path = '/test/model'
        backend.processor = Processor()
        backend.model = Model()
        backend.torch = SimpleNamespace(inference_mode=nullcontext)
        for token, reason in [(248046, 'stop'), (248044, 'stop'), (100, 'length')]:
            with self.subTest(final_token=token):
                backend.model.final_token = token
                response = backend.generate([{'role': 'user', 'content': 'rate'}], max_tokens=2)
                self.assertEqual(response['choices'][0]['finish_reason'], reason)
                self.assertEqual(response['usage']['completion_tokens'], 2)

    def test_stop_ids_merge_model_and_tokenizer(self):
        from model_serving.vlm_judge_server import merge_eos_token_ids
        self.assertEqual(merge_eos_token_ids(248044, 248046), [248044, 248046])
        self.assertEqual(merge_eos_token_ids([248044, 248046], 248046), [248044, 248046])
        self.assertEqual(merge_eos_token_ids(None, 248046), [248046])
        self.assertEqual(merge_eos_token_ids([248044, 248046], None), [248044, 248046])
        with self.assertRaises(ValueError):
            merge_eos_token_ids(None, None)


if __name__ == '__main__':
    unittest.main()
