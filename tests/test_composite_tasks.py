"""Custom task definitions and explicit configured inventory/requirements."""
import json
from pathlib import Path
import unittest
import yaml

ROOT = Path(__file__).resolve().parents[1]

class Tests(unittest.TestCase):
    def test_task_configs_are_explicit_and_runnable_by_adapter(self):
        matrix = json.loads((ROOT / 'configs/r2/failure_v1/composite_matrix.json').read_text())
        self.assertEqual(len(matrix['tasks']) * len(matrix['seeds']) * len(matrix['conditions']), 18)
        for name in matrix['tasks']:
            config = yaml.safe_load((ROOT / f'MCU/MCU_benchmark/task_configs/compositional/{name}.yaml').read_text(encoding='utf-8'))
            self.assertEqual(config['custom_init_commands'][0], '/clear @s')
            self.assertTrue(all(c.startswith('/') for c in config['custom_init_commands']))
            self.assertTrue(config['actrethink_metadata']['custom_task'])
            self.assertIn('初始', config['text'])
            for word in ('自定义', '非官方', '阶段完成', '求助'):
                self.assertNotIn(word, config['text'])

    def test_s2_prompt_is_high_level_and_execution_only(self):
        text = (ROOT / 'configs/r2/failure_v1/guidance_prompt.txt').read_text(encoding='utf-8')
        for phrase in ('plan', 'failure', '不是S1的原始动作提案', '10至30字', '50字以内'):
            self.assertIn(phrase, text)

if __name__ == '__main__':
    unittest.main()
