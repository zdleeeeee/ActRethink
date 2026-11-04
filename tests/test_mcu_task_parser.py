"""Regression: Hydra defaults must not become Minecraft commands."""
import importlib.util
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[1] / 'MCU/MCU_benchmark/run_task.py'
spec = importlib.util.spec_from_file_location('mcu_run_task', path)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

class TaskParserTest(unittest.TestCase):
    def test_only_initialization_commands_and_actual_instruction(self):
        commands, instruction = runner.extract_info(
            'custom_init_commands:\n- /give @s minecraft:stone 1\ndefaults:\n- base\n- _self_\ntext: "Collect stone: one block"\n',
            'collect_stone.yaml')
        self.assertEqual(commands, ['/give @s minecraft:stone 1'])
        self.assertEqual(instruction, 'Collect stone: one block')

if __name__ == '__main__':
    unittest.main()
