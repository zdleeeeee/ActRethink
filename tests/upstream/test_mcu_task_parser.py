"""Regression: Hydra defaults must not become Minecraft commands."""
import importlib.util
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[2] / 'MCU/MCU_benchmark/run_task.py'

@unittest.skipUnless(path.is_file(), 'requires the patched MCU checkout; see patches/mcu-run-task.patch')
class TaskParserTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('mcu_run_task', path)
        cls.runner = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(cls.runner)
        except ModuleNotFoundError as exc:
            raise unittest.SkipTest(f'MCU checkout dependency unavailable: {exc.name}') from exc

    def test_only_initialization_commands_and_actual_instruction(self):
        commands, instruction = self.runner.extract_info(
            'custom_init_commands:\n- /give @s minecraft:stone 1\ndefaults:\n- base\n- _self_\ntext: "Collect stone: one block"\n',
            'collect_stone.yaml')
        self.assertEqual(commands, ['/give @s minecraft:stone 1'])
        self.assertEqual(instruction, 'Collect stone: one block')

if __name__ == '__main__':
    unittest.main()
