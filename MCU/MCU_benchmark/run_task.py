import argparse
from pathlib import Path
import yaml
import os

def extract_info(yaml_content, filename):
    config = yaml.safe_load(yaml_content)
    commands = config.get('custom_init_commands', [])
    text = config.get('text', Path(filename).stem.replace('_', ' '))
    if not isinstance(commands, list) or not all(isinstance(c, str) and c.startswith('/') for c in commands):
        raise ValueError(f"Invalid custom_init_commands in {filename}")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Invalid task text in {filename}")
    print("File:", filename, "Commands:", commands, "Text:", text, flush=True)
    return commands, text


def get_video(commands, text, record_path, *, steps=600, episodes=2, device="cuda"):

    import minestudio
    import torch
    from minestudio.simulator import MinecraftSim
    from minestudio.simulator.callbacks import CommandsCallback, RecordCallback, JudgeResetCallback
    from minestudio.models.steve_one import SteveOnePolicy
    print(f"MineStudio runtime: {minestudio.__file__}", flush=True)
    env = MinecraftSim(
        obs_size=(128, 128), 
        callbacks=[
            CommandsCallback(commands),
            JudgeResetCallback(steps),
            RecordCallback(record_path=record_path, fps=30, frame_type="pov"),
        ]
    )

    try:
        model = SteveOnePolicy.from_pretrained("CraftJarvis/MineStudio_STEVE-1.official").to(device)
        model.eval()
        condition = model.prepare_condition({'cond_scale': 4.0, 'text': text})
        with torch.inference_mode():
            for episode in range(episodes):
                obs, info = env.reset()
                state_in = None
                for step in range(steps):
                    image = torch.as_tensor(obs['image'], device=device)[None, None]
                    action, state_in = model.get_action(
                        {'image': image, 'condition': condition}, state_in, input_shape='BT*')
                    action = {key: value[0, 0].cpu().numpy() for key, value in action.items()}
                    obs, reward, terminated, truncated, info = env.step(action)
                    if step == 0 or (step + 1) % 100 == 0:
                        print(f"episode={episode} step={step + 1} image={obs['image'].shape}", flush=True)
                    if terminated or truncated:
                        break
    finally:
        env.close()
    print(f"TASK_RUN_PASS: {record_path}", flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run Minecraft tasks')
    parser.add_argument('--difficulty', type=str, help='Difficulty level (simple or hard)')
    parser.add_argument('--task', help='Run only this task filename stem')
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--episodes', type=int, default=2)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).parent / 'output')
    args = parser.parse_args()
    if args.steps < 1 or args.episodes < 1:
        parser.error('--steps and --episodes must be positive')

    difficulty = args.difficulty
    if difficulty not in ['simple', 'hard']:
        print("Invalid difficulty level. Please choose 'simple' or 'hard'.")
        exit()

    directory = Path(__file__).parent / 'task_configs' / difficulty

    if args.task and not (directory / f'{args.task}.yaml').is_file():
        parser.error(f'Unknown task: {args.task}')
    for filename in sorted(os.listdir(directory)):
        if args.task and Path(filename).stem != args.task:
            continue
        if filename.endswith('.yaml'):
            file_path = os.path.join(directory, filename)
            with open(file_path, 'r', encoding='utf-8') as file:
                yaml_content = file.read()
            
            commands, text = extract_info(yaml_content, filename)
            file_path = args.output_dir / f"steve_{difficulty}" / Path(filename).stem

            if any(file_path.glob("episode_*.mp4")):
                print(f"File {file_path} exists")
            else:
                print("input text", text)
                get_video(commands, text, file_path, steps=args.steps, episodes=args.episodes, device=args.device)