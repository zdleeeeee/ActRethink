import yaml
import os

# 配置输入YAML文件路径，请根据实际情况调整
INPUT_YAML_PATH = r'env\genshin\tasks\task_config\open_chest.yaml'

class MyDumper(yaml.Dumper):
    pass

def represent_list_flow(dumper, data):
    # 判断是不是最里层的 list
    # 这里只对长度不为0且所有元素不是 list/dict 的 list 用 flow style
    if all(not isinstance(i, (list, dict)) for i in data):
        return dumper.represent_sequence('tag:yaml.org,2002:seq', data, flow_style=True)
    else:
        return dumper.represent_sequence('tag:yaml.org,2002:seq', data, flow_style=False)

MyDumper.add_representer(list, represent_list_flow)

def split_tasks(input_path):
    # 确保输出目录存在
    output_dir = os.path.dirname(input_path)
    os.makedirs(output_dir, exist_ok=True)
    
    # 读取YAML文件
    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            tasks = yaml.safe_load(f)
        

        key = list(tasks.keys())[0]
        new_tasks = dict()
        new_tasks[key] = dict()
        index = 1
        for task_id, task in tasks[key].items():
            id = int(task_id.replace("task", ""))
            # print(id, id // 1000 - index // 1000)
            if id // 1000 - index // 1000 > 0:
                index = id // 1000 * 1000 + 1
            new_tasks[key][f"task{index}"] = task
            index += 1
        
        # 遍历任务并保存为单独文件
        base_name = os.path.basename(input_path).split(".")[0]
        output_filename = os.path.join(os.path.dirname(input_path), f"{base_name}_format.yaml") 
        with open(output_filename, 'w', encoding='utf-8') as f:
            yaml.dump(new_tasks, f, Dumper=MyDumper, allow_unicode=True, sort_keys=False)

    
    except FileNotFoundError:
        print(f"错误：找不到文件 {input_path}")
    except yaml.YAMLError as e:
        print(f"YAML解析错误：{e}")
    except Exception as e:
        print(f"发生错误：{e}")

if __name__ == "__main__":
    split_tasks(INPUT_YAML_PATH)
