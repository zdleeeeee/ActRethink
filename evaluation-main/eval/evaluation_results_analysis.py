import pandas as pd
import json
import os
import numpy as np

def process_jsonl_to_statitics_csv(input_filename):
    if isinstance(input_filename, str):
        input_files = [input_filename]
    else:
        input_files = input_filename
    output_csv_filename = input_files[0].replace(".jsonl",".csv")

    # 用于存储从文件中读取的字典列表
    data = []

    try:
        # 打开并读取输入文件
        for input_filename in input_files:
            with open(input_filename, 'r', encoding='utf-8') as f:
                for line in f:
                    # 移除行尾的空白符（包括换行符）
                    stripped_line = line.strip()
                    if stripped_line: # 确保不是空行
                        try:
                            # 将每一行（JSON 字符串）解析为 Python 字典
                            task_dict = json.loads(stripped_line)
                            data.append(task_dict)
                        except json.JSONDecodeError as e:
                            print(f"Warning: Skipping malformed JSON line: {stripped_line} - Error: {e}")

        if not data:
            print(f"Error: No valid data found in '{input_filename}'. Please check the file content.")
        else:


            # 将数据转换为 pandas DataFrame
            df = pd.DataFrame(data)
            load_counts = None
            if "status" in df.columns:
                df["load_failed_count"] = (df["status"] == "load_failed").astype(int)
                df["evaluated_count"] = (df["status"] != "load_failed").astype(int)
                load_counts = df.groupby("task", sort=False)[["load_failed_count", "evaluated_count"]].sum().reset_index()
                # Infrastructure failures are not model failures and must not enter
                # the success-rate denominator. All-load-failed tasks get NaN rates.
                df = df[df["status"] != "load_failed"].copy()
            if "info" not in df.columns:
                df["info"] = [dict() for _ in range(len(df))]

            df["done"] = df["done"].astype(int)
            df["steps"] = df["steps"].astype(int)
            df["success_steps"] = df["steps"] * df["done"]
            df["thought_times"] = df["info"].apply(lambda x: x.get("thought_times", 0))
            df["avg_gen_thought_step"] = df["steps"] / df["thought_times"]
            df["avg_gen_thought_step"] = df["avg_gen_thought_step"].fillna(0)
            
            # df["score"] = df.loc[:, ["task", "info"]].apply(lambda x: get_subtask_score(x["task"], x.get("info")), axis=1)
            df["score"] = 0
            df["score"] = np.maximum(df["score"], df["done"])

            result = df.groupby('task',sort=False)[['steps', 'score', 'thought_times', 'avg_gen_thought_step']].mean().reset_index()
            result_2 = df[df["done"]==1].groupby('task',sort=False)[['success_steps']].mean().reset_index()
            result = result.merge(result_2, on='task', how='left')

            result["success_rate"] = result["score"].round(2)
            result["avg_steps"] = result["steps"].round(2)
            result["avg_gen_thought_step"] = result["avg_gen_thought_step"].round(1)
            result["success_steps"] = result["success_steps"].round(2)

            result.drop(['steps', 'score'], axis=1, inplace=True)


            new_order = ["task", "success_rate", "success_steps", "avg_steps", "thought_times", "avg_gen_thought_step"]
            result = result.reindex(columns=new_order)
            if load_counts is not None:
                result = load_counts.merge(result, on="task", how="left", sort=False)

            result.to_csv(output_csv_filename, index=False, encoding='utf-8')

            print(f"数据已成功从 '{input_files}' 读取并保存到 '{output_csv_filename}' 文件中。")
            
            return output_csv_filename
    except FileNotFoundError:
        print(f"错误: 未找到文件 '{input_filename}'。请确保文件存在于脚本的同一目录下。")
    except Exception as e:
        print(f"发生了一个意外错误: {e}")

if __name__ == "__main__":
    # 定义输入文件和输出文件的名称
    input_filename = [rf"1-4 test.jsonl"]  # 假设您的数据在这个文件中
    # input_filename = r"C:\Users\Admin\Downloads\benchmark_0905 (2).jsonl"
    process_jsonl_to_statitics_csv(input_filename)
