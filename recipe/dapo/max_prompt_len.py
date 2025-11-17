import pandas as pd
import pyarrow.parquet as pq
import numpy as np # 确保导入 numpy
from transformers import AutoTokenizer

TOKENIZER = AutoTokenizer.from_pretrained("/root/verl/models/Qwen2.5-1.5B-Instruct", use_fast=True)

def calculate_max_prompt_length_tokens(parquet_file_path, tokenizer, prompt_column_name='prompt'):
    """
    计算 Parquet 文件中 'prompt' 列的最大 prompt Token 数量。

    Args:
        parquet_file_path (str): Parquet 文件的路径。
        tokenizer (AutoTokenizer): 用于计算 Token 数量的 Tokenizer 实例。
        prompt_column_name (str): 包含 prompt 数据的列名，默认为 'prompt'。

    Returns:
        int: 找到的最大 prompt Token 数量。
    """
    if tokenizer is None:
        print("Error: Tokenizer is not loaded or provided.")
        return 0

    try:
        # 使用 pyarrow 直接读取 Parquet 文件，这通常更高效
        table = pq.read_table(parquet_file_path, columns=[prompt_column_name])
        df = table.to_pandas()

        if prompt_column_name not in df.columns:
            print(f"Error: Column '{prompt_column_name}' not found in the Parquet file.")
            return 0
        
        # 提取 prompt 列
        prompts = df[prompt_column_name]
        max_length = 0

        # 遍历每一行数据
        for prompt_entry in prompts:
            current_prompt_list = None
            
            # 处理 NumPy 数组或直接列表
            if isinstance(prompt_entry, np.ndarray):
                # 将 NumPy 数组转换为 Python 列表
                current_prompt_list = prompt_entry.tolist()
            elif isinstance(prompt_entry, list):
                # 处理本身就是列表的情况
                current_prompt_list = prompt_entry
            else:
                # 忽略或处理其他类型（如 None, 字符串等）
                continue

            # 确保 current_prompt_list 是一个列表
            if current_prompt_list is not None and isinstance(current_prompt_list, list):
                current_length = 0
                
                # 遍历列表中的每个字典
                for item in current_prompt_list:
                    # 确保 item 是一个字典并且包含 'content' 键
                    if isinstance(item, dict) and 'content' in item:
                        content = item['content']
                        if isinstance(content, str):
                            # 替换：使用 tokenizer.encode 计算 Token 数量
                            # add_special_tokens=False 确保我们只计算内容本身的 Token
                            tokens = tokenizer.encode(content, add_special_tokens=False)
                            current_length += len(tokens)
                            
                # 更新最大长度
                if current_length > max_length:
                    max_length = current_length

        return max_length

    except FileNotFoundError:
        print(f"Error: File not found at {parquet_file_path}")
        return 0
    except Exception as e:
        print(f"An error occurred: {e}")
        return 0

# --- 示例用法 ---
# 替换为你的 Parquet 文件路径
parquet_file = '/root/verl/data/math/train.parquet' 

max_prompt_len = calculate_max_prompt_length_tokens(parquet_file,TOKENIZER)

if max_prompt_len > 0:
    print(f"\n✅ Parquet 文件 '{parquet_file}' 中的 max_prompt_length 为: **{max_prompt_len}**")
else:
    print(f"\n⚠️ 未能计算 max_prompt_length，请检查文件路径和列名是否正确。")