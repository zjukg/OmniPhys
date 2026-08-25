import matplotlib.pyplot as plt
import os
import json
from textgrad.tasks.base import DataLoader
from textgrad.autograd.string_based_ops import StringBasedFunction
from typing import Callable, Dict
from textgrad.variable import Variable
from textgrad import logger
from textgrad.autograd.function import BackwardContext
import numpy as np
import re
from typing import List, Dict, Any

def set_seed(seed=0):
    import random
    import numpy as np
    import torch
    import os

    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

    # 如果你使用 PyTorch（即使只是间接用，比如 diffusion model）
    try:
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # if multi-GPU
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass  # 如果没用 PyTorch 也不报错

def make_loader(train_set ,batch_size):
    def json_to_list(set):
        
        questions = [ f"Question: {question['question']}\n" f"Options:\n" f"A. {question['options']['A']}\n" f"B. {question['options']['B']}\n" f"C. {question['options']['C']}\n" f"D. {question['options']['D']}\n" + (f"E. {question['options']['E']}\n" if 'E' in question['options'] else "") for question in set ]
        references = [reference['answer_idx'] for reference in set]
        explanation = [reference['answer'] for reference in set]
        return list(zip(questions,references,explanation))
    
    def expand_prompts_json_to_list(set):
        
        querys = [ f"{queries['query']}" for queries in set ]
        en_prompts = [f"{queries['expand_prompt']}" for queries in set]
        return list(zip(querys,en_prompts))


    print("*" * 50)
    train_set = expand_prompts_json_to_list(train_set)

    print("Length of train set: ", len(train_set))


    print("*"* 50)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)

    return train_loader


def get_dataset(base_path, dataset_name, train_file="train.json"):
    
    train_data_path = os.path.join(base_path, dataset_name, train_file)
    valid_data_path = os.path.join(base_path, dataset_name, "valid.json")
    test_data_path = os.path.join(base_path, dataset_name, "test.json")
    #all_data_path = os.path.join(base_path, dataset_name,"all_data.json")

    with open(train_data_path, 'r', encoding='utf-8') as f:
        train_data = json.load(f)
    
    with open(valid_data_path, 'r', encoding='utf-8') as f:
        valid_data = json.load(f)

    with open(test_data_path, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    
    
    return train_data, valid_data, test_data

def remove_trailing_dot(s):
    return s[:-1] if s.endswith('.') else s

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
                            np.int16, np.int32, np.int64, np.uint8,
                            np.uint16, np.uint32, np.uint64)):
            return int(obj)
        elif isinstance(obj, (np.float16, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.ndarray,)):
            return obj.tolist()  # 转换数组
        return super(NumpyEncoder, self).default(obj)


def plot_validation_curve(steps, scores, base_save_path, image_name):
    os.makedirs(base_save_path, exist_ok=True)

     # 构建完整文件路径（包含文件名）
    save_file_path = os.path.join(base_save_path, image_name+"validation_curve.png")


    plt.figure(figsize=(10, 6))
    plt.plot(steps, scores, marker='o', linestyle='-', color='b')
    plt.title('Validation Score vs Training Steps')
    plt.xlabel('Training Step')
    plt.ylabel('Validation Score')
    plt.grid(True)
    plt.tight_layout()
    
    plt.savefig(save_file_path)
    plt.close()

class newStringBasedFunction(StringBasedFunction):
    def __init__(self, function_purpose: str, fn: Callable=None):
        """
        Autograd function for string-based functions.

        :param fn: The function to execute for the forward pass.
        :type fn: Callable
        :param function_purpose: The description of the purpose of the function. Analogous to role description for variables.
        :type function_purpose: str
        """
        super().__init__(fn=fn, function_purpose=function_purpose)
        self.fn = fn
        self.function_purpose = function_purpose

    def forward(self, 
                inputs: Dict[str, Variable], value: str,
                response_role_description: str = None) -> Variable:
        """
        The forward mode for string-based functions

        :param inputs: The arguments that will be passed to the string based function. The keys are the names of the arguments.
        :type fn: Dict[str, Variable]
        :param response_role_description: The role description of the output variable. 
        :type response_role_description: str
        """        
        if response_role_description is None:
            response_role_description = f"Output of the visuable-based function with purpose: {self.function_purpose}"
        
        
        # Create the response variable
        response = Variable(
            value=str(value),
            predecessors=list(inputs.values()),
            role_description=response_role_description
        )
        
        # Populate the gradient function, using a container to store the backward function and the context
        response.set_grad_fn(BackwardContext(backward_fn=self.backward, 
                                             response=response, 
                                             function_purpose=self.function_purpose,
                                             inputs=inputs))

        return response

def robust_json_loads(s: str):
    """尝试修复并解析 JSON，失败则返回 None"""
    if not s or not isinstance(s, str):
        return None
    
    # 1. 修复非法转义（你已有的函数）
    def fix_invalid_escapes(text: str) -> str:
        def replace_escape(m):
            char = m.group(1)
            if char not in '"\\/bfnrtu':
                return '\\\\' + char
            return m.group(0)
        return re.sub(r'\\([^"\\/bfnrtu])', replace_escape, text)
    
    # 2. 尝试直接解析
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass

    # 3. 修复后重试
    try:
        fixed = fix_invalid_escapes(s)
        return json.loads(fixed)
    except json.JSONDecodeError:
        return None

def extract_expand_text(response_text: str) -> str:
    """
    从 LLM 响应中提取 expand_text，支持两种模式：
    1. JSON 格式: {"expand_text": "xxx"}
    2. 自由文本: 直接返回全文（或清理后）
    """
    # 阶段1: 尝试 JSON 解析
    parsed = robust_json_loads(response_text)
    if parsed is not None:
        if isinstance(parsed, dict) and "expanded_text" in parsed:
            return str(parsed["expanded_text"]).strip()
        elif isinstance(parsed, str):
            # 某些情况下模型只返回字符串（如 "{...}" 被截断）
            return parsed.strip()
    
    # 阶段2: 启发式提取
    # 移除可能的 Markdown 代码块
    cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', response_text.strip(), flags=re.MULTILINE | re.IGNORECASE)
    
    # 如果包含 "expand_text" 字段但非完整 JSON（如：expand_text: "xxx"）
    match = re.search(r'["\']?expanded_text["\']?\s*[:=]\s*["\']?(.*?)["\']?\s*$', cleaned, re.DOTALL | re.IGNORECASE)
    if match:
        candidate = match.group(1).strip()
        # 移除尾部可能的标点或多余引号
        candidate = re.sub(r'["\']+$', '', candidate)
        return candidate
    
    # 阶段3: 默认返回全部内容（作为最后手段）
    return cleaned.strip()

def fix_invalid_escapes(s: str) -> str:
    #"""
    #修复 JSON 字符串中的非法转义序列，例如 \r, \x, \a 等后面跟了非预期字符
    #将 \X 替换为 \\X（即显示为字面量反斜杠+字母），避免 JSON 解析失败
    #"""
    # 匹配反斜杠 + 任意非合法转义字符（非 " \ / b f n r t u）
    # 合法转义字符：https://www.json.org/json-en.html
    # 我们只保留标准 JSON 转义，其余都转义掉
    def replace_escape(match):
        char = match.group(1)
        # 如果不是标准转义字符，就转义反斜杠本身
        if char not in '"\\/bfnrtu':
            return '\\\\' + char  # 输出 \\X，表示字面量 "\X"
        else:
            return match.group(0)  # 保留原样

    # 替换所有非法 \X
    fixed = re.sub(r'\\([^"\\/bfnrtu])', replace_escape, s)
    return fixed

def build_multi_question_prompt(questions: List[str]) -> str:
    numbered_qs = "\n".join([f"{i+1}. {q}" for i, q in enumerate(questions)])
    return (
        "You are an expert in visual and physical reasoning. "
        "Answer the following questions about the image. "
        "For each question, respond with only 'yes' or 'no'. "
        "List your answers in the same order as the questions, separated by commas.\n\n"
        "Questions:\n"
        f"{numbered_qs}\n\n"
        "Answers:"
    )


def parse_multi_answers(output: str, expected_count: int) -> List[str]:
    # 尝试提取 Answers: 之后的内容
    if "Answers:" in output:
        output = output.split("Answers:", 1)[-1]
    # 移除句号、换行等
    output = output.replace(".", "").replace("\n", "").strip()
    parts = [p.strip() for p in output.split(",")]
    # 只取前 expected_count 个
    answers = parts[:expected_count]
    # 补齐缺失
    while len(answers) < expected_count:
        answers.append("")
    return answers


def normalize_answer(ans: str) -> str:

    if ans is None:
        ans = "EVAL_ERROR"
    elif isinstance(ans, str):
        ans =  ans.strip().lower()
    # 如果是其他类型（如 dict/list），转为字符串
    else:
        ans =  str(ans).strip().lower()
        
    if ans.startswith("yes") or ans in {"y", "true", "correct"}:
        return "yes"
    if ans.startswith("no") or ans in {"n", "false", "incorrect"}:
        return "no"
    return ans

def deal_with_prompt(current_prompt):
    # 确保 prompt 是字符串（如果不是，转为 JSON）
    if not isinstance(current_prompt, str):
        
        try:
            prompt_key = json.dumps(current_prompt, sort_keys=True, ensure_ascii=False)
        except TypeError:
            prompt_key = repr(current_prompt)
    else:
        prompt_key = current_prompt
    
    return prompt_key

