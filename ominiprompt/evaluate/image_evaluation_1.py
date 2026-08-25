import os
os.environ.setdefault("VLLM_CONFIG_ROOT", os.getenv("VLLM_CONFIG_ROOT", os.path.abspath(".")))

from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from qwen_vl_utils import process_vision_info

class Image_evaluation:
    def __init__(self, model_path=None):
        self.model_path = model_path or os.getenv("QWEN_VL_MODEL_PATH")
        if not self.model_path:
            raise ValueError("Set QWEN_VL_MODEL_PATH or pass model_path.")
        self.model_path = model_path
        
        self.llm = LLM(
            model=self.model_path,
            tensor_parallel_size=1, # 设置为1以减少GPU内存使用
            gpu_memory_utilization=0.8, # 控制GPU内存使用率
            max_model_len=32768, # 限制最大序列长度
            enforce_eager=True,   # 关闭 CUDAGraph，节省显存
        )
        self.sampling_params = SamplingParams(
            temperature=0.1,
            top_p=0.001,
            repetition_penalty=1.05,
            max_tokens=512,
            stop_token_ids=[],
        )
        self.processor = AutoProcessor.from_pretrained(self.model_path)
    
    def generate(self, image_path, prompt):

        messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image_path,
                },
                {"type": "text", "text": prompt},
            ],
        }
        ]
        

        prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        image_inputs, video_inputs = process_vision_info(messages)
        mm_data = {}
        
        if image_inputs:
            mm_data["image"] = image_inputs
        
        llm_inputs = {
            "prompt": prompt,
            "multi_modal_data": mm_data,
        }
        
        outputs = self.llm.generate([llm_inputs], sampling_params=self.sampling_params)
        
        return outputs[0].outputs[0].text

# img_path = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg"
# prompt_str = "请用中文描述一下这张图片"


# model = QwenVLModel()
# output_text = model.generate(img_path, prompt_str)

# print(output_text)