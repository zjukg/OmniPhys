import os
os.environ.setdefault("VLLM_CONFIG_ROOT", os.getenv("VLLM_CONFIG_ROOT", os.path.abspath(".")))


from dataclasses import asdict
from vllm import LLM, SamplingParams, EngineArgs
from typing import NamedTuple, Optional
from vllm.lora.request import LoRARequest

class ModelRequestData(NamedTuple):
    engine_args: EngineArgs
    prompts: list[str]
    stop_token_ids: Optional[list[int]] = None
    lora_requests: Optional[list[LoRARequest]] = None


class Image_evaluation:
    def __init__(self, model_path=None):
        self.model_path = model_path or os.getenv("QWEN_VL_MODEL_PATH")
        if not self.model_path:
            raise ValueError("Set QWEN_VL_MODEL_PATH or pass model_path.")
        self.model_path = model_path
        self.req_data = self.get_models(self.model_path)
        
        default_limits = {"image": 0, "video": 0, "audio": 0}
        
        self.req_data.engine_args.limit_mm_per_prompt = default_limits | dict(
            self.req_data.engine_args.limit_mm_per_prompt or {}
        )

        engine_args = asdict(self.req_data.engine_args)|{
            "tensor_parallel_size":4
        }

        self.llm = LLM(**engine_args)

        self.sampling_params = SamplingParams(
            temperature=0.2,
            max_tokens=256,
            stop_token_ids=self.req_data.stop_token_ids
        
        )

    def get_models(self, model_name):
        
        engine_args = EngineArgs(
            model=model_name,
            max_model_len=4096,
            max_num_seqs=5,
            mm_processor_kwargs={
                "min_pixels": 28 * 28,
                "max_pixels": 1280 * 28 * 28,
                "fps": 1,
            },
            limit_mm_per_prompt={"image": 1},
        )


        return ModelRequestData(
            engine_args=engine_args,
            prompts=[],
        )

    
    def get_prompt(self, question):
        placeholder = "<|image_pad|>"
        prompt = [
            (
                "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                f"<|im_start|>user\n<|vision_start|>{placeholder}<|vision_end|>"
                f"{question}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
        ]
        return prompt
    
    def generate(self, inputs):
        
        return self.llm.generate(inputs, sampling_params=self.sampling_params)