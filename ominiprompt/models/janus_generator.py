import concurrent.futures
import os
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from models.llm_client import require_path


class JanusGenerator:
    def __init__(self, args, logger):
        from janus.models import MultiModalityCausalLM, VLChatProcessor

        self.logger = logger
        self.args = args
        self.num_images_per_prompt = args.num_images_per_prompt
        self.model_path = require_path("JANUS_MODEL_PATH")

        self.vl_chat_processor = VLChatProcessor.from_pretrained(self.model_path)
        self.model = MultiModalityCausalLM.from_pretrained(
            self.model_path, trust_remote_code=True
        )
        self.model = self.model.to(torch.bfloat16).cuda().eval()

        if getattr(args, "torch_compile", False) and hasattr(torch, "compile"):
            self.logger.info("Applying torch.compile to Janus-Pro...")
            self.model.language_model = torch.compile(
                self.model.language_model, mode="max-autotune", fullgraph=True
            )
            self.model.gen_vision_model = torch.compile(
                self.model.gen_vision_model, mode="max-autotune", fullgraph=True
            )

    def _build_prompt(self, text: str) -> str:
        conversation = [
            {"role": "<|User|>", "content": text},
            {"role": "<|Assistant|>", "content": ""},
        ]
        sft_format = self.vl_chat_processor.apply_sft_template_for_multi_turn_prompts(
            conversations=conversation,
            sft_format=self.vl_chat_processor.sft_format,
            system_prompt="",
        )
        return sft_format + self.vl_chat_processor.image_start_tag

    @torch.inference_mode()
    def _generate_single_prompt(
        self,
        prompt: str,
        parallel_size: int = 1,
        temperature: float = 1.0,
        cfg_weight: float = 5.0,
        img_size: int = 384,
        patch_size: int = 16,
    ):
        image_token_num_per_image = (img_size // patch_size) ** 2

        input_ids = self.vl_chat_processor.tokenizer.encode(prompt)
        input_ids = torch.LongTensor(input_ids).cuda()

        tokens = torch.zeros((parallel_size * 2, len(input_ids)), dtype=torch.long).cuda()
        for i in range(parallel_size * 2):
            tokens[i, :] = input_ids
            if i % 2 != 0:
                tokens[i, 1:-1] = self.vl_chat_processor.pad_id

        inputs_embeds = self.model.language_model.get_input_embeddings()(tokens)
        generated_tokens = torch.zeros(
            (parallel_size, image_token_num_per_image), dtype=torch.int
        ).cuda()

        past_key_values = None
        for i in range(image_token_num_per_image):
            outputs = self.model.language_model.model(
                inputs_embeds=inputs_embeds,
                use_cache=True,
                past_key_values=past_key_values,
            )
            past_key_values = outputs.past_key_values
            hidden_states = outputs.last_hidden_state

            logits = self.model.gen_head(hidden_states[:, -1, :])
            logit_cond = logits[0::2, :]
            logit_uncond = logits[1::2, :]

            logits = logit_uncond + cfg_weight * (logit_cond - logit_uncond)
            probs = torch.softmax(logits / temperature, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            generated_tokens[:, i] = next_token.squeeze(dim=-1)

            next_token = torch.cat([next_token, next_token], dim=1).view(-1)
            img_embeds = self.model.prepare_gen_img_embeds(next_token)
            inputs_embeds = img_embeds.unsqueeze(1)

        dec = self.model.gen_vision_model.decode_code(
            generated_tokens.to(dtype=torch.int),
            shape=[parallel_size, 8, img_size // patch_size, img_size // patch_size],
        )
        dec = dec.to(torch.float32).cpu().numpy().transpose(0, 2, 3, 1)
        dec = np.clip((dec + 1) / 2 * 255, 0, 255).astype(np.uint8)
        return [dec[i] for i in range(parallel_size)]

    def save_image_worker(self, image_array: np.ndarray, path: str):
        try:
            Image.fromarray(image_array).save(path)
            return path
        except Exception as e:
            self.logger.error(f"Failed to save image to {path}: {e}")
            return None

    def generate_n_images(self, base_path, query, response):
        janus_prompt = self._build_prompt(response)
        images = self._generate_single_prompt(
            prompt=janus_prompt,
            parallel_size=self.num_images_per_prompt,
        )
        image_paths = []
        re_query = query.rstrip(".")
        for i, img_array in enumerate(images):
            image_path = os.path.join(base_path, f"{re_query}_{i}.png")
            image_paths.append(self.save_image_worker(img_array, image_path))
        return image_paths

    def generate_batch_images(self, base_path: str, valid_pairs: List[Dict[str, Any]]) -> List[str]:
        os.makedirs(base_path, exist_ok=True)
        total_images = len(valid_pairs) * self.num_images_per_prompt
        all_image_paths = [None] * total_images

        with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
            future_to_index = {}
            for prompt_idx, pair in enumerate(tqdm(valid_pairs, desc="Generating with Janus-Pro")):
                query = pair["query"]
                prompt_text = pair["prompt"]
                try:
                    janus_prompt = self._build_prompt(prompt_text)
                    images = self._generate_single_prompt(
                        prompt=janus_prompt,
                        parallel_size=self.num_images_per_prompt,
                    )
                    re_query = query.rstrip(".")
                    for i, img_array in enumerate(images):
                        image_path = os.path.join(base_path, f"{re_query}_{i}.png")
                        future = executor.submit(self.save_image_worker, img_array, image_path)
                        future_to_index[future] = prompt_idx * self.num_images_per_prompt + i
                except Exception as e:
                    self.logger.error(f"Failed to generate for query '{query}': {e}")

            for future in concurrent.futures.as_completed(future_to_index):
                global_index = future_to_index[future]
                try:
                    path = future.result()
                    if path:
                        all_image_paths[global_index] = path
                except Exception as e:
                    self.logger.error(f"Image saving failed for index {global_index}: {e}")
        return [path for path in all_image_paths if path is not None]
