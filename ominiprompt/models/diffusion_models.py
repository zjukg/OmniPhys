import torch
from diffusers import  FluxPipeline
import requests
import json
import os
from tqdm import tqdm

import concurrent.futures

class FLUX:
    def __init__(self, args, logger) ->None:
        self.logger = logger
        self.args = args
        self.num_images_per_prompt = args.num_images_per_prompt
        from models.llm_client import require_path
        self.model_id = require_path("FLUX_MODEL_PATH")
        #self.device = f"cuda:{device}" if torch.cuda.is_available() else 'cpu'
        self.pipe = FluxPipeline.from_pretrained(self.model_id, torch_dtype=torch.bfloat16, device_map="balanced")
        if getattr(args, "torch_compile", False) and hasattr(torch, 'compile'):
            self.logger.info("Applying torch.compile for acceleration...")
            self.pipe.transformer = torch.compile(self.pipe.transformer, mode="max-autotune", fullgraph=True)
            self.pipe.vae = torch.compile(self.pipe.vae, mode="max-autotune", fullgraph=True)
            self.logger.info("torch.compile applied successfully.")
        # =======================================================
    
    def save_image_worker(self, image, path):
        try:
            image.save(path)
            return path
        except Exception as e:
            self.logger.error(f"failed to save image to {path}:{e}")
            return None
    

    def generate_images(self, base_path, query, response):
        image = self.pipe(response).images[0]
        file_name = f"{query}.png"           
        image_path = os.path.join(base_path, file_name)
        image.save(image_path)
        return image_path
    
    def remove_trailing_dot(self, s):
        return s[:-1] if s.endswith('.') else s

    def generate_n_images(self, base_path, query, response):

        images = self.pipe(prompt=response, num_images_per_prompt=self.num_images_per_prompt).images
        image_paths = []
        re_query = self.remove_trailing_dot(query)
        for i, image in enumerate(images):
            file_name = f"{re_query}_{i}.png"
            image_path = os.path.join(base_path, file_name)
            image.save(image_path)
            image_paths.append(image_path)
        
        return image_paths
    
    def generate_batch_images(self, base_path, valid_pairs):
        
        prompts_per_batch = self.args.prompts_per_batch
        num_images_per_prompt = self.args.num_images_per_prompt
        self.logger.info(f"Generating images in batches: {prompts_per_batch} prompts/batch, {num_images_per_prompt} images/prompt")

        generate_batch_images = [None] * len(valid_pairs) * num_images_per_prompt

        # 创建一个线程池用于IO操作
        with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
            future_to_index = {}
        
            for i in tqdm(range(0, len(valid_pairs), prompts_per_batch), desc="Generating Image Batches"):
                batch_pairs = valid_pairs[i:i + prompts_per_batch]
                batch_prompts = [p['prompt'] for p in batch_pairs]
                
                if not batch_prompts:
                    continue
                try:
                    generated_images = self.pipe(prompt=batch_prompts, num_images_per_prompt=num_images_per_prompt).images 
                    
                    # 将保存任务提交到线程池，不阻塞主线程
                    for j, pair in enumerate(batch_pairs):
                        re_query = self.remove_trailing_dot(pair['query'])
                        for k in range(num_images_per_prompt):
                            image_index_in_batch = j * num_images_per_prompt + k
                            image = generated_images[image_index_in_batch]
                            
                            file_name = f"{re_query}_{k}.png"
                            image_path = os.path.join(base_path, file_name)
                            
                            # 提交保存任务
                            future = executor.submit(self.save_image_worker, image, image_path)
                            
                            # 记录 future 和它应该存放结果的位置
                            original_index = (i + j) * num_images_per_prompt + k
                            future_to_index[future] = original_index

                except Exception as e:
                    self.logger.error(f"FLUX batch {i//prompts_per_batch} failed: {e}")
                    # 跳过失败的 batch
            
            # 等待所有图片保存完成，并收集结果
            for future in concurrent.futures.as_completed(future_to_index):
                index = future_to_index[future]
                try:
                    path = future.result()
                    if path:
                        generate_batch_images[index] = path
                except Exception as e:
                    self.logger.error(f"An image saving task failed: {e}")

        return [path for path in generate_batch_images if path is not None]


class QwenImage:
    def __init__(self):
        self.api_key = os.getenv("IMAGE_GEN_API_KEY")
        self.api_url = os.getenv("IMAGE_GEN_API_URL", "https://api2.aigcbest.top/v1/images/generations")
        if not self.api_key:
            raise ValueError("API key is required. Set IMAGE_GEN_API_KEY.")

    def generate(
        self,
        prompt: str,
        model: str = "qwen-image-plus",
        size: str = "1328*1328",
        negative_prompt: str = "",
        n: int = 1
    ) -> str | None:
        """
        Generate an image using Qwen-Image API.

        Args:
            prompt (str): Text description of the image.
            model (str): Model name, e.g., "qwen-image-plus".
            size (str): Image size, e.g., "1024*1024". Note: use * not x.
            negative_prompt (str): What to avoid in the image.
            n (int): Number of images to generate (only first is returned).

        Returns:
            str | None: URL of the generated image, or None if failed.
        """
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }

        payload = {
            "model": model,
            "prompt": prompt,
            "size": size,
            "negative_prompt": negative_prompt,
            "n": n,
            "prompt_extend": False
        }

        print("Sending request to DashScope...")
        try:
            response = requests.post(self.api_url, headers=headers, data=json.dumps(payload), timeout=60)
        except Exception as e:
            print(f"❌ Request error: {e}")
            return None

        if response.status_code != 200:
            print(f"❌ Request failed with status code: {response.status_code}")
            print("Response:", response.text)
            return None

        result = response.json()

        # Parse image URL from response
        try:
            if "data" in result and len(result["data"]) > 0 and "url" in result["data"][0]:
                image_url = result["data"][0]["url"]
            elif "extra" in result and "output" in result["extra"]:
                image_url = result["extra"]["output"]["results"][0]["url"]
            else:
                raise KeyError("No 'url' found in response")
            print(f"✅ Image generated! URL: {image_url}")
            return image_url
        except (KeyError, IndexError, TypeError) as e:
            print("❌ Failed to parse image URL:", e)
            print("Full response:", result)
            return None

    def generate_and_save(
        self,
        prompt: str,
        save_path: str = "generated_image.jpg",
        **kwargs
    ) -> bool:
        """
        Generate image and save to local file.
        Returns True if successful, False otherwise.
        """
        url = self.generate(prompt, **kwargs)
        if not url:
            return False
        try:
            print("Downloading image...")
            img_data = requests.get(url, timeout=30).content
            with open(save_path, "wb") as f:
                f.write(img_data)
            print(f"✅ Image saved to {save_path}")
            return True
        except Exception as e:
            print(f"❌ Failed to download/save image: {e}")
            return False