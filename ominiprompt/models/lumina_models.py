
import os
import torch
from tqdm import tqdm
import concurrent.futures
from diffusers import Lumina2Pipeline 

class Lumina2:
    def __init__(self, args, logger) ->None:
        self.logger = logger
        self.args = args
        self.num_images_per_prompt = args.num_images_per_prompt
        from models.llm_client import require_path
        self.pipe = Lumina2Pipeline.from_pretrained(
            require_path("LUMINA_MODEL_PATH"),
            torch_dtype=torch.bfloat16,
            device_map="balanced",
        )
        if getattr(args, "torch_compile", False) and hasattr(torch, "compile"):
            self.logger.info("Applying torch.compile to Lumina...")
            self.pipe.transformer = torch.compile(
                self.pipe.transformer, mode="max-autotune", fullgraph=True
            )
        
    def save_image_worker(self, image, path):
        try:
            image.save(path)
            return path
        except Exception as e:
            self.logger.error(f"failed to save image to {path}:{e}")
            return None
    

    def generate_images(self, base_path, query, response):
        image = self.pipe(response, 
          height=1024,
          width=1024,
          guidance_scale=4.0,
          num_inference_steps=50,
          cfg_trunc_ratio=0.25,
          cfg_normalization=True,
          generator=torch.Generator("cpu").manual_seed(0)).images[0]
        file_name = f"{query}.png"           
        image_path = os.path.join(base_path, file_name)
        image.save(image_path)
        return image_path
    
    def remove_trailing_dot(self, s):
        return s[:-1] if s.endswith('.') else s

    def generate_n_images(self, base_path, query, response):

        images = self.pipe(prompt=response, 
          num_images_per_prompt=self.num_images_per_prompt,
          height=1024,
          width=1024,
          guidance_scale=4.0,
          num_inference_steps=50,
          cfg_trunc_ratio=0.25,
          cfg_normalization=True,
          generator=torch.Generator("cpu").manual_seed(0)).images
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
                    generated_images = self.pipe(prompt=batch_prompts, num_images_per_prompt=num_images_per_prompt,
                      height=1024,
                      width=1024,
                      guidance_scale=4.0,
                      num_inference_steps=50,
                      cfg_trunc_ratio=0.25,
                      cfg_normalization=True,
                      generator=torch.Generator("cpu").manual_seed(0)).images 
                      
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
