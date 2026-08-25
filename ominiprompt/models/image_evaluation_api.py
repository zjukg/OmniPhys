# -*- coding: utf-8 -*-
# -*- coding: utf-8 -*-
from openai import OpenAI
import base64
import os
from models.llm_client import get_openai_client
def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

class Image_Evaluation():
    def __init__(self, model_name) -> None:
        
        self.client = get_openai_client()
        self.model_name = model_name
    
    def call(self, message_log):
        # ✅ 修复1: 使用正确的 API 调用方式
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=message_log
        )
        return response.choices[0].message.content

    def send_message(self,message_log, name=None):
        
        for i in range(5):
            try:                
                answer = self.call(message_log)
                
                return answer
            
            except Exception as error:
                print(error)
               
        return None

    def evaluate(self, prompt, image_path):
        if not os.path.exists(image_path):            
            raise FileNotFoundError(f"Image not found: {image_path}")        
        
        message_log = [ 
            { 
            "role": "user", 
            "content":[
                {"type":"text", "text": prompt},
                {"type":"image_url", "image_url": f"data:image/jpeg;base64,{encode_image(image_path)}"}
            ] 
        }
        
        ]

        response = self.send_message(message_log)
        return response 
    
