# -*- coding: utf-8 -*-
# -*- coding: utf-8 -*-
from openai import OpenAI
import os
from models.llm_client import get_openai_client
class Text_Evaluation():
    def __init__(self, model_name, output_path) -> None:
        self.client = get_openai_client()
        self.model_name = model_name
        self.output = open(os.path.join(output_path,"text_eval_error.txt"),"a+", encoding='utf-8')
    
    def call(self, message_log):
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=message_log,
            temperature=0.2,
            max_tokens=2048,
            response_format={ "type": "json_object"},
            top_p=1,
            frequency_penalty=0,
            presence_penalty=0,
            n=1
            )
        
        for choice in response.choices:
            if "text" in choice:
                return choice.text

        return response.choices[0].message.content

    def send_message(self,message_log, name=None):
        
        for i in range(5):
            try:                
                answer = self.call(message_log)
                
                return answer
            
            except Exception as error:
                
                self.output.write(message_log+'\n'+error+'\n')
        return None


    def evaluate(self, system_prompt, input):
        message_log = [ 
            {"role":"system", "content":system_prompt}
        ]
        
        message_log.append({"role":"user", "content":input})
        #message_log.append({"role":"assistant", "content":"You are a helpful assistant"})
        
        response = self.send_message(message_log)

        return response 

    