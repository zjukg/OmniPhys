import textgrad as tg
import os
from utils.logger import PromptOptimizerLogger
import csv

backward_engine = tg.get_engine(engine_name="gpt-4o-2024-11-20")
tg.set_backward_engine(backward_engine, override=True)

class PromptOptimizerCore:
    def __init__(self, model_name, starting_prompt, previous_starting_prompt,args, eval_type="code"):
        
        self.model_name = model_name
        self.dataset = args.dataset
        self.args = args
        self.logger_path = args.logger_path
        
        self.eval_type = eval_type
        self.batch_size = args.batch_size
        self.instruct_type = args.instruct_type
        self.starting_prompt = starting_prompt
        
        self.base_path = getattr(args, "base_path", ".")
        # 初始化logger
        self.logger = PromptOptimizerLogger(log_dir=self.logger_path)

        self.logger.start_json_log(
            model_name=model_name,
            starting_prompt=starting_prompt,
            dataset_name=args.dataset,
            batch_size = args.batch_size,
            training_method = "normal",
            eval_method = "ellm",
            instruct_type = args.instruct_type,
            role_description="system prompt to guide LLM to expand prompt"
        )
        
        # 系统提示变量
        self.system_prompt_var = tg.Variable(
            starting_prompt,
            requires_grad=True,
            role_description="system prompt to guide the LLM to expand prompt"  
        )

        # 设置优化模型
        optimizer_engine = tg.get_engine("gpt-4o-2024-11-20")
        self.optimizer = tg.TextualGradientDescent(
           engine=optimizer_engine,
           parameters=[self.system_prompt_var],
        )

        self.previous_prompt_var = tg.Variable(
          previous_starting_prompt,
          requires_grad=True,
          role_description="system prompt to guide the LLM to expand prompt" 
        )

        # 设置被优化模型
        self.llm_engine = tg.get_engine("gpt-4o-2024-11-20", use_json_mode=True)
        self.model = tg.BlackboxLLM(self.llm_engine, system_prompt=self.system_prompt_var)

    def _forward(self, query):
        try:
            answer = self.model(query)
            answer.set_role_description("LLM response to the prompt expansion")
            
            return answer
        
        except Exception as e:
            self.logger.warning(f"Input to model: {query}")
            self.logger.warning(f"Current system prompt: {self.system_prompt_var.value}")
            self.logger.warning(f"llm response error:{str(e)}")
            # 记录失败样本
            with open(os.path.join(self.base_path, "failed_samples.csv"), 'a') as f:
                writer = csv.writer(f)
                writer.writerow([query, self.system_prompt_var.value, str(e)])

            return None
    
    def _batch_forward(self, query):
        
        x = tg.Variable(query, requires_grad=False, role_description="query to the language model")
        response = self.model(x)
        
        return response.value, None, query