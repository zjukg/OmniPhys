
import os
import json
import logging
from datetime import datetime


class PromptOptimizerLogger:
    def __init__(self, log_dir="prompt_logs"):
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        # 初始化文本日志
        self._setup_text_logger()

        # JSON 日志文件路径
        self.json_log_path = None

    def _setup_text_logger(self):
        """初始化控制台+文本日志，文件名带日期"""
        # 生成带时间的日志文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file_name = f"training_{timestamp}.log"
        log_file_path = os.path.join(self.log_dir, log_file_name)

        # 配置 logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file_path),
                logging.StreamHandler()  # 控制台输出
            ]
        )

        self.logger = logging.getLogger(__name__)


    def start_json_log(self, model_name, starting_prompt, dataset_name, batch_size, training_method,eval_method,instruct_type,role_description):
        """创建一个新的 JSON 日志文件，并写入训练开始信息"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.json_log_path = os.path.join(self.log_dir, f"training_log_{timestamp}_{batch_size}_{training_method}_{eval_method}_{instruct_type}.json")

        entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "event": "Training Start",
            "model_name": model_name,
            "starting_prompt": starting_prompt,
            "prompt_role_desc": role_description,
            "dataset_name": dataset_name
        }

        with open(self.json_log_path, "w") as f:
            json.dump({"events": [entry]}, f, indent=4)

        self.info("Training started.")

    def log_event(self, event_type, data):
        """记录任意事件到 JSON 日志中"""
        if not self.json_log_path:
            raise RuntimeError("JSON logger not initialized. Call start_json_log() first.")

        entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "event": event_type,
            **data
        }

        try:
            with open(self.json_log_path, "r+") as f:
                content = json.load(f)
                content["events"].append(entry)
                f.seek(0)
                json.dump(content, f, indent=4)
                f.truncate()
        except Exception as e:
            self.error(f"Failed to write to JSON log: {e}")
    
    def log_prompt_update(self, updated_prompt, val_accuracy):
        gradients_serializable = (
            [str(grad.value) for grad in updated_prompt.gradients]
            if updated_prompt.gradients is not None else None
        )
        event_data = {
            "updated_prompt": str(updated_prompt.value),
            "system_prompt_gradients": gradients_serializable,
            "validation_score": str(val_accuracy)
        }
        self.log_event("System Prompt Updated", event_data)

    def log_training_end(self, system_prompt_var,previous_performance):
        event_data = {
            "system_prompt_var": system_prompt_var,
            "previous_performance":str(previous_performance)
        }
        self.log_event("Final System prompt info", event_data)

    def info(self, message):
        self.logger.info(message)

    def warning(self, message):
        self.logger.warning(message)

    def error(self, message):
        self.logger.error(message)
