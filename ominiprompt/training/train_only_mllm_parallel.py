import textgrad as tg
import random
import os
from config.instructions import  Image_instructions
import copy
from training.evaluation import Evaluator
from models.backbones import build_image_generator
from utils.helpers import  normalize_answer, remove_trailing_dot, plot_validation_curve, extract_expand_text
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict
from typing import List, Union
import csv
import json
from datetime import datetime
import numpy as np

class Trainer:
    def __init__(self, optimizer_core, logger, Image_analysis, args):
        self.optimizer_core = optimizer_core
        self.logger = logger
        self.evaler = Evaluator(self.logger, args)
        self.args = args
        self.validation_scores = []
        self.validation_steps = []
        
        self.Image_analyst = Image_analysis
        self.Diffusion_M = build_image_generator(args, logger)

        # self.best_val_mean = 0.235
        # self.best_val_std = 0.335
        
        self.best_val_mean = 0.256
        self.best_val_std = 0.343
        self.patience = args.patience
        self.rollback_threshold = args.rollback_threshold
        self.total_no_improve = 1
        self.cycle_steps = 1

        self.save_training_base_path = os.path.join(self.args.base_path, "training_progress")
        self.save_training_image_path = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.logger_path = args.logger_path
        


    
    def initial_eval_data(self, val_loader):

        # <--- START: 新增的初始评估代码块 --->
        self.logger.info("="*50)
        self.logger.info("Performing initial validation to establish a baseline score...")
        # 1. 为初始评估创建一个专用目录
        initial_eval_path = os.path.join(self.save_training_base_path, self.save_training_image_path, "initial_validation")
        os.makedirs(initial_eval_path, exist_ok=True)
        # 2. 使用初始 prompt 在验证集上运行评估
        # self.eval 会返回一个包含 'phy_golden' 的字典
        
        initial_metrics = self.eval(initial_eval_path, val_loader, "valid")
        self.logger.info(f"Initial baseline score:{initial_metrics}")
        # 3. 设置初始性能分数作为基准
        self.best_val_mean = initial_metrics['phy_golden']
        self.best_val_std = initial_metrics['phy_std']

        # 4. 保存初始的 prompt 作为第一个 "最佳" prompt
        self.logger.info(f"Initial baseline score ('phy_golden') set to: {self.best_val_mean}")
        self.logger.info(f"Initial prompt saved as the first best prompt.")
        self.logger.info("="*50)
        # <--- END: 新增的初始评估代码块 --->
    
    def evaluate_task(self, task): 
        
        _,img_path, _, _, prompt, _ = task
        try:
            response = self.Image_analyst.evaluate(prompt, img_path)
            return response, img_path, prompt
        except Exception as e:
            self.logger.error(f"Error evaluating {task}: {e}")
            return "ERROR", "error", "error"

    
    def new_train(self, train_data, val_loader, test_loader=None):
        
        
        self.optimizer_core.optimizer.zero_grad()
        
        #self.initial_eval_data(val_loader)

        epochs = 5
        self.logger.info("Training started.")
        
        
        train_num = 0
        losses = []
        step = 0
        stop_sign = 0  
        
        for epoch in range(epochs):
            self.logger.info(f"starting epoch {epoch+1}")
            save_train_data = os.path.join(self.save_training_base_path, self.save_training_image_path, "train_SD"+str(epoch))
            os.makedirs(save_train_data, exist_ok=True)
        
            for data in train_data:
                
                self.logger.info(f"Epoch:{epoch + 1}")
                batch_x = data['query']
                questions = data["generated_questions"]
 
                query = tg.Variable(batch_x, requires_grad=False, role_description="query to the language model")
                response = self.optimizer_core._forward(query)
                if response is None:
                    continue
                #cleaned_response = fix_invalid_escapes(response.value)
                try:
                    #data = json.loads(response.value)
                    des_prompt = extract_expand_text(response.value)
                    self.logger.info(f"LLM's response:{des_prompt}")
                    self.logger.info(f"training system_prompt:{self.optimizer_core.system_prompt_var.value}")
                
                except json.JSONDecodeError as e:
                    self.logger.info(f"[ERROR] Still invalid after fix: {e}")
                    self.logger.info(f"Cleaned response: {repr(response.value)}")
                    continue
                
                image_path_list = self.Diffusion_M.generate_n_images(save_train_data, batch_x, des_prompt)
                g_question, g_state_des, gold_answers, g_state_answers, reason_pairs = self.get_reason_questions(questions)

                each_phy_score = []
                each_res_ques_score = []
                each_res_des_score = []
                zero_image_path = []
                
                for i, image_path in enumerate(image_path_list):
                    res_ques_ans, res_des_ans = self.get_phy_score(g_question, g_state_des, gold_answers, g_state_answers, image_path, "training")
                    each_res_ques_score.append(res_ques_ans)
                    each_res_des_score.append(res_des_ans)
                    if res_ques_ans and res_des_ans:
                        each_phy_score.append(1)
                    else:
                        each_phy_score.append(0)
                        zero_image_path.append(image_path)
                
                if len(zero_image_path) == 0:
                    continue
               
                #这里的image_path的筛选步骤缺少
                select_image_path = random.sample(zero_image_path, 1)

                ELLM_instruct = Image_instructions(self.args.instruct_type)
                ELLM_response_text = self.get_evaluate_image(ELLM_instruct, reason_pairs, select_image_path[0])
                self.logger.info(f"ELLM's response:{ELLM_response_text}")

                eval_output_variable = self.evaler.new_only_ELLM_eval(response, ELLM_response_text)
            
                self.logger.info(f"eval_output_variable:{eval_output_variable}")
                
                losses.append(eval_output_variable)

                train_num +=1
                
                if train_num == self.args.batch_size:
                    step += 1
                    if step < 11:
                        self.optimizer_core.optimizer.zero_grad()
                        train_num = 0
                        continue
                    
                    #if step > 10:
                    total_loss = tg.sum(losses)
                    total_loss.backward()
                    self.optimizer_core.optimizer.step()
                    losses = []
                    
                    train_num = 0
                    

                    self.logger.info("Evaluate begining.............")
                    self.logger.info(f"step:{step},evaluation system_prompt:{self.optimizer_core.system_prompt_var.value}")

                    self.get_one_evaluated(val_loader, test_loader, epoch, step)
                    self.optimizer_core.optimizer.zero_grad()

                    
                if self.total_no_improve > self.patience:
                    self.logger.warning(f"Stopping early at Epoch {epoch + 1}, step {step} due to no improvement for {self.args.patience} consecutive steps.")
                    stop_sign = 1
                    break
            
            
            if stop_sign:
                break
        
        save_images_path = os.path.join(self.optimizer_core.base_path, "v_score_imgs")
        plot_validation_curve(self.validation_steps, self.validation_scores, save_images_path, f"{self.args.batch_size}_{self.args.instruct_type}")

        return self.optimizer_core.system_prompt_var.value


 
    def get_one_evaluated(self, val_loader, test_loader, epoch, step):

        self.logger.info("Evaluate beginning..............")
        save_evaluate_data = os.path.join(self.save_training_base_path, self.save_training_image_path, "eval_SD_"+str(self.args.batch_size),str(epoch+1),f"step_{step+1}")

        os.makedirs(save_evaluate_data, exist_ok=True)
        
        val_metrics = self._run_validation_uncertainty_with_periodic_rollback(save_evaluate_data, val_loader, test_loader)
        
        # 保存验证结果
        self.validation_scores.append(val_metrics['phy_golden'])
        
        self.validation_steps.append(step)

        # 日志记录
        self.logger.log_event("Validation Score", {
            "step": step,
            "validation_score": str(val_metrics)
        })

        # ✅ 新增：早停逻辑 —— 连续两次 phy_golden == 0.0 则退出
        if len(self.validation_scores) >= 2:
            if self.validation_scores[-1] == 0.0 and self.validation_scores[-2] == 0.0:
                self.logger.error(
                    "Early stopping triggered: phy_golden score is 0.0 for two consecutive validations. "
                    "This likely indicates a critical failure in LLM."
                )
                # 可选：保存最终状态
                # self.save_checkpoint(...)
                
                # 终止程序
                import sys
                sys.exit(1)  # 或 raise SystemExit()

    
    def _run_validation_uncertainty_with_periodic_rollback(self, base_path, val_loader, test_loader):
       
        val_metrics = self.eval(base_path, val_loader, "valid")
        current_mean = val_metrics['phy_golden']
        current_std = val_metrics['phy_std']

        #=======不确定性校准判断=========
        has_potential = (current_mean > self.best_val_mean) or ((current_mean + current_std) > self.best_val_mean)
        
        #情况1:真正创新高
        if current_mean > self.best_val_mean:
            self.best_val_mean = current_mean
            self.best_val_std = current_std
            self.optimizer_core.previous_prompt_var = copy.deepcopy(self.optimizer_core.system_prompt_var)

            self.logger.info(f"🌟 New best! {current_mean:.4f} ± {current_std:.4f}")
            self.logger.log_prompt_update(self.optimizer_core.system_prompt_var, val_metrics)  # Log prompt update here

            # 重置所有计数器
            self.total_no_improve = 0
            self.cycle_steps = 0

            # test_path = os.path.join(base_path, "test_on_new_best")
            # os.makedirs(test_path, exist_ok=True)
            # test_metrics = self.eval(test_path, test_loader, "process_test")
            # self.logger.info(f"🧪 Test: {test_metrics}")

        ###未创新高，但是有潜力
        elif has_potential:
            self.logger.info(f"🔍 Has potential! {current_mean:.4f}±{current_std:.4f} vs best {self.best_val_mean:.4f}")
            # 重置周期计数器（再给 rollback_window 次机会）
            self.cycle_steps +=1
            # 注意：total_no_improve 仍 +1（因为没真正提升）
            self.total_no_improve += 1
        #没有潜力
        else:
            self.total_no_improve += 1
            self.cycle_steps += 1

        
        # === 周期性回滚（仅在无潜力且 cycle_steps 达阈值时触发）===
        if self.cycle_steps >= self.rollback_threshold:
            self.optimizer_core.system_prompt_var.set_value(
                self.optimizer_core.previous_prompt_var.value
            )
            self.logger.warning(
                f"🔄 Rollback! Cycle: {self.cycle_steps}, Total: {self.total_no_improve}. "
                f"Reset to best ({self.best_val_mean:.4f} ± {self.best_val_std:.4f})"
            )
            self.cycle_steps = 0  # 重置周期
        # ========================================================

        self.logger.info(
            f"📈 Val | Current: {current_mean:.4f}±{current_std:.4f} | Best: {self.best_val_mean:.4f} | "
            f"Cycle: {self.cycle_steps} | Total no-improve: {self.total_no_improve}"
        )


        return val_metrics

    def get_que_des_answer(self, reasons, questions, img_path, mode=None):
        reason_answer_1 = []
        question_answer_1 = [] 
        
        for reas, qu_1 in zip(reasons, questions):
            rea_prompt = f"Does the physical state of the object in the image match the following textual description? \t{reas}\tAnswer with 'Yes' or 'No', followed by a brief reason"
            #que_prompt = f"You are an expert in physics education. Carefully analyze the image and answer my question. and Answer with 'Yes' or 'No', followed by a brief reason\t{qu_1}"
            que_prompt = f"Look at the image carefully. Based ONLY on what you see in this specific image, answer the following question:\n\n {qu_1}\n\n Respond with 'Yes' or 'No', followed by a short explanation that refers only to visual elements in the image."

            rea_response = self.Image_analyst.evaluate(rea_prompt, img_path)
            reason_answer_1.append(rea_response)

            que_response = self.Image_analyst.evaluate(que_prompt, img_path)
            question_answer_1.append(que_response)

        self.logger.info(f"reason_response: {reason_answer_1}, que_response:{question_answer_1}")

        return reason_answer_1, question_answer_1
    

    def compare_pred_gold(self, pred_ans, gold_ans):
        
        for i, (pred, gold) in enumerate(zip(pred_ans, gold_ans)):
            is_corr = normalize_answer(pred) == normalize_answer(gold)
            if not is_corr:
                return 0

        return 1
    
    def get_reason_questions(self, image_question):
        questions = []
        ques_answers = []
        phy_des = []
        phy_des_answers = []
        reason_pairs = []

        for gen in image_question:
            questions.append(gen["question"]) 
            ques_answers.append(gen["answer"])
            aa = gen["physical_state_description"]
            phy_des.append(aa)
            phy_des_answers.append("yes")
            reason_pairs.append(f"phy_des:{aa}\n")

        return questions, phy_des, ques_answers, phy_des_answers, reason_pairs

    def get_parallel_eval(self, base_path, deal_model, eval_tasks):

         # Use ThreadPool to evaluate all prompts
        max_workers = min(self.args.num_workers, len(eval_tasks))  # Avoid over-provisioning

        # 声明 responses 可以是 str（API 响应）或 "ERROR"（错误标记）
        responses: List[Union[str, None]] = [None] * len(eval_tasks)
        results_file = f"{base_path}/incremental_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_idx = {executor.submit(deal_model, task): i for i, task in enumerate(eval_tasks)}
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    result, img_path, prompt = future.result()  # 获取 response + prompt
                    
                    # 保存到 responses 列表（用于后续处理）
                    responses[idx] = result
                    
                    # ✅ 立即增量保存：写入 JSONL 文件（一行一个记录）
                    record = {
                        "task_index": idx,
                        "img_path": img_path, 
                        "prompt": prompt,
                        "response": result,
                        "timestamp": datetime.now().isoformat()
                    }
                    with open(results_file, "a", encoding="utf-8") as f:
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    
                    self.logger.info(f"Task {idx} success, prompt: {repr(prompt)}, response: {repr(result)}")
                    
                except Exception as e:
                    self.logger.error(f"Future execution error: {e}")
                    responses[idx] = "ERROR"
                    # 可选：也保存错误记录
                    error_record = {
                        "task_index": idx,
                        "prompt": prompt,  # 从原始任务中取 prompt
                        "response": "ERROR",
                        "error": str(e),
                        "timestamp": datetime.now().isoformat()
                    }
                    with open(results_file, "a", encoding="utf-8") as f:
                        f.write(json.dumps(error_record, ensure_ascii=False) + "\n")

        return responses



    
    def get_phy_score(self, questions, reasons, gold_answers, reason_answers,image_path, mode=None):
        
        raw_des_outputs, raw_ques_outputs = self.get_que_des_answer(reasons, questions, image_path, mode)
         
        res_ques_ans = self.compare_pred_gold(raw_ques_outputs, gold_answers)
        raw_des_ans = self.compare_pred_gold(raw_des_outputs, reason_answers)
        
        self.logger.info(f"answers--------questions:{res_ques_ans}----------description:{raw_des_ans}")

        return res_ques_ans, raw_des_ans
       
    def get_evaluate_image(self, ELLM_instruct, reason_pairs, image_path):
        des_prompts = "\n\n".join(reason_pairs)
        ELLM_instructs = ELLM_instruct+'\n'+des_prompts
        
        self.logger.info(f"ELLM_instruct:{ELLM_instructs}")
        ELLM_eval_output = self.Image_analyst.evaluate(ELLM_instructs, image_path)   
        
        return ELLM_eval_output
    
    def eval(self, base_path, test_data, mode, epoch=None):
        #test_data = random.sample(test_data, 2)

        if mode=='test':
            base_path = os.path.join(self.save_training_base_path, self.save_training_image_path, "test_SD"+str(self.args.batch_size),str(epoch))
            os.makedirs(base_path, exist_ok=True)
        
        csv_file_path = os.path.join(base_path, mode+"_score.csv")
        sample_info_path = os.path.join(base_path, mode+"_info.json")

        #并发调用llm处理query
        # --- Step 1: 提取 queries ---
        queries = [data['query'] for data in test_data]
        all_data_questions= [data['generated_questions'] for data in test_data]
        
        if not queries:
            self.logger.error("No test data!")
            return {}

        # --- Step 2: 并发 GPT 调用 ---
        self.logger.info(f"Concurrent GPT inference for {len(queries)} queries...")
        
        llm_responses = self.get_parallel_eval(base_path, self.optimizer_core._batch_forward, queries)
        

        # --- Step 3: 解析有效 prompts ---
        valid_pairs = self.parser_llm_responses(queries, llm_responses, all_data_questions)
        
        if len(valid_pairs)==0:
            self.logger.warning("No valid LLM responses. Skipping image generation and evaluation.")
            
            # 返回默认分数（全 0）
            return {
                'phy_golden': 0.0,
                'phy_std': 0.0,
                'ques_score': 0.0,
                'reason_score': 0.0
            }
        # --- Step 4: 分批次 FLUX 生成并且保存（融合你的优秀实践）---

        all_image_paths = self.Diffusion_M.generate_batch_images(base_path, valid_pairs)
            
        # --- Step 6: 构建 eval_tasks（使用你原有的 questions_data）---
        eval_tasks, sample_info = self.get_eval_task(valid_pairs, all_image_paths)

            
        # --- Step 7: 保存元数据 & 并行评估 ---

        with open(sample_info_path, "w", encoding="utf-8") as f:
            json.dump(sample_info, f, ensure_ascii=False, indent=2)
        
        self.logger.info(f"sample infomation saved to {sample_info_path}")
        
        self.logger.info(f"Starting parallel evaluation of {len(eval_tasks)} tasks...")

        
        responses = self.get_parallel_eval(base_path, self.evaluate_task, eval_tasks)
        
        sample_results = self.aggregate_results(eval_tasks, responses)

        all_loss = self.compute_and_save_results(csv_file_path, sample_info, sample_results, mode)

        return all_loss

    
    
    def parser_llm_responses(self, queries, llm_responses, all_data_questions):
        
        valid_pairs = []
        for i, (query, resp) in enumerate(zip(queries, llm_responses)):
            if resp=="ERROR":
                continue
            try:
                #cleaned = fix_invalid_escapes(resp)
                #data = json.loads(resp)
                prompt = extract_expand_text(resp)
                valid_pairs.append({
                    'query': query,
                    'prompt': prompt,
                    'questions_data': all_data_questions[i]
                })
            except Exception as e:
                self.logger.error(f"Parsing failed for '{query}': {e}")
                continue

        if not valid_pairs:
            self.logger.error("No valid prompts!")
            return {}
        
        return valid_pairs

        
    
    def get_eval_task(self, valid_pairs, all_image_paths):
        eval_tasks = []
        sample_info = {}
        sample_id_counter = 0
        
        num_images_per_prompt = self.args.num_images_per_prompt # 从 args 获取每个 prompt 的图片数

        for i, pair in enumerate(valid_pairs):
            # --- 核心修改：手动切分 all_image_paths ---
            start_idx = i * num_images_per_prompt
            end_idx = start_idx + num_images_per_prompt
            # prompt_image_paths 是一个包含 N 张图片路径的列表
            prompt_image_paths = all_image_paths[start_idx:end_idx] 
            
            # 如果这个 prompt 的所有图片都生成失败了 (比如 all_image_paths 返回了 None)
            # 我们需要过滤掉 None 值
            valid_prompt_image_paths = [p for p in prompt_image_paths if p is not None]
            if not valid_prompt_image_paths:
                self.logger.warning(f"No valid images generated for query: {pair['query']}. Skipping.")
                continue
            # ----------------------------------------------

            query = pair['query']
            llm_response = pair['prompt']
            questions_data = pair['questions_data']
            
            try:
                g_question, g_state_des, gold_answers, g_state_answers, _ = self.get_reason_questions(questions_data)
            except Exception as e:
                self.logger.error(f"Question parsing failed for {query}: {e}")
                continue

            sample_id = str(sample_id_counter)
            sample_info[sample_id] = {
                'query': query,
                'response': llm_response,
                'g_question': g_question,
                'g_state_des': g_state_des,
                'gold_answers': gold_answers,
                'g_state_answers': g_state_answers,
                'image_paths': valid_prompt_image_paths, # 使用过滤后的有效路径
                'num_images': len(valid_prompt_image_paths),
            }
            sample_id_counter += 1

            # 现在这里的循环是正确的
            for img_path in valid_prompt_image_paths:
                for q, gold in zip(g_question, gold_answers):
                    #prompt = f"You are an expert in physics education. Carefully analyze the image and answer my question. and Answer with 'Yes' or 'No', followed by a brief reason\t{q}"
                    prompt = f"Look at the image carefully. Based ONLY on what you see in this specific image, answer the following question:\n\n {q}\n\n Respond with 'Yes' or 'No', followed by a short explanation that refers only to visual elements in the image."
                    eval_tasks.append((sample_id, img_path, 'ques', 0, prompt, gold))
                for r, gold_r in zip(g_state_des, g_state_answers):
                    prompt = f"Does the physical state of the object in the image match the following textual description? \t{r}\tAnswer with 'Yes' or 'No', followed by a brief reason"
                    eval_tasks.append((sample_id, img_path, 'desc', 0, prompt, gold_r))
        
        return eval_tasks, sample_info

        
    def aggregate_results(self, eval_tasks, model_responses):
        
        sample_results = defaultdict(lambda: defaultdict(lambda: {'ques': [], 'desc': []}))

        for (sample_id, img_path, ptype, item_idx, _, gold), resp in zip(eval_tasks, model_responses):
            # Find img_idx from img_path (since we know the naming pattern)
            # e.g., "query_0.png" -> img_idx = 0
            base_name = os.path.basename(img_path)
            if '_' in base_name and base_name.endswith('.png'):
                try:
                    img_idx = int(base_name.rsplit('_', 1)[-1].replace('.png', ''))
                except Exception as e:
                    self.logger.info(f"[ERROR] parsing img_idx from {base_name}: {e}")
                    img_idx = 0
            else:
                img_idx = 0

            sample_results[sample_id][img_idx][ptype].append((resp, gold))
        
        return sample_results

    
    def compute_and_save_results(self, csv_file_path, sample_info, sample_results, mode):
        # ====== COMPUTE SCORES & WRITE CSV ======
        phy_scores_all = []
        ques_scores_all = []
        reason_scores_all = []
        all_loss = {}
        file_exists = os.path.isfile(csv_file_path)

        with open(csv_file_path, mode='a', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            if not file_exists:
                writer.writerow(["query", "each_que_score", "each_des_score", "each_phy_score"])
                file.flush()

            for sample_id, info in sample_info.items():
                query = info['query']
                num_images = info['num_images']
                each_res_ques_score = []
                each_res_des_score = []
                each_phy_score = []

                for img_idx in range(num_images):
                    # Get responses for this image
                    img_data = sample_results[sample_id][img_idx]
                    ques_resps = [r for r, _ in img_data['ques']]
                    ques_golds = [g for _, g in img_data['ques']]
                    desc_resps = [r for r, _ in img_data['desc']]
                    desc_golds = [g for _, g in img_data['desc']]

                    # Compare
                    ques_score = self.compare_pred_gold(ques_resps, ques_golds)
                    desc_score = self.compare_pred_gold(desc_resps, desc_golds)

                    each_res_ques_score.append(ques_score)
                    each_res_des_score.append(desc_score)
                    each_phy_score.append(1 if (ques_score and desc_score) else 0)


                  # Aggregate
                phy_score = sum(each_phy_score) / len(each_phy_score) if each_phy_score else 0
                ques_score_avg = sum(each_res_ques_score) / len(each_res_ques_score) if each_res_ques_score else 0
                reason_score_avg = sum(each_res_des_score) / len(each_res_des_score) if each_res_des_score else 0

                phy_scores_all.append(phy_score)
                ques_scores_all.append(ques_score_avg)
                reason_scores_all.append(reason_score_avg)

                # Write to CSV
                writer.writerow([query, each_res_ques_score, each_res_des_score, each_phy_score])
                file.flush()

    
                    
                
        #all_loss['phy_golden'] = sum(phy_scores_all) / len(phy_scores_all) if phy_scores_all else 0
        all_loss['phy_golden'] = np.mean(phy_scores_all) if phy_scores_all else 0
        all_loss['phy_std'] = float(np.std(phy_scores_all)) if len(phy_scores_all) > 1 else 0.0
        all_loss['ques_score'] = sum(ques_scores_all) / len(ques_scores_all) if ques_scores_all else 0
        all_loss['reason_score'] = sum(reason_scores_all) / len(reason_scores_all) if reason_scores_all else 0

        self.logger.info(f"FINISHED ON {mode}! loss---{all_loss}")

        return all_loss


        


