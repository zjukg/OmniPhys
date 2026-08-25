import os
import json
import torch
from typing import List, Dict, Any
from PIL import Image
import logging
from datetime import datetime

from image_evaluation_1 import Image_evaluation
#from image_evaluation import Image_evaluation

def setup_logger(log_dir: str = "logs") -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"vqa_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

    logger = logging.getLogger("VQAEvaluator")
    logger.setLevel(logging.DEBUG)

    # 避免重复添加 handler
    if logger.handlers:
        logger.handlers.clear()

    # Formatter
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File handler
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger



# -----------------------------
# 工具函数
# -----------------------------
def build_multi_question_prompt(questions: List[str]) -> str:
    numbered_qs = "\n".join([f"{i+1}. {q}" for i, q in enumerate(questions)])
    return (
        "You are an expert in visual and physical reasoning. "
        "Answer the following questions about the image. "
        "For each question, respond with only 'yes' or 'no'. "
        "List your answers in the same order as the questions, separated by commas.\n\n"
        "Questions:\n"
        f"{numbered_qs}\n\n"
        "Answers:"
    )

def normalize_answer(ans: str) -> str:
    ans = ans.strip().lower()
    if ans.startswith("yes") or ans in {"y", "true", "correct"}:
        return "yes"
    if ans.startswith("no") or ans in {"n", "false", "incorrect"}:
        return "no"
    return ans

def parse_multi_answers(output: str, expected_count: int) -> List[str]:
    # 尝试提取 Answers: 之后的内容
    if "Answers:" in output:
        output = output.split("Answers:", 1)[-1]
    # 移除句号、换行等
    output = output.replace(".", "").replace("\n", "").strip()
    parts = [p.strip() for p in output.split(",")]
    # 只取前 expected_count 个
    answers = parts[:expected_count]
    # 补齐缺失
    while len(answers) < expected_count:
        answers.append("")
    return answers


# -----------------------------
# 主评估函数
# -----------------------------
def evaluate_vqa_batch(
    data: List[Dict[str, Any]],
    evaluator: Image_evaluation,
    image_dir: str,
    logger
) -> Dict[str, Any]:
    results = []
    total, correct = 0, 0
    
    logger.info("🚀 Starting batch VQA evaluation...")
    
    for idx_item, item in enumerate(data):
        query = item["query"]
        logger.info(f"Processing item {idx_item + 1}/{len(data)} | Query: {query[:60]}...")
        
        for gen in item["generated_questions"]:
            sample_id = gen["sample"]
            image_path = os.path.join(image_dir, query+'.png')

            if not os.path.exists(image_path):
                logger.warning(f"⚠️ Image not found, skipping: {image_path}")
                continue

            questions = [q["question"] for q in gen["questions"]]
            gold_answers = [q["answer"] for q in gen["questions"]]
            reasons = [q["reason"] for q in gen["questions"]]

            #try:
            prompt = build_multi_question_prompt(questions)
            raw_pred = evaluator.generate(image_path, prompt)
            print(raw_pred)
            pred_answers = parse_multi_answers(raw_pred.strip(), len(questions))
            #pred_answers = parse_multi_answers(raw_pred[0].strip(), len(questions))
            logger.debug(f"Model output for {image_path}: {raw_pred}")
            # except Exception as e:
            #     logger.error(f"❌ Failed to evaluate {image_path}: {e}")
            #     pred_answers = [""] * len(questions)

            # 逐个比对
            for i, (pred, gold, reason) in enumerate(zip(pred_answers, gold_answers, reasons)):
                is_corr = normalize_answer(pred) == normalize_answer(gold)
                if is_corr:
                    correct += 1
                total += 1

                results.append({
                    "query": query,
                    "sample_id": sample_id,
                    "image_path": image_path,
                    "question": questions[i],
                    "gold_answer": gold,
                    "predicted_answer_raw": pred,
                    "predicted_answer_normalized": normalize_answer(pred),
                    "is_correct": is_corr,
                    "reason": reason,
                    "full_model_output": raw_pred  # 便于调试
                })

                logger.info(
                    f"[Sample {sample_id}] Q{i+1} | Correct: {is_corr} | "
                    f"Gold: {gold} | Pred: {pred}"
                )

    accuracy = correct / total if total > 0 else 0.0
    logger.info(f"✅ Evaluation finished. Total: {total}, Correct: {correct}, Accuracy: {accuracy:.4f}")
    return {
        "summary": {
            "total_questions": total,
            "correct_answers": correct,
            "accuracy": round(accuracy, 4)
        },
        "details": results
    }


# -----------------------------
# 主程序
# -----------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="prompt_optimization_0827_new/dataset/phy_Benchs_1_que_ans/test.json", help="Input JSON file")
    parser.add_argument("--image_dir", type=str,help="Directory of generated images", default="prompt_optimization_0827/baselines/20250831_164754/test_SD2")
    parser.add_argument("--device", type=int, default=0, help="GPU device ID")
    parser.add_argument("--output", type=str, default="prompt_optimization_0827_new/evaluate_images/vqa_results", help="Output JSON folder")
    parser.add_argument("--method", type=str, help="type of results",default="wo_COT_one_shot_test")
    parser.add_argument("--log_dir", type=str, default="prompt_optimization_0827_new/evaluate_images/loggs", help="Directory to save logs")
    args = parser.parse_args()

    # Setup logger
    logger = setup_logger(args.log_dir)
    logger.info("Intialized VQA Batch Evaluator with logging.")

    # 加载数据
     # Load data
    try:
        with open(args.data, "r", encoding="utf-8") as f:
            raw = json.load(f)
            data_list = raw if isinstance(raw, list) else [raw]
        logger.info(f"Loaded {len(data_list)} items from {args.data}")
    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        

    # 初始化评估器
    #evaluator = Image_evaluation(device=args.device)
    evaluator = Image_evaluation()
    # 执行评估
    result = evaluate_vqa_batch(data_list, evaluator, args.image_dir, logger)


    # Save results
    try:
        with open(os.path.join(args.output, args.method+"_vqa_batch_results.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        logger.info(f"Results saved to {args.output}")
    except Exception as e:
        logger.error(f"Failed to save results: {e}")

    # Final summary
    s = result["summary"]
    logger.info("="*60)
    logger.info("🎉 FINAL EVALUATION SUMMARY")
    logger.info(f"Total Questions     : {s['total_questions']}")
    logger.info(f"Correct Answers     : {s['correct_answers']}")
    logger.info(f"Accuracy            : {s['accuracy'] * 100:.2f}%")
    logger.info(f"Log file            : {os.path.join(args.log_dir, 'vqa_eval_*.log')}")
    logger.info("="*60)