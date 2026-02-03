import json
from datasets import load_from_disk
from transformers import AutoTokenizer, AutoModelForCausalLM
from rouge_score import rouge_scorer
from statistics import mean

# =========================
# 配置模型路径
# =========================
modelA_path = "./DeepSeek-1.5B"        # 回答模型
modelB_path = "./Qwen2.5-0.5B-Instruct"    # 打分/反馈模型

# =========================
# 加载 tokenizer + 模型
# =========================
tokenizerA = AutoTokenizer.from_pretrained(modelA_path)
modelA = AutoModelForCausalLM.from_pretrained(modelA_path, device_map="auto")

tokenizerB = AutoTokenizer.from_pretrained(modelB_path)
modelB = AutoModelForCausalLM.from_pretrained(modelB_path, device_map="auto")

# =========================
# 加载本地测试集
# =========================
dataset = load_from_disk("/data/yl7622/llm2llm/FairytaleQA_implicit")['validation']

# =========================
# ROUGE scorer
# =========================
scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

# =========================
# 生成回答 + 打分 + 记录结果
# =========================
results = []

for i, sample in enumerate(dataset):
    story = sample["story_section"]
    question = sample["question"]
    reference = sample["answer1"]

    # ---------- A生成回答 ----------
    promptA = f"Story: {story}\nQuestion: {question}\nAnswer:"
    inputs = tokenizerA(promptA, return_tensors="pt").to(modelA.device)
    output_ids = modelA.generate(**inputs, max_new_tokens=128)
    input_length = inputs["input_ids"].shape[1]
    gen_ids = output_ids[0][input_length:]
    answerA = tokenizerA.decode(gen_ids, skip_special_tokens=True)

    # ---------- B打分 / 反馈（可选） ----------
#     promptB = f"""
# Story: {story}
# Question: {question}
# Model Answer: {answerA}
# Groundtruth Answer: {reference}

# Judge the Model answer according to groundtruth answer. Output a number from 1-10 only:
# """
#     inputsB = tokenizerB(promptB, return_tensors="pt").to(modelB.device)
#     input_lengthB = inputsB["input_ids"].shape[1]

#     output_idsB = modelB.generate(**inputsB, max_new_tokens=128)
#     gen_idsB = output_idsB[0][input_lengthB:]

#     feedbackB = tokenizerB.decode(gen_idsB, skip_special_tokens=True)

#     # ---------- 计算ROUGE ----------
#     scores = scorer.score(reference, answerA)
#     rouge1 = scores['rouge1'].fmeasure
#     rouge2 = scores['rouge2'].fmeasure
#     rougeL = scores['rougeL'].fmeasure

    # ---------- 保存结果 ----------
    results.append({
        "story": story,
        "question": question,
        "reference": reference,
        "answerA": answerA,
        # "feedbackB": feedbackB,
        # "rouge1": rouge1,
        # "rouge2": rouge2,
        # "rougeL": rougeL
    })


# =========================
# 保存到 JSON 文件
# =========================
with open("validation_answerA.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("✅ Baseline 测试完成，结果已保存到 validation_answerA.json")


avg_rouge1 = mean(r["rouge1"] for r in results)
avg_rouge2 = mean(r["rouge2"] for r in results)
avg_rougeL = mean(r["rougeL"] for r in results)

print(f"Average ROUGE-1: {avg_rouge1:.4f}")
print(f"Average ROUGE-2: {avg_rouge2:.4f}")
print(f"Average ROUGE-L: {avg_rougeL:.4f}")
