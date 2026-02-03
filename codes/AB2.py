import json
from datasets import load_from_disk
from transformers import AutoTokenizer, AutoModelForCausalLM
from rouge_score import rouge_scorer
from statistics import mean

# =========================
# 配置模型路径
# =========================
modelA_path = "./DeepSeek-1.5B"        # 回答模型
# modelB_path = "./Qwen2.5-0.5B-Instruct"    # 打分/反馈模型
modelB_path = "/data/yl7622/llm2llm/trained_Bmodel_fixed/epoch_20"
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
dataset = load_from_disk("/data/yl7622/llm2llm/FairytaleQA_implicit")['test']
# dataset = load_from_disk("/data/yl7622/llm2llm/validation_answerA.json")['test']

# =========================
# ROUGE scorer
# =========================
scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

# =========================
# 主循环
# =========================
results = []

for i, sample in enumerate(dataset):
    story = sample["story_section"]
    question = sample["question"]
    reference = sample["answer1"]

    # ========== Round 1: 初始回答 ==========
    promptA1 = f"Story: {story}\nQuestion: {question}\nAnswer:"
    inputsA1 = tokenizerA(promptA1, return_tensors="pt").to(modelA.device)
    input_lenA1 = inputsA1["input_ids"].shape[1]
    outA1 = modelA.generate(**inputsA1, max_new_tokens=128)
    answerA1 = tokenizerA.decode(outA1[0][input_lenA1:], skip_special_tokens=True)

    # ========== Round 1: B反馈 ==========
    promptB1 = f"""
Story: {story}
Question: {question}
Model Answer: {answerA1}
Groundtruth Answer: {reference}

Please evaluate the answer and give detailed constructive feedback but do not show the correct answer in your feedback.
"""
    inputsB1 = tokenizerB(promptB1, return_tensors="pt").to(modelB.device)
    input_lenB1 = inputsB1["input_ids"].shape[1]
    outB1 = modelB.generate(**inputsB1, max_new_tokens=128)
    feedbackB1 = tokenizerB.decode(outB1[0][input_lenB1:], skip_special_tokens=True)
    # print("1:",feedbackB1)
    # ========== Round 2: A改进 ==========
    promptA2 = f"""
Story: {story}
Question: {question}
Previous Answer: {answerA1}
Feedback: {feedbackB1}

Now revise your answer based on the feedback.
Improved Answer:
"""
    inputsA2 = tokenizerA(promptA2, return_tensors="pt").to(modelA.device)
    input_lenA2 = inputsA2["input_ids"].shape[1]
    outA2 = modelA.generate(**inputsA2, max_new_tokens=128)
    answerA2 = tokenizerA.decode(outA2[0][input_lenA2:], skip_special_tokens=True)

    # ========== Round 2: B反馈 ==========
    promptB2 = f"""
Story: {story}
Question: {question}
Previous Answer: {answerA2}
Groundtruth Answer: {reference}

Please evaluate the answer and give detailed constructive feedback but do not show the correct answer in your feedback.
"""
    inputsB2 = tokenizerB(promptB2, return_tensors="pt").to(modelB.device)
    input_lenB2 = inputsB2["input_ids"].shape[1]
    outB2 = modelB.generate(**inputsB2, max_new_tokens=128)
    feedbackB2 = tokenizerB.decode(outB2[0][input_lenB2:], skip_special_tokens=True)
    # print("2:",feedbackB2)

    # ========== Round 3: A最终改进 ==========
    promptA3 = f"""
Story: {story}
Question: {question}
Previous Answer: {answerA2}
Feedback Round: {feedbackB2}

Now revise your answer based on the feedback.
Improved Answer:
"""
    inputsA3 = tokenizerA(promptA3, return_tensors="pt").to(modelA.device)
    input_lenA3 = inputsA3["input_ids"].shape[1]
    outA3 = modelA.generate(**inputsA3, max_new_tokens=128)
    answerA3 = tokenizerA.decode(outA3[0][input_lenA3:], skip_special_tokens=True)

    # ========== Round 3: B最终打分 ==========
    promptB3 = f"""
Story: {story}
Question: {question}
Final Model Answer: {answerA3}
Groundtruth Answer: {reference}

Judge the Model answer according to groundtruth answer. Output a number from 1-10 only:
"""
    inputsB3 = tokenizerB(promptB3, return_tensors="pt").to(modelB.device)
    input_lenB3 = inputsB3["input_ids"].shape[1]
    outB3 = modelB.generate(**inputsB3, max_new_tokens=64)
    final_scoreB = tokenizerB.decode(outB3[0][input_lenB3:], skip_special_tokens=True)
    # print("3:",final_scoreB)

    # ========== 计算 ROUGE ==========
    scores = scorer.score(reference, answerA3)
    rouge1 = scores['rouge1'].fmeasure
    rouge2 = scores['rouge2'].fmeasure
    rougeL = scores['rougeL'].fmeasure

    results.append({
        "story": story,
        "question": question,
        "reference": reference,
        "answerA1": answerA1,
        "feedbackB1": feedbackB1,
        "answerA2": answerA2,
        "feedbackB2": feedbackB2,
        "answerA3": answerA3,
        "final_scoreB": final_scoreB,
        "rouge1": rouge1,
        "rouge2": rouge2,
        "rougeL": rougeL
    })

    # print(results)
    # exit()

    # print(f"[{i}] ✅ Finished 3-round interaction | ROUGE-L: {rougeL:.4f} | Final Score(B): {final_scoreB}")

# =========================
# 保存结果
# =========================
with open("baseline_3round_results_trainedB.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

# =========================
# 平均ROUGE
# =========================
avg_rouge1 = mean(r["rouge1"] for r in results)
avg_rouge2 = mean(r["rouge2"] for r in results)
avg_rougeL = mean(r["rougeL"] for r in results)

print("\n=== Final Evaluation (3 rounds) ===")
print(f"Average ROUGE-1: {avg_rouge1:.4f}")
print(f"Average ROUGE-2: {avg_rouge2:.4f}")
print(f"Average ROUGE-L: {avg_rougeL:.4f}")
print("========================")
