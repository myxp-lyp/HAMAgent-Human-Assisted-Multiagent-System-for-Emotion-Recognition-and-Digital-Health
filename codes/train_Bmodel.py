import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import get_linear_schedule_with_warmup
from torch.optim import AdamW
import os

# =========================
# 配置
# =========================
MODEL_PATH = "./Qwen2.5-0.5B-Instruct"
TRAIN_FILE = "/data/yl7622/llm2llm/validation_mark_human.json"
OUTPUT_DIR = "/data/yl7622/llm2llm/trained_Bmodel_fixed"
BATCH_SIZE = 4
LEARNING_RATE = 2e-5
EPOCHS = 20
MAX_LENGTH = 1024
GRADIENT_ACCUMULATION_STEPS = 4
USE_CHATML = False  # True: ChatML格式, False:纯文本格式

# =========================
# 数据集
# =========================
class FeedbackDataset(Dataset):
    def __init__(self, data_file, tokenizer, max_length, use_chatml=False):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.use_chatml = use_chatml
        
        with open(data_file, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        if not isinstance(self.data, list):
            self.data = [self.data]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]

        # 构造 prompt
        if self.use_chatml:
            prompt = f"<|im_start|>user\nStory: {sample['story']}\nQuestion: {sample['question']}\nModel Answer: {sample['answerA']}\nGroundtruth Answer: {sample['reference']}\nPlease evaluate the answer and give detailed constructive feedback but do not show the correct answer in your feedback.\n<|im_end|>\n<|im_start|>assistant\n"
            target = prompt + sample['feedback'] + "<|im_end|>"
        else:
            prompt = f"Story: {sample['story']}\nQuestion: {sample['question']}\nModel Answer: {sample['answerA']}\nGroundtruth Answer: {sample['reference']}\nPlease evaluate the answer and give detailed constructive feedback but do not show the correct answer in your feedback:\n"
            target = prompt + sample['feedback']

        # 使用相同 tokenizer 对 prompt 和 target 编码
        prompt_ids = self.tokenizer(prompt, truncation=True, max_length=self.max_length, add_special_tokens=False)["input_ids"]
        encoding = self.tokenizer(target, truncation=True, max_length=self.max_length, padding="max_length", return_tensors="pt", add_special_tokens=False)

        labels = encoding["input_ids"].clone()
        # 只计算 feedback 部分的 loss
        if len(prompt_ids) < self.max_length:
            labels[0, :len(prompt_ids)] = -100

        return {
            "input_ids": encoding["input_ids"][0],
            "attention_mask": encoding["attention_mask"][0],
            "labels": labels[0],
        }

# =========================
# 初始化模型和 tokenizer
# =========================
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, trust_remote_code=True)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = model.config.eos_token_id

# =========================
# 数据加载器
# =========================
train_dataset = FeedbackDataset(TRAIN_FILE, tokenizer, MAX_LENGTH, use_chatml=USE_CHATML)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
total_steps = len(train_loader) * EPOCHS // GRADIENT_ACCUMULATION_STEPS
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# 训练循环
# =========================
print(f"开始训练，设备: {device}, 数据量: {len(train_dataset)}, 批大小: {BATCH_SIZE}, 总轮次: {EPOCHS}")

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0
    total_samples = 0

    for step, batch in enumerate(train_loader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss

        if GRADIENT_ACCUMULATION_STEPS > 1:
            loss = loss / GRADIENT_ACCUMULATION_STEPS
        loss.backward()

        if (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0 or (step + 1) == len(train_loader):
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item() * input_ids.size(0)
        total_samples += input_ids.size(0)

        if (step + 1) % 4 == 0:
            avg_loss = total_loss / total_samples
            print(f"Epoch {epoch+1}/{EPOCHS} | Step {step+1}/{len(train_loader)} | Loss: {avg_loss:.4f}")

    avg_epoch_loss = total_loss / total_samples
    print(f"\nEpoch {epoch+1} 完成 | 平均损失: {avg_epoch_loss:.4f}\n")

    model.save_pretrained(f"{OUTPUT_DIR}/epoch_{epoch+1}")
    tokenizer.save_pretrained(f"{OUTPUT_DIR}/epoch_{epoch+1}")

# 保存最终模型
model.save_pretrained(f"{OUTPUT_DIR}/final_model")
tokenizer.save_pretrained(f"{OUTPUT_DIR}/final_model")
print(f"✅ 训练完成！最终模型已保存到 {OUTPUT_DIR}/final_model")
