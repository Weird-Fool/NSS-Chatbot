import os
import json
import torch
import numpy as np
from datasets import load_dataset, concatenate_datasets, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from peft import LoraConfig, get_peft_model
from sentence_transformers import SentenceTransformer, util

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TRAIN_FILE = "nss_train_final.jsonl"
EVENTS_FILE = "events_final_updated.json"
OUTPUT_DIR = "./nss_chatbot_finetuned"

SEED = 42
VAL_SPLIT = 0.12
MAX_SEQ_LENGTH = 384

MAX_STEPS = 800
EVAL_STEPS = 40
SAVE_STEPS = 40
LOGGING_STEPS = 10
EARLY_STOPPING_PATIENCE = 4
LEARNING_RATE = 2e-4
BATCH_SIZE = 4
GRAD_ACCUM = 4

LORA_R = 64
LORA_ALPHA = 128
LORA_DROPOUT = 0.05
LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

EVAL_SAMPLES = 80
SEMANTIC_THRESHOLD = 0.78

SYSTEM_PROMPT = (
    "You are the official chatbot for DJS NSS (Dwarkadas J. Sanghvi College of Engineering). "
    "Answer ONLY from factual NSS data. Keep answers short (1-3 lines). "
    "If you do not know the answer, reply exactly: "
    '"I Don\'t have information regarding your query. Please contact members of the NSS team."'
)


# ─── Generate diverse Q&A pairs from events JSON ───
def generate_event_qa(events_file):
    with open(events_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    qa_pairs = []
    for ev in data["events"]:
        name = ev["name"]
        date = ev["date"]
        location = ev["location"]
        desc = ev["description"]
        volunteers = ev["max_volunteers"]
        status = ev["status"]

        # Q1: General info
        qa_pairs.append(
            {
                "question": f"Tell me about {name}.",
                "answer": f"{name} was held on {date} at {location}. {desc} It had a capacity of {volunteers} volunteers.",
            }
        )

        # Q2: When was it
        qa_pairs.append(
            {
                "question": f"When was {name} held?",
                "answer": f"{name} was held on {date}.",
            }
        )

        # Q3: Where was it
        qa_pairs.append(
            {
                "question": f"Where did {name} take place?",
                "answer": f"{name} took place at {location}.",
            }
        )

        # Q4: How many volunteers
        qa_pairs.append(
            {
                "question": f"How many volunteers could join {name}?",
                "answer": f"{name} allowed up to {volunteers} volunteers.",
            }
        )

        # Q5: What was the purpose
        qa_pairs.append({"question": f"What was {name} about?", "answer": f"{desc}"})

        # Q6: Status
        qa_pairs.append(
            {
                "question": f"Is {name} upcoming or already done?",
                "answer": f"{name} is a {status.lower()} event. It was held on {date}.",
            }
        )

        # BDD-specific extra Q&A
        if "eligibility" in ev:
            elig = ev["eligibility"]
            qa_pairs.append(
                {
                    "question": f"Who is eligible to donate blood at {name}?",
                    "answer": f"You must be at least {elig['min_age']} years old, weigh at least {elig['min_weight_kg']} kg. {elig['tattoo_rule']}",
                }
            )
            qa_pairs.append(
                {
                    "question": f"What time is {name}?",
                    "answer": f"{name} runs from {ev.get('timing', 'TBD')}.",
                }
            )
            qa_pairs.append(
                {
                    "question": f"Do I get a certificate for donating blood?",
                    "answer": f"{ev.get('certificate', 'Please contact the NSS team for details.')}",
                }
            )
            qa_pairs.append(
                {
                    "question": f"How long does blood donation take?",
                    "answer": f"The donation process takes about {ev.get('duration', '10 to 15 minutes')}.",
                }
            )
            qa_pairs.append(
                {
                    "question": f"Who can attend {name}?",
                    "answer": f"{ev.get('who_can_attend', 'Students, staff, and outsiders — everyone is welcome.')}.",
                }
            )

    return qa_pairs


print(f"CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

print("\n[1/7] Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.pad_token_id = tokenizer.eos_token_id
tokenizer.padding_side = "right"

print(f"       pad_token_id: {tokenizer.pad_token_id}")
print(f"       eos_token_id: {tokenizer.eos_token_id}")

print("[2/7] Loading and merging datasets...")
# Load original training data
original_dataset = load_dataset("json", data_files=TRAIN_FILE, split="train")
print(f"       Original samples: {len(original_dataset)}")

# Generate event Q&A and merge
if os.path.exists(EVENTS_FILE):
    event_qa = generate_event_qa(EVENTS_FILE)
    event_dataset = Dataset.from_list(event_qa)
    dataset = concatenate_datasets([original_dataset, event_dataset])
    print(f"       Event Q&A generated: {len(event_qa)}")
else:
    dataset = original_dataset
    print("       No events file found, using original only.")

dataset = dataset.shuffle(seed=SEED)
print(f"       Total samples: {len(dataset)}")

split = dataset.train_test_split(test_size=VAL_SPLIT, seed=SEED)
train_data = split["train"]
val_data = split["test"]
print(f"       Train: {len(train_data)}, Val: {len(val_data)}")

print("[3/7] Tokenizing dataset...")


def tokenize(example):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": example["question"]},
        {"role": "assistant", "content": example["answer"]},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    tokens = tokenizer(
        text,
        truncation=True,
        max_length=MAX_SEQ_LENGTH,
        padding=False,
    )
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens


train_data = train_data.map(tokenize, remove_columns=train_data.column_names)
val_data = val_data.map(tokenize, remove_columns=val_data.column_names)


class PadCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        max_len = max(len(b["input_ids"]) for b in batch)

        input_ids = []
        attention_mask = []
        labels = []

        for b in batch:
            length = len(b["input_ids"])
            pad_len = max_len - length

            input_ids.append(b["input_ids"] + [self.pad_id] * pad_len)
            attention_mask.append([1] * length + [0] * pad_len)
            labels.append(b["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


print("[4/7] Loading base model in 4-bit...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float32,
)

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)

model.config.use_cache = False

# Enable gradient checkpointing WITHOUT prepare_model_for_kbit_training
model.gradient_checkpointing_enable(
    gradient_checkpointing_kwargs={"use_reentrant": False}
)

# Manually enable input gradients for LoRA on quantized model
model.enable_input_require_grads()

# Verify base model works before LoRA
print("       Verifying base model forward pass...")
test_input = tokenizer("Hello world", return_tensors="pt").to(model.device)
with torch.no_grad():
    test_out = model(**test_input, labels=test_input["input_ids"])
base_loss = test_out.loss.item()
print(f"       Base model loss: {base_loss:.4f}")
if np.isnan(base_loss) or base_loss == 0:
    raise RuntimeError("Base model forward pass failed before LoRA. Check CUDA/driver.")

print("[5/7] Applying QLoRA adapters...")
lora_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=LORA_TARGETS,
)
model = get_peft_model(model, lora_config)
trainable, total = model.get_nb_trainable_parameters()
print(f"       Trainable: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

# Sanity check after LoRA
print("       Running post-LoRA sanity check...")
test_input = tokenizer("Hello world", return_tensors="pt").to(model.device)
with torch.no_grad():
    test_out = model(**test_input, labels=test_input["input_ids"])
sanity_loss = test_out.loss.item()
print(f"       Sanity loss: {sanity_loss:.4f} (must be > 0)")
if np.isnan(sanity_loss) or sanity_loss == 0:
    raise RuntimeError("Sanity check failed after LoRA.")

print("[6/7] Starting training...")
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LEARNING_RATE,
    lr_scheduler_type="cosine",
    warmup_steps=48,
    max_steps=MAX_STEPS,
    logging_steps=LOGGING_STEPS,
    eval_strategy="steps",
    eval_steps=EVAL_STEPS,
    save_strategy="steps",
    save_steps=SAVE_STEPS,
    save_total_limit=3,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    fp16=False,
    bf16=False,
    optim="paged_adamw_32bit",
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    max_grad_norm=0.3,
    weight_decay=0.01,
    report_to="none",
    seed=SEED,
    dataloader_pin_memory=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_data,
    eval_dataset=val_data,
    data_collator=PadCollator(tokenizer.eos_token_id),
    callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE)],
)

trainer.train()

print("[7/7] Saving best model...")
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("\n" + "=" * 50)
print("POST-TRAINING EVALUATION")
print("=" * 50)

sim_model = SentenceTransformer("all-MiniLM-L6-v2")
raw_dataset = load_dataset("json", data_files=TRAIN_FILE, split="train")
eval_subset = raw_dataset.shuffle(seed=SEED).select(
    range(min(EVAL_SAMPLES, len(raw_dataset)))
)

exact_match = 0
semantic_correct = 0
scores = []

model.eval()
for ex in eval_subset:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": ex["question"]},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False,
            repetition_penalty=1.15,
            eos_token_id=tokenizer.eos_token_id,
        )

    gen_tokens = output[0][inputs["input_ids"].shape[-1] :]
    pred = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
    true = ex["answer"].strip()

    if pred.lower() == true.lower():
        exact_match += 1

    emb_t = sim_model.encode(true, convert_to_tensor=True)
    emb_p = sim_model.encode(pred, convert_to_tensor=True)
    sim = util.cos_sim(emb_t, emb_p).item()
    scores.append(sim)
    if sim >= SEMANTIC_THRESHOLD:
        semantic_correct += 1

total_eval = len(scores)
print(
    f"Exact Match:        {exact_match}/{total_eval} ({100 * exact_match / total_eval:.1f}%)"
)
print(
    f"Semantic (>={SEMANTIC_THRESHOLD}):  {semantic_correct}/{total_eval} ({100 * semantic_correct / total_eval:.1f}%)"
)
print(f"Avg Similarity:     {float(np.mean(scores)):.4f}")
print(f"\nModel saved at: {OUTPUT_DIR}")
