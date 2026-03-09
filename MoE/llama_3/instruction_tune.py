import os
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    BitsAndBytesConfig, Trainer, TrainingArguments,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training

MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct"

bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_cfg,
    device_map={"": int(os.environ.get("LOCAL_RANK", "0"))} if torch.cuda.is_available() else {"": "cpu"},
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
)
model.config.use_cache = False
model.resize_token_embeddings(len(tokenizer))
model = prepare_model_for_kbit_training(model)

peft_cfg = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.1, bias="none",
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj","k_proj","v_proj","o_proj"],
)
model = get_peft_model(model, peft_cfg)
model.print_trainable_parameters()

SYSTEM_MSG = "You are a helpful AI assistant specialized in summarization. Generate concise, one-sentence summaries."
INSTR = "Summarize the following article in one sentence:"

def format_instruction_prompt(document: str, summary: str | None) -> str:
    # match training: truncate document to LAST 400 words before building prompt
    words = document.split()
    if len(words) > 400:
        document = " ".join(words[-400:])
    if summary is None:
        return (
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            f"{SYSTEM_MSG}<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n\n"
            f"{INSTR}\n\n{document}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
        )
    else:
        return (
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            f"{SYSTEM_MSG}<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n\n"
            f"{INSTR}\n\n{document}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
            f"{summary}<|eot_id|>"
        )


ds = load_dataset("EdinburghNLP/xsum", split="train")

# Length caps
MAX_SRC = 1024   
MAX_TGT = 64     

def to_features(ex):
    full_txt   = format_instruction_prompt(ex["document"], ex["summary"])
    prompt_txt = format_instruction_prompt(ex["document"], None)

    full = tokenizer(
        full_txt, truncation=True, max_length=MAX_SRC, padding=False, add_special_tokens=False
    )
    prompt = tokenizer(
        prompt_txt, truncation=True, max_length=MAX_SRC, padding=False, add_special_tokens=False
    )

    labels = full["input_ids"].copy()
    p = len(prompt["input_ids"])
    labels[:p] = [-100] * p  
    post = len(full["input_ids"]) - p
    if post > MAX_TGT:
        keep = p + MAX_TGT
        for k in ("input_ids", "attention_mask"):
            full[k] = full[k][:keep]
        labels = labels[:keep]

    full["labels"] = labels
    return full

train_ds = ds.map(
    to_features,
    remove_columns=ds.column_names,
    num_proc=8,
    desc="Tokenizing XSum (train)",
)

collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    padding="longest",
    label_pad_token_id=-100,
    return_tensors="pt",
)


args = TrainingArguments(
    output_dir="llama_1b_instruct_final",
    num_train_epochs=2,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    weight_decay=0.1,
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",
    logging_steps=100,
    evaluation_strategy="no",
    save_steps=1000,
    save_total_limit=2,
    bf16=True,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    optim="paged_adamw_8bit",
    report_to="none",
    ddp_find_unused_parameters=False,
    remove_unused_columns=False,   
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    data_collator=collator,
)

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    print("--- Starting Training ---")
    trainer.train()
    print("--- Training Complete ---")
    model.save_pretrained("llama_1b_instruct_final")
    tokenizer.save_pretrained("llama_1b_instruct_final")
