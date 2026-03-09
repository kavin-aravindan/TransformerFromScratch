import os, math
from dataclasses import dataclass
from typing import Dict, Any, List

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)

import evaluate
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

# ----------- Config you’ll likely tweak -----------
MODEL_NAME = "google-t5/t5-base"
DATASET_NAME = "EdinburghNLP/xsum"
OUTPUT_DIR = "t5base-xsum-lora"

# Keep these small for 8GB VRAM

NUM_EPOCHS = 2
MAX_SOURCE_LEN = 512
MAX_TARGET_LEN = 64
VAL_MAX_TARGET_LEN = 64

# train scale (try these first)
PER_DEVICE_TRAIN_BATCH = 16          # start at 4; if still <6.5GB, try 6 or 8
PER_DEVICE_EVAL_BATCH = 4
GRAD_ACCUM_STEPS = 8               # keep effective batch ~32

LEARNING_RATE = 2e-4
WARMUP_RATIO = 0.03

# decoding (eval)
GEN_NUM_BEAMS = 4
GEN_MAX_NEW_TOKENS = 64
GEN_MIN_NEW_TOKENS = 5
GEN_LENGTH_PENALTY = 0.6

# LoRA: widen coverage + rank
LORA_TARGET_MODULES = ["q","k","v","o","wi_0","wi_1","wo"]
LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.1

USE_QLORA = True                    # keep 4-bit
GRADIENT_CHECKPOINTING = True


# ---------------------------------------------------

def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    # T5 likes the "summarize: " prefix
    TASK_PREFIX = "summarize: "

    # Dataset
    ds = load_dataset(DATASET_NAME)
    # columns: 'document', 'summary', 'id'
    def preprocess(batch):
        inputs = [TASK_PREFIX + d for d in batch["document"]]
        model_inputs = tokenizer(
            inputs, max_length=MAX_SOURCE_LEN, truncation=True, padding=False
        )
        labels = tokenizer(
            text_target=batch["summary"], max_length=MAX_TARGET_LEN, truncation=True, padding=False
        )
        model_inputs["labels"] = labels["input_ids"]
        # add a length column so Trainer can group by length (reduces padding = less VRAM)
        model_inputs["input_length"] = [len(x) for x in model_inputs["input_ids"]]
        return model_inputs


    # You can increase num_proc if you have CPU cores to spare
    ds = ds.map(preprocess, batched=True, remove_columns=ds["train"].column_names)

    # BitsAndBytes config (optional QLoRA)
    bnb_config = None
    model_kwargs = {}
    if USE_QLORA:
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,  # BF16 ok if supported
        )
        model_kwargs["quantization_config"] = bnb_config
        model_kwargs["device_map"] = "auto"

    # Model
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, **model_kwargs)

    # Prepare for k-bit (important before PEFT)
    if USE_QLORA:
        model = prepare_model_for_kbit_training(model)

    # Enable gradient checkpointing for memory (seq2seq-friendly)
    if GRADIENT_CHECKPOINTING:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False  # required when grad ckpt is on

    # LoRA
    peft_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type=TaskType.SEQ_2_SEQ_LM,
        target_modules=LORA_TARGET_MODULES,
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # Collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=8,  # helps with tensor cores
    )

    # ROUGE metric
    rouge = evaluate.load("rouge")

    def postprocess_text(preds: List[str], labels: List[str]):
        # strip and sentence-piece-friendly cleanup
        preds = [p.strip() for p in preds]
        labels = [l.strip() for l in labels]
        return preds, labels

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        # Seq2SeqTrainer returns generated tokens + labels as arrays
        if isinstance(preds, tuple):
            preds = preds[0]
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        # Replace -100 in labels before decoding
        labels = [[(l if l != -100 else tokenizer.pad_token_id) for l in label] for label in labels]
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        decoded_preds, decoded_labels = postprocess_text(decoded_preds, decoded_labels)
        result = rouge.compute(
            predictions=decoded_preds,
            references=decoded_labels,
            use_stemmer=True,
        )
        # Add generated length (debugging)
        gen_lens = [len(tokenizer.encode(p)) for p in decoded_preds]
        result["gen_len"] = float(sum(gen_lens) / len(gen_lens))
        return {k: round(v * 100, 2) if "rouge" in k else v for k, v in result.items()}

    # Training args
    bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        eval_strategy="steps",          # or evaluation_strategy on older HF
        eval_steps=2000,
        logging_steps=100,
        save_strategy="steps",
        save_steps=2000,
        save_total_limit=2,

        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,

        num_train_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_ratio=WARMUP_RATIO,
        weight_decay=0.0,

        dataloader_num_workers=2,
        dataloader_pin_memory=True,
        predict_with_generate=True,
        generation_max_length=GEN_MAX_NEW_TOKENS,
        generation_num_beams=GEN_NUM_BEAMS,

        # memory / precision
        bf16=(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        fp16=not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        gradient_checkpointing=GRADIENT_CHECKPOINTING,
        optim="paged_adamw_8bit",       # <- frees optimizer memory for bigger batch

        # padding efficiency
        group_by_length=True,
        length_column_name="input_length",

        # PEFT warning silencer (benign but explicit is nice)
        label_names=["labels"],

        report_to="none",
    )


    # Trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # Train
    trainer.train()

    # Final eval on validation
    metrics = trainer.evaluate(max_length=GEN_MAX_NEW_TOKENS, num_beams=GEN_NUM_BEAMS)
    print("Validation metrics:", metrics)

    # Save PEFT adapter only (small!)
    trainer.model.save_pretrained(os.path.join(OUTPUT_DIR, "peft_adapter"))
    tokenizer.save_pretrained(OUTPUT_DIR)

    # (Optional) quick test generation
    test_sample = "The UK government announced new measures aimed at improving public transport infrastructure across several cities."
    inputs = tokenizer("summarize: " + test_sample, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=64,
            num_beams=4,
            length_penalty=0.6,
        )
    print("Sample summary:", tokenizer.decode(out[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
