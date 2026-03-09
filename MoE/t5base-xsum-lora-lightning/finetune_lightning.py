# finetune_lightning.py
import os
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import lightning.pytorch as L
from lightning.pytorch.utilities.rank_zero import rank_zero_only
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
from lightning.pytorch.loggers import CSVLogger

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
)
from transformers.optimization import get_cosine_schedule_with_warmup
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

from torchmetrics.text.rouge import ROUGEScore


# ----------- Config (same as your HF script) -----------
MODEL_NAME = "google-t5/t5-base"
DATASET_NAME = "EdinburghNLP/xsum"
OUTPUT_DIR = "t5base-xsum-lora-lightning"

NUM_EPOCHS = 2
MAX_SOURCE_LEN = 512
MAX_TARGET_LEN = 64
VAL_MAX_TARGET_LEN = 64  # not used directly, kept for parity

PER_DEVICE_TRAIN_BATCH = 16
PER_DEVICE_EVAL_BATCH = 2
GRAD_ACCUM_STEPS = 4

LEARNING_RATE = 2e-4
WARMUP_RATIO = 0.03
WEIGHT_DECAY = 0.0

# decoding (eval)
GEN_NUM_BEAMS = 4
GEN_MAX_NEW_TOKENS = 64
GEN_MIN_NEW_TOKENS = 5
GEN_LENGTH_PENALTY = 0.6

# LoRA
LORA_TARGET_MODULES = ["q", "k", "v", "o", "wi_0", "wi_1", "wo"]
LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.1

USE_QLORA = True
GRADIENT_CHECKPOINTING = True
TASK_PREFIX = "summarize: "


# ---------------- DataModule (no input_length column) ----------------
class XSumDataModule(L.LightningDataModule):
    def __init__(self, tokenizer: AutoTokenizer):
        super().__init__()
        self.tokenizer = tokenizer
        self.ds = None
        self.collator = DataCollatorForSeq2Seq(
            tokenizer=self.tokenizer,
            model=None,
            label_pad_token_id=-100,
            pad_to_multiple_of=8,
        )

    def prepare_data(self):
        load_dataset(DATASET_NAME)

    def setup(self, stage: Optional[str] = None):
        ds = load_dataset(DATASET_NAME)

        def preprocess(batch):
            inputs = [TASK_PREFIX + d for d in batch["document"]]
            model_inputs = self.tokenizer(
                inputs, max_length=MAX_SOURCE_LEN, truncation=True, padding=False
            )
            labels = self.tokenizer(
                text_target=batch["summary"],
                max_length=MAX_TARGET_LEN,
                truncation=True,
                padding=False,
            )
            model_inputs["labels"] = labels["input_ids"]
            # NOTE: we intentionally do NOT add "input_length" anymore
            return model_inputs

        ds = ds.map(preprocess, batched=True, remove_columns=ds["train"].column_names)
        self.ds = ds

    def train_dataloader(self):
        return DataLoader(
            self.ds["train"],
            batch_size=PER_DEVICE_TRAIN_BATCH,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
            collate_fn=self.collator,
        )

    def val_dataloader(self):
        return DataLoader(
            self.ds["validation"],
            batch_size=PER_DEVICE_EVAL_BATCH,
            shuffle=False,
            num_workers=2,
            pin_memory=True,
            collate_fn=self.collator,
        )


# ---------------- Lightning Module ----------------
class T5LoRALightning(L.LightningModule):
    def __init__(self):
        super().__init__()
        torch.backends.cuda.matmul.allow_tf32 = True

        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

        # Quantization / model load
        model_kwargs: Dict[str, Any] = {}
        if USE_QLORA:
            from transformers import BitsAndBytesConfig
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
            model_kwargs["quantization_config"] = bnb_config
            # IMPORTANT: do NOT set device_map="auto" when using DDP

        self.model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, **model_kwargs)

        if USE_QLORA:
            self.model = prepare_model_for_kbit_training(self.model)

        if GRADIENT_CHECKPOINTING:
            self.model.gradient_checkpointing_enable()
            if hasattr(self.model, "config"):
                self.model.config.use_cache = False

        # LoRA
        peft_config = LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type=TaskType.SEQ_2_SEQ_LM,
            target_modules=LORA_TARGET_MODULES,
        )
        self.model = get_peft_model(self.model, peft_config)

        # Metrics (DDP-safe)
        self.val_rouge = ROUGEScore(use_stemmer=True)  # default accumulate averaging

        # Generation defaults
        self.gen_kwargs = dict(
            max_new_tokens=GEN_MAX_NEW_TOKENS,
            min_new_tokens=GEN_MIN_NEW_TOKENS,
            num_beams=GEN_NUM_BEAMS,
            length_penalty=GEN_LENGTH_PENALTY,
        )

        # Print trainable params
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        rank_zero_only(lambda: print(f"Trainable params: {trainable:,} / {total:,}"))()

        self.save_hyperparameters(ignore=["model"])

    def forward(self, **batch):
        return self.model(**batch)

    def training_step(self, batch, batch_idx):
        # batch contains only valid keys (no input_length)
        outputs = self.model(**batch)
        loss = outputs.loss
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
        return loss

    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        # Generate summaries
        gen_out = self.model.generate(
            input_ids=batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            **self.gen_kwargs,
        )
        preds = self.tokenizer.batch_decode(gen_out, skip_special_tokens=True)

        # Prepare refs (replace -100 -> pad_token_id before decoding)
        labels = batch["labels"].clone()
        pad_id = self.tokenizer.pad_token_id
        labels[labels == -100] = pad_id
        refs = self.tokenizer.batch_decode(labels, skip_special_tokens=True)

        self.val_rouge.update(preds, refs)

        # (optional) avg gen len
        gen_lens = [len(self.tokenizer.encode(p)) for p in preds]
        avg_len = float(sum(gen_lens) / max(1, len(gen_lens)))
        self.log("val_gen_len", avg_len, prog_bar=False, on_step=False, on_epoch=True, sync_dist=True)

    def on_validation_epoch_end(self):
        scores = self.val_rouge.compute()
        to_log = {
            "val_rouge1": float(scores.get("rouge1_fmeasure", 0.0)) * 100.0,
            "val_rouge2": float(scores.get("rouge2_fmeasure", 0.0)) * 100.0,
            "val_rougeL": float(scores.get("rougeL_fmeasure", 0.0)) * 100.0,
            "val_rougeLsum": float(scores.get("rougeLsum_fmeasure", 0.0)) * 100.0,
        }
        for k, v in to_log.items():
            self.log(k, v, prog_bar=True, sync_dist=True)
        self.val_rouge.reset()

    def configure_optimizers(self):
        # Optimizer (bitsandbytes paged AdamW if available)
        params = filter(lambda p: p.requires_grad, self.model.parameters())
        if USE_QLORA:
            try:
                import bitsandbytes as bnb
                optimizer = bnb.optim.PagedAdamW(
                    params, lr=LEARNING_RATE, betas=(0.9, 0.999), eps=1e-8, weight_decay=WEIGHT_DECAY
                )
            except Exception:
                optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        else:
            optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

        # Scheduler with warmup ratio based on estimated steps
        def _lr_sched(optimizer):
            total_steps = self.trainer.estimated_stepping_batches
            warmup_steps = int(WARMUP_RATIO * total_steps)
            sched = get_cosine_schedule_with_warmup(
                optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
            )
            return sched

        scheduler = {"scheduler": _lr_sched(optimizer), "interval": "step", "name": "cosine_with_warmup"}
        return [optimizer], [scheduler]

    @rank_zero_only
    @torch.no_grad()
    def on_fit_end(self):
        # quick sample generation
        sample = "The UK government announced new measures aimed at improving public transport infrastructure across several cities."
        inputs = self.tokenizer(TASK_PREFIX + sample, return_tensors="pt").to(self.device)
        out = self.model.generate(
            **inputs,
            max_new_tokens=64,
            num_beams=4,
            length_penalty=0.6,
        )
        print("Sample summary:", self.tokenizer.decode(out[0], skip_special_tokens=True))


def main():
    L.seed_everything(42)

    bf16_ok = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    precision = "bf16-mixed" if bf16_ok else "16-mixed"

    module = T5LoRALightning()
    dm = XSumDataModule(module.tokenizer)

    ckpt_cb = ModelCheckpoint(
        dirpath=os.path.join(OUTPUT_DIR, "checkpoints"),
        filename="epoch{epoch}-step{step}",
        save_top_k=2,
        monitor="val_rouge2",
        mode="max",
        save_last=True,
        every_n_train_steps=1000,
        auto_insert_metric_name=False,
    )
    lr_cb = LearningRateMonitor(logging_interval="step")
    logger = CSVLogger(save_dir=OUTPUT_DIR, name="logs")

    trainer = L.Trainer(
        default_root_dir=OUTPUT_DIR,
        accelerator="gpu",
        devices="auto",
        strategy="ddp_find_unused_parameters_false",
        max_epochs=NUM_EPOCHS,
        precision=precision,
        accumulate_grad_batches=GRAD_ACCUM_STEPS,
        log_every_n_steps=100,

        check_val_every_n_epoch=None,
        val_check_interval=2000,

        callbacks=[ckpt_cb, lr_cb],
        logger=logger,
        gradient_clip_val=0.0,
    )


    trainer.fit(module, datamodule=dm, ckpt_path="last")

    if trainer.is_global_zero:
        adapter_dir = os.path.join(OUTPUT_DIR, "peft_adapter")
        os.makedirs(adapter_dir, exist_ok=True)
        module.model.save_pretrained(adapter_dir)
        module.tokenizer.save_pretrained(OUTPUT_DIR)
        print(f"Saved PEFT adapter to: {adapter_dir}")


if __name__ == "__main__":
    main()
