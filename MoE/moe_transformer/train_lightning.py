# train_xsum_moe_lightning.py
import os, math, csv, argparse
from typing import List, Dict, Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import lightning.pytorch as pl
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor, Callback

from datasets import load_dataset
from transformers import AutoTokenizer, default_data_collator

from transformer import Transformer, MoE  # your file with the classes you pasted


# ----------------------------- Positional Encoding -----------------------------
class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096, dropout: float = 0.1):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1, max_len, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        T = x.size(1)
        x = x + self.pe[:, :T]
        return self.dropout(x)


# ----------------------------- Lightning Module -----------------------------
class LitSeq2Seq(pl.LightningModule):
    def __init__(self, args: argparse.Namespace):
        super().__init__()
        self.save_hyperparameters(args)  # logs hyperparams

        # Tokenizer/vocab
        self.tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
        if self.tokenizer.pad_token_id is None:
            # be explicit; most seq2seq tokenizers have pad token defined
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.unk_token

        vocab_size = len(self.tokenizer)
        d_model = args.d_model

        # Embeddings + positional enc
        self.src_embed = nn.Embedding(vocab_size, d_model)
        self.tgt_embed = nn.Embedding(vocab_size, d_model)
        self.pos_enc_src = SinusoidalPositionalEncoding(d_model, max_len=args.max_src_len)
        self.pos_enc_tgt = SinusoidalPositionalEncoding(d_model, max_len=args.max_tgt_len)

        # Your MoE Transformer (encoder-decoder, works on (B,T,D))
        self.core = Transformer(
            dmodel=d_model,
            num_heads=args.num_heads,
            dropout=args.dropout,
            num_layers=args.num_layers,
            num_experts=args.num_experts,
            k=args.k,
            router=args.router,
        )

        # LM head
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Tie output <-> tgt embeddings (optional but standard)
        self.lm_head.weight = self.tgt_embed.weight

        self.aux_coeff = args.aux_loss_coeff
        self.pad_id = self.tokenizer.pad_token_id

        # Will be set by DataModule
        self.val_metric_running = {}

    # -------------- Utilities --------------
    def shift_right(self, labels: torch.Tensor) -> torch.Tensor:
        start_id = self.tokenizer.pad_token_id  # T5-style decoder start
        starter = torch.full((labels.size(0), 1), start_id, dtype=labels.dtype, device=labels.device)
        return torch.cat([starter, labels[:, :-1]], dim=1)

    def _collect_moe_modules(self) -> List[MoE]:
        return [m for m in self.core.modules() if isinstance(m, MoE)]

    def _aux_loss(self) -> torch.Tensor:
        aux_terms = []
        for m in self._collect_moe_modules():
            if getattr(m, "last_aux", None) is not None:
                aux_terms.append(m.last_aux)
        if not aux_terms:
            return torch.tensor(0.0, device=self.device)
        return torch.stack(aux_terms).sum()

    # -------------- Forward / Loss --------------
    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Prepare masks
        src_pad = input_ids.eq(self.pad_id)     # (B, S) True for pads
        tgt_in_ids = self.shift_right(labels)
        tgt_pad = tgt_in_ids.eq(self.pad_id)    # (B, T)

        # Embeddings + PE
        src = self.pos_enc_src(self.src_embed(input_ids))
        tgt_in = self.pos_enc_tgt(self.tgt_embed(tgt_in_ids))

        # Core transformer
        dec_out = self.core(
            src=src,
            tgt=tgt_in,
            src_pad=src_pad,
            tgt_pad=tgt_pad,
            src_mask=None,
            tgt_mask=None,     # your Transformer builds causal mask internally if None
        )  # (B, T, D)

        logits = self.lm_head(dec_out)  # (B, T, V)
        loss_main = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels.view(-1),
            ignore_index=self.pad_id,
        )

        loss_aux = self._aux_loss()
        loss = loss_main + self.aux_coeff * loss_aux

        return {
            "loss": loss,
            "loss_main": loss_main.detach(),
            "loss_aux": loss_aux.detach(),
            "logits": logits.detach(),
        }

    # -------------- Lightning steps --------------
    def training_step(self, batch, batch_idx):
        out = self(input_ids=batch["input_ids"], labels=batch["labels"])
        self.log("train/loss", out["loss"], on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/loss_main", out["loss_main"], on_step=True, on_epoch=False)
        self.log("train/loss_aux", out["loss_aux"], on_step=True, on_epoch=False)
        return out["loss"]

    def validation_step(self, batch, batch_idx):
        with torch.no_grad():
            out = self(input_ids=batch["input_ids"], labels=batch["labels"])
        self.log("val/loss", out["loss"], on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/loss_main", out["loss_main"], on_step=False, on_epoch=True)
        self.log("val/loss_aux", out["loss_aux"], on_step=False, on_epoch=True)
        return out["loss"]

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay, betas=(0.9, 0.98))
        if self.hparams.warmup_steps > 0 or self.hparams.max_steps > 0:
            def lr_lambda(step):
                if self.hparams.warmup_steps > 0 and step < self.hparams.warmup_steps:
                    return float(step + 1) / float(max(1, self.hparams.warmup_steps))
                if self.hparams.max_steps > 0:
                    progress = (step - self.hparams.warmup_steps) / max(1, self.hparams.max_steps - self.hparams.warmup_steps)
                    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))
                return 1.0
            sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
            return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "step"}}
        return opt


# ----------------------------- Expert Usage CSV Callback -----------------------------
class ExpertUsageCSV(Callback):
    """
    Writes one row per (global_step, layer, expert_index) with counts, load_frac, and imp_frac.
    Long-format CSV -> easy to pivot/plot later.
    """

    def __init__(self, filepath: str, log_every_n_steps: int = 10):
        super().__init__()
        self.filepath = filepath
        self.log_every_n_steps = log_every_n_steps
        self._fh = None
        self._writer = None

    def setup(self, trainer, pl_module, stage: Optional[str] = None):
        if trainer.is_global_zero:
            os.makedirs(os.path.dirname(self.filepath), exist_ok=True)
            self._fh = open(self.filepath, "w", newline="")
            self._writer = csv.DictWriter(
                self._fh,
                fieldnames=[
                    "global_step", "epoch", "layer_name", "layer_idx",
                    "expert_idx", "num_experts", "tokens", "assignments",
                    "count", "load_frac", "imp_frac"
                ],
            )
            self._writer.writeheader()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not trainer.is_global_zero or self._writer is None:
            return
        if trainer.global_step % self.log_every_n_steps != 0:
            return

        # Collect stats from each MoE layer
        layer_idx = 0
        for name, module in pl_module.core.named_modules():
            if isinstance(module, MoE):
                stats = getattr(module, "last_stats", None)
                if not stats:
                    layer_idx += 1
                    continue

                counts = stats["counts"].detach().to("cpu").tolist()
                imp_frac = stats["imp_frac"].detach().to("cpu").tolist()
                load_frac = stats["load_frac"].detach().to("cpu").tolist()
                tokens = float(stats["tokens"].detach().cpu().item())
                assignments = float(stats["assignments"].detach().cpu().item())
                E = len(counts)

                for e in range(E):
                    row = {
                        "global_step": int(trainer.global_step),
                        "epoch": int(trainer.current_epoch),
                        "layer_name": name,
                        "layer_idx": layer_idx,
                        "expert_idx": e,
                        "num_experts": E,
                        "tokens": tokens,
                        "assignments": assignments,
                        "count": counts[e],
                        "load_frac": load_frac[e],
                        "imp_frac": imp_frac[e],
                    }
                    self._writer.writerow(row)
                self._fh.flush()
                layer_idx += 1

    def teardown(self, trainer, pl_module, stage: Optional[str] = None):
        if trainer.is_global_zero and self._fh is not None:
            self._fh.close()
            self._fh = None
            self._writer = None


# ----------------------------- Data prep -----------------------------
def build_datasets(args: argparse.Namespace, tokenizer):
    """
    Returns tokenized train/val datasets with columns: input_ids, labels, attention_mask (for src).
    We select subsets BEFORE .map() if requested, to avoid doing a full-map pass.
    """
    raw = load_dataset("xsum")

    # Subset before map if requested
    train_ds = raw["train"]
    val_ds = raw["validation"]

    if args.train_subset is not None and args.subset_before_map:
        train_ds = train_ds.select(range(min(args.train_subset, len(train_ds))))
    if args.val_subset is not None and args.subset_before_map:
        val_ds = val_ds.select(range(min(args.val_subset, len(val_ds))))

    # Preprocess
    max_s, max_t = args.max_src_len, args.max_tgt_len

    def _preprocess(batch):
        # XSum uses fields: "document", "summary"
        src_enc = tokenizer(
            batch["document"],
            truncation=True,
            max_length=max_s,
            padding="max_length",
        )
        tgt_enc = tokenizer(
            batch["summary"],
            truncation=True,
            max_length=max_t,
            padding="max_length",
        )
        return {
            "input_ids": src_enc["input_ids"],
            "attention_mask": src_enc["attention_mask"],  # not used by our core, but kept for completeness
            "labels": tgt_enc["input_ids"],
        }

    train_proc = train_ds.map(_preprocess, batched=True, num_proc=args.num_proc, remove_columns=train_ds.column_names)
    val_proc = val_ds.map(_preprocess, batched=True, num_proc=args.num_proc, remove_columns=val_ds.column_names)

    # If subsetting AFTER map requested, do it now
    if args.train_subset is not None and not args.subset_before_map:
        train_proc = train_proc.select(range(min(args.train_subset, len(train_proc))))
    if args.val_subset is not None and not args.subset_before_map:
        val_proc = val_proc.select(range(min(args.val_subset, len(val_proc))))

    train_proc.set_format(type="torch", columns=["input_ids", "labels"])
    val_proc.set_format(type="torch", columns=["input_ids", "labels"])
    return train_proc, val_proc


# ----------------------------- CLI / Main -----------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Train MoE Transformer on XSum with Lightning + per-expert logging.")
    # Model
    p.add_argument("--d_model", type=int, default=512)
    p.add_argument("--num_layers", type=int, default=4, help="Shared for encoder and decoder in your module")
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--num_experts", type=int, default=4)
    p.add_argument("--k", type=int, default=2, help="Top-k; ignored for hash router")
    p.add_argument("--router", type=str, default="topk", choices=["topk", "hash"])
    p.add_argument("--aux_loss_coeff", type=float, default=0.01, help="Coefficient for MoE load-balance aux loss")
    # Data
    p.add_argument("--tokenizer", type=str, default="t5-small")
    p.add_argument("--max_src_len", type=int, default=512)
    p.add_argument("--max_tgt_len", type=int, default=64)
    p.add_argument("--num_proc", type=int, default=4, help="HF datasets map() workers")
    p.add_argument("--train_subset", type=int, default=None, help="If set, use only first N train examples")
    p.add_argument("--val_subset", type=int, default=None, help="If set, use only first N validation examples")
    p.add_argument("--subset_before_map", type=lambda x: str(x).lower() in {"1","true","t","yes","y"}, default=True,
                   help="Select N examples before map() to avoid full-dataset preprocessing")
    # Training
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_epochs", type=int, default=3)
    p.add_argument("--max_steps", type=int, default=0, help="If >0, overrides epochs; useful for quick tests")
    p.add_argument("--accumulate_grad_batches", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_steps", type=int, default=1000)
    p.add_argument("--precision", type=str, default="16-mixed", choices=["32", "16-mixed", "bf16-mixed", "64"])
    p.add_argument("--grad_clip_norm", type=float, default=1.0)
    # Hardware / Strategy
    p.add_argument("--devices", type=int, default=1)
    p.add_argument("--strategy", type=str, default="ddp_find_unused_parameters_true", help="e.g., ddp, ddp_find_unused_parameters_false, auto")
    p.add_argument("--num_workers", type=int, default=12)
    # Logging / output
    p.add_argument("--outdir", type=str, default="runs/xsum_moe")
    p.add_argument("--expert_log_every_n_steps", type=int, default=10)
    p.add_argument("--log_every_n_steps", type=int, default=10)
    return p.parse_args()


def main():
    args = parse_args()
    pl.seed_everything(1337, workers=True)

    # Build data
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    train_ds, val_ds = build_datasets(args, tokenizer)

    # DataLoaders (Lightning will add DistributedSampler under DDP)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        collate_fn=default_data_collator,
        drop_last=True,  # keeps DDP batch sizes even
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        collate_fn=default_data_collator,
        drop_last=False,
    )

    # Module
    lit = LitSeq2Seq(args)

    # Logging & callbacks
    csv_logger = CSVLogger(save_dir=args.outdir, name="metrics")
    ckpt_cb = ModelCheckpoint(
        dirpath=os.path.join(args.outdir, "checkpoints"),
        save_top_k=1,
        monitor="val/loss",
        mode="min",
        filename="step{step}-valloss{val/loss:.4f}",
        save_last=True,
        every_n_epochs=1,
    )
    lr_cb = LearningRateMonitor(logging_interval="step")
    expert_csv = ExpertUsageCSV(
        filepath=os.path.join(args.outdir, "expert_usage.csv"),
        log_every_n_steps=args.expert_log_every_n_steps,
    )

    trainer = pl.Trainer(
        accelerator="gpu",
        devices=args.devices,
        strategy=args.strategy,
        precision=args.precision,
        max_epochs=args.max_epochs if args.max_steps <= 0 else 1000,  # ignored when max_steps > 0
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        accumulate_grad_batches=args.accumulate_grad_batches,
        gradient_clip_val=args.grad_clip_norm,
        logger=csv_logger,
        callbacks=[ckpt_cb, lr_cb, expert_csv],
        log_every_n_steps=args.log_every_n_steps,
        enable_checkpointing=True,
        default_root_dir=args.outdir,
    )

    trainer.fit(lit, train_dataloaders=train_loader, val_dataloaders=val_loader)


if __name__ == "__main__":
    main()
