import os, math, csv, argparse
from typing import Optional, Dict, Any, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import lightning.pytorch as pl
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor, Callback

from datasets import load_dataset
from transformers import AutoTokenizer, default_data_collator

# Your module with GQA+MoE
from transformer_gqa import Transformer, MoE


# ----------------------------- Positional Encoding -----------------------------
class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096, dropout: float = 0.1):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(1)
        return self.dropout(x + self.pe[:, :T])


# ----------------------------- Lightning Module -----------------------------
class LitSeq2Seq(pl.LightningModule):
    def __init__(self, args=None, **kwargs):
        super().__init__()
        # Robustly accept Namespace, dict, or kwargs (helps when reloading ckpts)
        if isinstance(args, argparse.Namespace):
            cfg = vars(args)
        elif isinstance(args, dict):
            cfg = args
        elif args is None:
            cfg = kwargs
        else:
            raise TypeError(f"Unexpected args type: {type(args)}")
        self.save_hyperparameters(cfg)  # store flat dict
        args = argparse.Namespace(**cfg)

        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.unk_token

        vocab_size = len(self.tokenizer)
        d_model = args.d_model

        # Embeddings + positional enc
        self.src_embed = nn.Embedding(vocab_size, d_model)
        self.tgt_embed = nn.Embedding(vocab_size, d_model)
        self.pos_enc_src = SinusoidalPositionalEncoding(d_model, max_len=args.max_src_len, dropout=args.dropout)
        self.pos_enc_tgt = SinusoidalPositionalEncoding(d_model, max_len=args.max_tgt_len, dropout=args.dropout)

        # === GQA core: note num_qheads & num_kv_heads ===
        self.core = Transformer(
            dmodel=args.d_model,
            q_heads=args.num_qheads,
            kv_heads=args.num_kv_heads,
            dropout=args.dropout,
            num_layers=args.num_layers,
            num_experts=args.num_experts,
            k=args.k,
            router=args.router,
        )

        # LM head (tied)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tgt_embed.weight

        self.aux_coeff = args.aux_loss_coeff
        self.pad_id = self.tokenizer.pad_token_id

    # --- helpers ---
    def shift_right(self, labels: torch.Tensor) -> torch.Tensor:
        start_id = self.tokenizer.pad_token_id
        starter = torch.full((labels.size(0), 1), start_id, dtype=labels.dtype, device=labels.device)
        return torch.cat([starter, labels[:, :-1]], dim=1)

    def _collect_moe_modules(self) -> List[MoE]:
        return [m for m in self.core.modules() if isinstance(m, MoE)]

    def _aux_loss(self) -> torch.Tensor:
        vals = []
        for m in self._collect_moe_modules():
            aux = getattr(m, "last_aux", None)
            if aux is not None:
                vals.append(aux)
        if not vals:
            return torch.zeros(1, device=self.device, dtype=torch.float32).squeeze()
        return torch.stack(vals).sum()

    # --- forward ---
    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor) -> Dict[str, torch.Tensor]:
        src_pad = input_ids.eq(self.pad_id)
        tgt_in_ids = self.shift_right(labels)
        tgt_pad = tgt_in_ids.eq(self.pad_id)

        src = self.pos_enc_src(self.src_embed(input_ids))
        tgt_in = self.pos_enc_tgt(self.tgt_embed(tgt_in_ids))

        dec_out = self.core(
            src=src,
            tgt=tgt_in,
            src_pad=src_pad,
            tgt_pad=tgt_pad,
            src_mask=None,
            tgt_mask=None,  # core builds causal mask if None
        )
        logits = self.lm_head(dec_out)

        loss_main = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels.view(-1),
            ignore_index=self.pad_id,
        )
        loss_aux = self._aux_loss()
        loss = loss_main + self.aux_coeff * loss_aux

        return {"loss": loss, "loss_main": loss_main.detach(), "loss_aux": loss_aux.detach()}

    # --- steps ---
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
        opt = torch.optim.AdamW(self.parameters(), lr=self.hparams["lr"], weight_decay=self.hparams["weight_decay"], betas=(0.9, 0.98))
        warmup = int(self.hparams.get("warmup_steps", 0))
        max_steps = int(self.hparams.get("max_steps", 0))

        if warmup > 0 or max_steps > 0:
            def lr_lambda(step):
                if warmup > 0 and step < warmup:
                    return float(step + 1) / float(max(1, warmup))
                if max_steps > 0:
                    progress = (step - warmup) / max(1, max_steps - warmup)
                    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))
                return 1.0
            sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
            return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "step"}}
        return opt


# ----------------------------- Expert Usage CSV (cross-rank aggregated) -----------------------------
class ExpertUsageCSV(Callback):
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
                    "global_step","epoch","layer_name","layer_idx",
                    "expert_idx","num_experts","tokens","assignments",
                    "count","load_frac","imp_frac","imp_sum","aux",
                ],
            )
            self._writer.writeheader()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        # sample every N steps
        if trainer.global_step % self.log_every_n_steps != 0:
            return

        layer_idx = 0
        for name, module in pl_module.core.named_modules():
            if not isinstance(module, MoE):
                continue

            stats = getattr(module, "last_stats", None)
            if not stats:
                layer_idx += 1
                continue

            device = pl_module.device
            # tensors to aggregate
            counts = stats["counts"].detach().to(device, dtype=torch.float32)      # (E,)
            imp_sum = stats["imp_sum"].detach().to(device, dtype=torch.float32)    # (E,)
            tokens = torch.tensor(stats["tokens"].item(), device=device).float()
            assignments = torch.tensor(stats["assignments"].item(), device=device).float()
            aux_val = float(getattr(module, "last_aux", torch.tensor(0.0, device=device)).detach().cpu())

            # all ranks must call all_reduce if initialized
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                for t in (counts, imp_sum, tokens, assignments):
                    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.SUM)

            eps = 1e-9
            imp_frac = (imp_sum / (tokens + eps)).tolist()
            load_frac = (counts / (assignments + eps)).tolist()

            if trainer.is_global_zero and self._writer is not None:
                E = counts.numel()
                for e in range(E):
                    self._writer.writerow({
                        "global_step": int(trainer.global_step),
                        "epoch": int(trainer.current_epoch),
                        "layer_name": name,
                        "layer_idx": layer_idx,
                        "expert_idx": e,
                        "num_experts": E,
                        "tokens": float(tokens.detach().cpu().item()),
                        "assignments": float(assignments.detach().cpu().item()),
                        "count": float(counts[e].detach().cpu().item()),
                        "load_frac": float(load_frac[e]),
                        "imp_frac": float(imp_frac[e]),
                        "imp_sum": float(imp_sum[e].detach().cpu().item()),
                        "aux": aux_val,
                    })
                self._fh.flush()
            layer_idx += 1

    def teardown(self, trainer, pl_module, stage: Optional[str] = None):
        if trainer.is_global_zero and self._fh is not None:
            self._fh.close()
            self._fh = None
            self._writer = None


# ----------------------------- Data prep -----------------------------
def build_datasets(args: argparse.Namespace, tokenizer):
    raw = load_dataset("xsum")
    train_ds = raw["train"]
    val_ds = raw["validation"]

    # Subset BEFORE map to avoid full preprocessing
    if args.train_subset is not None and args.subset_before_map:
        train_ds = train_ds.select(range(min(args.train_subset, len(train_ds))))
    if args.val_subset is not None and args.subset_before_map:
        val_ds = val_ds.select(range(min(args.val_subset, len(val_ds))))

    max_s, max_t = args.max_src_len, args.max_tgt_len

    def _preprocess(batch):
        src_enc = tokenizer(
            batch["document"], truncation=True, max_length=max_s, padding="max_length",
        )
        tgt_enc = tokenizer(
            batch["summary"], truncation=True, max_length=max_t, padding="max_length",
        )
        return {
            "input_ids": src_enc["input_ids"],
            "attention_mask": src_enc.get("attention_mask"),
            "labels": tgt_enc["input_ids"],
        }

    train_proc = train_ds.map(_preprocess, batched=True, num_proc=args.num_proc, remove_columns=train_ds.column_names)
    val_proc = val_ds.map(_preprocess, batched=True, num_proc=args.num_proc, remove_columns=val_ds.column_names)

    # Optional subset AFTER map
    if args.train_subset is not None and not args.subset_before_map:
        train_proc = train_proc.select(range(min(args.train_subset, len(train_proc))))
    if args.val_subset is not None and not args.subset_before_map:
        val_proc = val_proc.select(range(min(args.val_subset, len(val_proc))))

    train_proc.set_format(type="torch", columns=["input_ids", "labels"])
    val_proc.set_format(type="torch", columns=["input_ids", "labels"])
    return train_proc, val_proc


# ----------------------------- CLI / Main -----------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Train GQA+MoE Transformer on XSum with Lightning + per-expert logging.")
    # Model
    p.add_argument("--d_model", type=int, default=512)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--num_qheads", type=int, default=8, help="GQA: number of query heads")
    p.add_argument("--num_kv_heads", type=int, default=4, help="GQA: number of key/value heads")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--num_experts", type=int, default=8)
    p.add_argument("--k", type=int, default=2, help="Top-k; ignored for hash router")
    p.add_argument("--router", type=str, default="topk", choices=["topk", "hash"])
    p.add_argument("--aux_loss_coeff", type=float, default=0.01)
    # Data
    p.add_argument("--tokenizer", type=str, default="t5-small")
    p.add_argument("--max_src_len", type=int, default=512)
    p.add_argument("--max_tgt_len", type=int, default=64)
    p.add_argument("--num_proc", type=int, default=4)
    p.add_argument("--train_subset", type=int, default=None)
    p.add_argument("--val_subset", type=int, default=None)
    p.add_argument("--subset_before_map", type=lambda x: str(x).lower() in {"1","true","t","yes","y"}, default=True)
    # Training
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_epochs", type=int, default=3)
    p.add_argument("--max_steps", type=int, default=0)
    p.add_argument("--accumulate_grad_batches", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_steps", type=int, default=1000)
    p.add_argument("--precision", type=str, default="16-mixed", choices=["32", "16-mixed", "bf16-mixed", "64"])
    p.add_argument("--grad_clip_norm", type=float, default=1.0)
    # Hardware / Strategy
    p.add_argument("--devices", type=int, default=1)
    p.add_argument("--strategy", type=str, default="auto", help="e.g., ddp_find_unused_parameters_true for top-k MoE")
    p.add_argument("--num_workers", type=int, default=4)
    # Logging / output
    p.add_argument("--outdir", type=str, default="runs/xsum_moe_gqa")
    p.add_argument("--expert_log_every_n_steps", type=int, default=10)
    p.add_argument("--log_every_n_steps", type=int, default=10)
    return p.parse_args()


def main():
    args = parse_args()
    pl.seed_everything(1337, workers=True)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    train_ds, val_ds = build_datasets(args, tokenizer)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        collate_fn=default_data_collator,
        drop_last=True,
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

    lit = LitSeq2Seq(args=args)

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
        max_epochs=args.max_epochs if args.max_steps <= 0 else 1000,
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
