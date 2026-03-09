import argparse, re, json, math, numpy as np
from tqdm import trange
import torch
from datasets import load_dataset
import evaluate, sacrebleu
from bert_score import score as bertscore

# We import the training LightningModule so the model architecture matches exactly.
# Make sure train_xsum_moe_lightning.py is importable (same directory or on PYTHONPATH).
from train_lightning import LitSeq2Seq

# --- add near the top of eval_xsum_moe.py ---
import argparse, torch

def _namespace_from_ckpt(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    hp = ckpt.get("hyper_parameters", {})
    payload = hp.get("args", hp)  # older ckpts store everything under "args"
    # allow missing keys; LitSeq2Seq only reads what it needs
    return argparse.Namespace(**payload)




def sentencize_for_rouge(t: str) -> str:
    return "\n".join(re.split(r"(?<=[.!?])\s+", t.strip()))

def content_tokens(s: str):
    return [w.lower() for w in re.findall(r"\b\w+\b", s.lower())]

def compute_summac_scores(docs, sums, device_str="cuda", bs=8):
    import numpy as np
    try:
        import nltk
        for pkg in ("punkt", "punkt_tab"):
            try:
                nltk.data.find(f"tokenizers/{pkg}")
            except LookupError:
                nltk.download(pkg, quiet=True)
    except Exception as e:
        print(f"[WARN] NLTK setup issue: {e} (will still try SummaC)")

    from summac.model_summac import SummaCConv
    conv = SummaCConv(
        models=["vitc"],
        bins="percentile",
        granularity="sentence",
        nli_labels="e",
        device=device_str,
        start_file="default",
        agg="mean",
    )
    out = conv.score(list(docs), list(sums), batch_size=bs)
    return {"summac_conv": float(np.mean(out["scores"]))}

def _gather_banned_ngrams(sequence, no_repeat_ngram_size):
    """Return a dict mapping n-1 gram tuple -> set(next_token_ids) to ban."""
    if no_repeat_ngram_size <= 0:
        return {}
    # Build all ngrams
    n = no_repeat_ngram_size
    if len(sequence) < n:
        return {}
    banned = {}
    for i in range(len(sequence) - n + 1):
        ngram = tuple(sequence[i:i+n])
        prev = ngram[:-1]
        nxt = ngram[-1]
        banned.setdefault(prev, set()).add(nxt)
    return banned

def _apply_no_repeat_ngram(logits_row, seq, no_repeat_ngram_size):
    """Inplace mask logits for banned next tokens."""
    if no_repeat_ngram_size <= 0:
        return
    banned = _gather_banned_ngrams(seq, no_repeat_ngram_size)
    if not banned:
        return
    n = no_repeat_ngram_size
    if len(seq) < n - 1:
        return
    prev = tuple(seq[-(n-1):]) if n > 1 else tuple()
    to_ban = banned.get(prev, None)
    if to_ban:
        logits_row[to_ban] = -float("inf")

@torch.no_grad()
def greedy_generate_batch(lit,
                          input_ids: torch.Tensor,
                          max_new_tokens: int = 62,
                          no_repeat_ngram_size: int = 0,
                          eos_token_id: int = None):
    device = next(lit.parameters()).device
    tok = lit.tokenizer
    pad_id = tok.pad_token_id
    if eos_token_id is None:
        eos_token_id = tok.eos_token_id  # ok if None; we just won’t early-stop on EOS

    # Encode source once
    input_ids = input_ids.to(device)
    src_pad = input_ids.eq(pad_id)                   # (B, S)
    src = lit.pos_enc_src(lit.src_embed(input_ids))  # (B, S, D)

    B = input_ids.size(0)
    # BOS = PAD (matches training shift_right)
    generated = torch.full((B, 1), pad_id, dtype=torch.long, device=device)
    finished = torch.zeros(B, dtype=torch.bool, device=device)

    for _ in range(max_new_tokens):
        # IMPORTANT: do NOT mark generated tokens as padding
        tgt_pad = torch.zeros_like(generated, dtype=torch.bool, device=device)  # (B, t) all False
        tgt_in = lit.pos_enc_tgt(lit.tgt_embed(generated))

        dec_out = lit.core(
            src=src,
            tgt=tgt_in,
            src_pad=src_pad,
            tgt_pad=tgt_pad,     # all False
            src_mask=None,
            tgt_mask=None,       # core builds causal mask internally
        )
        logits = lit.lm_head(dec_out)[:, -1, :]       # (B, V)

        # no-repeat-ngrams (ignore BOS-PAD in context)
        if no_repeat_ngram_size > 0:
            for b in range(B):
                if finished[b]:
                    continue
                seq = generated[b].tolist()
                if seq and seq[0] == pad_id:
                    seq = seq[1:]
                _apply_no_repeat_ngram(logits[b], seq, no_repeat_ngram_size)

        # keep finished rows pinned to EOS
        if eos_token_id is not None:
            logits[finished] = -float("inf")
            logits[finished, eos_token_id] = 0.0

        next_tokens = torch.argmax(logits, dim=-1)

        if eos_token_id is not None:
            finished |= (next_tokens == eos_token_id)

        generated = torch.cat([generated, next_tokens.unsqueeze(1)], dim=1)
        if torch.all(finished):
            break

    # drop BOS and truncate at EOS per row
    gen_out = generated[:, 1:]
    out_texts = []
    for row in gen_out.tolist():
        if eos_token_id is not None and eos_token_id in row:
            row = row[:row.index(eos_token_id)]
        out_texts.append(tok.decode(row, skip_special_tokens=True))
    return out_texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True, help="Path to Lightning .ckpt")
    ap.add_argument("--dataset", type=str, default="EdinburghNLP/xsum")
    ap.add_argument("--split", type=str, default="test")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max_source_len", type=int, default=512)
    ap.add_argument("--max_new_tokens", type=int, default=62)
    ap.add_argument("--no_repeat_ngram_size", type=int, default=0)
    ap.add_argument("--subset", type=int, default=None, help="use first N examples")
    ap.add_argument("--summac", action="store_true", help="also compute SummaC factuality")
    ap.add_argument("--tokenizer_override", type=str, default=None,
                    help="If set, use this tokenizer path instead of the one saved in the checkpoint")
    ap.add_argument("--out", type=str, default="xsum_moe_preds.jsonl")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- replace your load line with:x ---
    ns = _namespace_from_ckpt(args.ckpt)
    lit = LitSeq2Seq.load_from_checkpoint(args.ckpt, map_location=device, args=ns)
    lit.eval().to(device)

    if args.tokenizer_override:
        lit.tokenizer = lit.tokenizer.from_pretrained(args.tokenizer_override, use_fast=True)
        if lit.tokenizer.pad_token_id is None:
            lit.tokenizer.pad_token = lit.tokenizer.eos_token or lit.tokenizer.unk_token

    tok = lit.tokenizer

    # Data
    ds = load_dataset(args.dataset, split=args.split)
    if args.subset:
        ds = ds.select(range(min(args.subset, len(ds))))
    n = len(ds)
    print(f"Evaluating checkpoint {args.ckpt} on {args.dataset}/{args.split} — {n} examples")

    docs = ds["document"]
    refs = ds["summary"]

    # Tokenize in batches, then greedy-generate
    preds = []
    for i in trange(0, n, args.bs):
        batch_docs = docs[i:i + args.bs]
        enc = tok(
            batch_docs,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_source_len
        ).to(device)

        with torch.no_grad():
            batch_preds = greedy_generate_batch(
                lit,
                input_ids=enc["input_ids"],
                max_new_tokens=args.max_new_tokens,
                no_repeat_ngram_size=args.no_repeat_ngram_size,
                eos_token_id=tok.eos_token_id,
            )
        preds.extend(batch_preds)

    # ---- Metrics ----
    rouge = evaluate.load("rouge")
    rouge_res = rouge.compute(
        predictions=[sentencize_for_rouge(p) for p in preds],
        references=[sentencize_for_rouge(r) for r in refs],
        use_stemmer=True,
    )

    bleu = sacrebleu.corpus_bleu(preds, [refs]).score

    P, R, F1 = bertscore(
        preds, refs, lang="en", rescale_with_baseline=True,
        device=device.type if device.type == "cuda" else "cpu"
    )
    bert_res = {
        "bertscore_P": float(P.mean()),
        "bertscore_R": float(R.mean()),
        "bertscore_F1": float(F1.mean())
    }

    comp = np.mean([len(p.split()) / max(1, len(d.split())) for p, d in zip(preds, docs)])

    ext_vals = []
    for p, d in zip(preds, docs):
        d_set = set(content_tokens(d))
        s_tokens = content_tokens(p)
        if len(s_tokens) == 0:
            ext_vals.append(0.0)
        else:
            overlap = sum(1 for w in s_tokens if w in d_set)
            ext_vals.append(overlap / len(s_tokens))
    extractiveness = float(np.mean(ext_vals))

    results = {
        "rouge1": rouge_res.get("rouge1", 0.0),
        "rouge2": rouge_res.get("rouge2", 0.0),
        "rougeL": rouge_res.get("rougeL", 0.0),
        "rougeLsum": rouge_res.get("rougeLsum", 0.0),
        "bleu": bleu / 100.0,
        **bert_res,
        "compression_ratio": float(comp),
        "extractiveness": extractiveness,
    }

    if args.summac:
        dev_str = "cuda" if torch.cuda.is_available() else "cpu"
        sm = compute_summac_scores(docs, preds, device_str=dev_str, bs=args.bs)
        results.update(sm)
        for k, v in sm.items():
            print(f"{k}: {v:.3f}")

    print("\n=== Metrics ===")
    print(f"ROUGE-1:     {results['rouge1']*100:.2f}")
    print(f"ROUGE-2:     {results['rouge2']*100:.2f}")
    print(f"ROUGE-L:     {results['rougeL']*100:.2f}")
    print(f"ROUGE-Lsum:  {results['rougeLsum']*100:.2f}")
    print(f"BLEU:        {results['bleu']*100:.2f}")
    print(f"BERTScore F1:{results['bertscore_F1']*100:.2f}")
    print(f"Compression Ratio: {results['compression_ratio']:.3f}")
    print(f"Extractiveness:    {results['extractiveness']*100:.2f}%")

    # Save files
    with open(args.out, "w", encoding="utf-8") as f:
        for i, (d, r, p) in enumerate(zip(docs, refs, preds)):
            f.write(json.dumps(
                {"index": i, "document": d, "reference": r, "prediction": p},
                ensure_ascii=False
            ) + "\n")
    with open(args.out + ".metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {args.out} and {args.out}.metrics.json")

if __name__ == "__main__":
    main()
