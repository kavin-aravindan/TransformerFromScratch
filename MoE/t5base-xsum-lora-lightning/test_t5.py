import argparse, re, json, numpy as np
from tqdm import trange
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import evaluate, sacrebleu
from bert_score import score as bertscore
from peft import PeftModel

def sentencize_for_rouge(t: str) -> str:
    # ROUGE-Lsum expects newlines between sentences
    return "\n".join(re.split(r"(?<=[.!?])\s+", t.strip()))

def content_tokens(s: str):
    return [w.lower() for w in re.findall(r"\b\w+\b", s.lower())]

def compute_summac_scores(docs, sums, device_str="cuda", bs=8):
    import numpy as np
    # Ensure NLTK resources for sentence splitting (needed by SummaC)
    try:
        import nltk
        for pkg in ("punkt", "punkt_tab"):
            try:
                nltk.data.find(f"tokenizers/{pkg}")
            except LookupError:
                nltk.download(pkg, quiet=True)
    except Exception as e:
        print(f"[WARN] NLTK setup issue: {e} (will still try SummaC)")

    from summac.model_summac import SummaCConv, SummaCZS

    docs = list(docs)
    sums = list(sums)

    # Try Conv (recommended), fall back to ZS
    conv = SummaCConv(
        models=["vitc"],
        bins="percentile",
        granularity="sentence",
        nli_labels="e",
        device=device_str,
        start_file="default",
        agg="mean",
    )
    out = conv.score(docs, sums, batch_size=bs)  # POSITIONAL args per repo
    scores = out["scores"]
    return {"summac_conv": float(np.mean(scores))}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default="EdinburghNLP/xsum")
    ap.add_argument("--split", type=str, default="test")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max_source_len", type=int, default=512)
    ap.add_argument("--max_new_tokens", type=int, default=62)
    ap.add_argument("--subset", type=int, default=None, help="use first N examples")
    ap.add_argument("--summac", action="store_true", help="also compute SummaC factuality")
    ap.add_argument("--base_model", type=str, default="google-t5/t5-base")
    ap.add_argument("--tokenizer_dir", type=str, default="t5base-xsum-lora-lightning/")
    ap.add_argument("--adapter_dir", type=str, default="t5base-xsum-lora-lightning/peft_adapter")
    ap.add_argument("--out", type=str, default="xsum_t5base_preds.jsonl")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir or args.base_model, use_fast=True)

    base = AutoModelForSeq2SeqLM.from_pretrained(args.base_model)
    if args.adapter_dir:
        model = PeftModel.from_pretrained(base, args.adapter_dir)
    else:
        model = base
    model = model.to(device).eval()

    ds = load_dataset(args.dataset, split=args.split)
    if args.subset:
        ds = ds.select(range(min(args.subset, len(ds))))
    n = len(ds)
    print(f"Running {args.base_model} on {args.dataset}/{args.split} — {n} examples")

    docs = ds["document"]
    refs = ds["summary"]
    preds = []

    for i in trange(0, n, args.bs):
        batch_docs = docs[i:i+args.bs]
        batch_docs = [("summarize: " + d) for d in batch_docs]
        enc = tok(
            batch_docs,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_source_len
        ).to(device)

        # --- Greedy decoding ---
        with torch.no_grad():
            out = model.generate(
                **enc,
                do_sample=False,          # disable sampling
                num_beams=1,              # no beam search
                max_new_tokens=args.max_new_tokens,
                no_repeat_ngram_size=3
            )
        preds.extend(tok.batch_decode(out, skip_special_tokens=True))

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
        "bleu": bleu / 100.0,  # normalize to 0-1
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
    print(f"ROUGE-1:   {results['rouge1']*100:.2f}")
    print(f"ROUGE-2:   {results['rouge2']*100:.2f}")
    print(f"ROUGE-L:   {results['rougeL']*100:.2f}")
    print(f"ROUGE-Lsum:{results['rougeLsum']*100:.2f}")
    print(f"BLEU:      {results['bleu']*100:.2f}")
    print(f"BERTScore F1: {results['bertscore_F1']*100:.2f}")
    print(f"Compression Ratio: {results['compression_ratio']:.3f}")
    print(f"Extractiveness:    {results['extractiveness']*100:.2f}%")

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
