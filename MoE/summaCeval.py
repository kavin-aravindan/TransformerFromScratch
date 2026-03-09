#!/usr/bin/env python3
import argparse, json, sys
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True, help="Path to predictions JSONL (with 'document' and 'prediction').")
    ap.add_argument("--bs", type=int, default=8, help="Batch size for SummaC.")
    ap.add_argument("--device", type=str, default=None, help="'cuda' or 'cpu' (auto if omitted).")
    args = ap.parse_args()

    # Read JSONL
    docs, sums = [], []
    with open(args.jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            obj = json.loads(line)
            d = obj.get("document", "")
            s = obj.get("prediction", "")
            docs.append(d if d is not None else "")
            sums.append(s if s is not None else "")

    # Device
    try:
        import torch
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    except Exception:
        device = args.device or "cpu"

    # NLTK sentence tokenizer (quietly ensure available)
    try:
        import nltk
        for pkg in ("punkt", "punkt_tab"):
            try:
                nltk.data.find(f"tokenizers/{pkg}")
            except LookupError:
                nltk.download(pkg, quiet=True)
    except Exception:
        pass  # best-effort

    from summac.model_summac import SummaCConv
    conv = SummaCConv(models=["vitc"], bins="percentile", granularity="sentence",
                      nli_labels="e", device=device, start_file="default", agg="mean")

    out = conv.score(docs, sums, batch_size=args.bs)
    scores = out["scores"]
    mean_score = float(np.mean(scores)) if len(scores) else 0.0

    # Print ONLY the number
    print(f"{mean_score:.6f}")

if __name__ == "__main__":
    main()
