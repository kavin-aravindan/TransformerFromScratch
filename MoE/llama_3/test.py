#!/usr/bin/env python3
# eval_llama_lora_greedy_chatfmt_leftpad_fixed.py
import argparse, json, os, re, numpy as np
from typing import List

import torch
from datasets import load_dataset
import evaluate, sacrebleu
from bert_score import score as bertscore
from tqdm.auto import tqdm

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# ===== Training-matched prompt (exact same header tokens & truncation) =====
SYSTEM_MSG = "You are a helpful AI assistant specialized in summarization. Generate concise, one-sentence summaries."
def format_instruction_prompt(document: str) -> str:
    # match training: truncate to LAST 400 words before building the prompt
    words = document.split()
    if len(words) > 400:
        document = " ".join(words[-400:])
    return (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"{SYSTEM_MSG}<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        "Summarize the following article in one sentence:\n\n"
        f"{document}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )

# ===== Tiny utils (same metrics as T5 script) =====
def sentencize_for_rouge(t: str) -> str:
    return "\n".join(re.split(r"(?<=[.!?])\s+", t.strip()))

def content_tokens(s: str):
    return [w.lower() for w in re.findall(r"\b\w+\b", s.lower())]

def compute_summac_scores(docs, sums, device_str="cuda", bs=8):
    try:
        import nltk
        for pkg in ("punkt", "punkt_tab"):
            try:
                nltk.data.find(f"tokenizers/{pkg}")
            except LookupError:
                nltk.download(pkg, quiet=True)
    except Exception:
        pass
    from summac.model_summac import SummaCConv
    docs = list(docs); sums = list(sums)
    conv = SummaCConv(models=["vitc"], bins="percentile", granularity="sentence",
                      nli_labels="e", device=device_str, start_file="default", agg="mean")
    out = conv.score(docs, sums, batch_size=bs)
    return {"summac_conv": float(np.mean(out["scores"]))}

# ===== Manual LEFT padding (robust, no warnings) =====
def left_pad_tokenize(tok, texts: List[str], max_length: int, pad_id: int):
    # tokenize without padding; then left-pad ourselves
    enc = tok(
        texts,
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
        padding=False,
        return_attention_mask=True,
    )
    ids_list = enc["input_ids"]
    attn_list = enc["attention_mask"]  # all ones per row (no padding yet)

    maxlen = max(len(x) for x in ids_list) if ids_list else 0
    B = len(ids_list)
    input_ids = torch.full((B, maxlen), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((B, maxlen), dtype=torch.long)

    for i, (ids, attn) in enumerate(zip(ids_list, attn_list)):
        L = len(ids)
        input_ids[i, -L:] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, -L:] = 1

    return input_ids, attention_mask

def main():
    ap = argparse.ArgumentParser()
    # model / adapters
    ap.add_argument("--base_model", default="meta-llama/Llama-3.2-1B-Instruct")
    ap.add_argument("--adapter_dir", required=True)
    ap.add_argument("--load_in_4bit", action="store_true", default=True)

    # data / decoding
    ap.add_argument("--dataset", default="EdinburghNLP/xsum")
    ap.add_argument("--split", default="test")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max_source_len", type=int, default=1024)  # training used 1024 cap
    ap.add_argument("--max_new_tokens", type=int, default=62)
    ap.add_argument("--no_repeat_ngram_size", type=int, default=3)
    ap.add_argument("--subset", type=int, default=None)

    # metrics / output
    ap.add_argument("--summac", action="store_true")
    ap.add_argument("--skip_bertscore", action="store_true")
    ap.add_argument("--out", default="xsum_llama_preds.jsonl")
    args = ap.parse_args()

    # small speed toggles
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=False, enable_mem_efficient=True)
    except Exception:
        pass

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_dtype = (torch.bfloat16
                     if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
                     else torch.float16)

    # ---- tokenizer
    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
        tok.pad_token_id = tok.eos_token_id
    # We will enforce left padding manually, so padding_side here is irrelevant
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id

    # ---- base model (+ 4-bit) and attach LoRA ----
    if args.load_in_4bit:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        base = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            quantization_config=bnb,
            device_map="auto",
            torch_dtype=compute_dtype,
            trust_remote_code=True,
        )
    else:
        base = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            device_map="auto",
            torch_dtype=compute_dtype,
            trust_remote_code=True,
        )
    base.config.pad_token_id = pad_id

    model = PeftModel.from_pretrained(base, args.adapter_dir)
    model.eval()

    # ---- data ----
    ds = load_dataset(args.dataset, split=args.split)
    if args.subset: ds = ds.select(range(min(args.subset, len(ds))))
    n = len(ds)
    docs = ds["document"]
    refs = ds["summary"]

    # ---- generation (greedy only) with strict left padding; slice after width ----
    preds = []
    bar = tqdm(total=n, desc="Decoding", unit="ex")

    for i in range(0, n, args.bs):
        batch_docs = docs[i:i+args.bs]
        prompts = [format_instruction_prompt(d) for d in batch_docs]

        # manual left padding ensures no warnings and correct KV-cache behavior
        input_ids, attention_mask = left_pad_tokenize(
            tok, prompts, max_length=args.max_source_len, pad_id=pad_id
        )
        input_ids = input_ids.to(model.device)
        attention_mask = attention_mask.to(model.device)

        with torch.no_grad():
            gen_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                num_beams=1,
                no_repeat_ngram_size=args.no_repeat_ngram_size,
                eos_token_id=eos_id,
                pad_token_id=pad_id,
            )

        # With LEFT padding, new tokens begin at the fixed width
        cut = input_ids.size(1)
        batch_out = [tok.decode(gen_ids[r, cut:], skip_special_tokens=True).strip()
                     for r in range(gen_ids.size(0))]
        preds.extend(batch_out)
        bar.update(len(batch_docs))
    bar.close()

    # ---- metrics ----
    rouge = evaluate.load("rouge")
    rouge_res = rouge.compute(
        predictions=[sentencize_for_rouge(p) for p in preds],
        references=[sentencize_for_rouge(r) for r in refs],
        use_stemmer=True,
    )
    bleu = sacrebleu.corpus_bleu(preds, [refs]).score

    if not args.skip_bertscore:
        P, R, F1 = bertscore(
            preds, refs, lang="en", rescale_with_baseline=True,
            device=("cuda" if torch.cuda.is_available() else "cpu")
        )
        bert_res = {
            "bertscore_P": float(P.mean()),
            "bertscore_R": float(R.mean()),
            "bertscore_F1": float(F1.mean()),
        }
    else:
        bert_res = {"bertscore_P": None, "bertscore_R": None, "bertscore_F1": None}

    comp = float(np.mean([len(p.split()) / max(1, len(d.split())) for p, d in zip(preds, docs)]))
    ext_vals = []
    for p, d in zip(preds, docs):
        d_set = set(content_tokens(d)); s_tokens = content_tokens(p)
        ext_vals.append(0.0 if len(s_tokens)==0 else sum(1 for w in s_tokens if w in d_set)/len(s_tokens))
    extractiveness = float(np.mean(ext_vals))

    results = {
        "rouge1": rouge_res.get("rouge1", 0.0),
        "rouge2": rouge_res.get("rouge2", 0.0),
        "rougeL": rouge_res.get("rougeL", 0.0),
        "rougeLsum": rouge_res.get("rougeLsum", 0.0),
        "bleu": bleu / 100.0,
        **bert_res,
        "compression_ratio": comp,
        "extractiveness": extractiveness,
    }

    print("\n=== Metrics ===")
    print(f"ROUGE-1:   {results['rouge1']*100:.2f}")
    print(f"ROUGE-2:   {results['rouge2']*100:.2f}")
    print(f"ROUGE-L:   {results['rougeL']*100:.2f}")
    print(f"ROUGE-Lsum:{results['rougeLsum']*100:.2f}")
    print(f"BLEU:      {results['bleu']*100:.2f}")
    if not args.skip_bertscore:
        print(f"BERTScore F1: {results['bertscore_F1']*100:.2f}")
    print(f"Compression Ratio: {results['compression_ratio']:.3f}")
    print(f"Extractiveness:    {results['extractiveness']*100:.2f}%")

    with open(args.out, "w", encoding="utf-8") as f:
        for k, (d, r, p) in enumerate(zip(docs, refs, preds)):
            f.write(json.dumps({"index": k, "document": d, "reference": r, "prediction": p},
                               ensure_ascii=False) + "\n")
    with open(args.out + ".metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {args.out} and {args.out}.metrics.json")


if __name__ == "__main__":
    main()
