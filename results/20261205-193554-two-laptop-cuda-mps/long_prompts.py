"""Long-prompt check on the live CUDA + MPS cluster: chunked prefill (512-token chunks), large hops, drift.

Prompts are slices of the repo's own docs (about 600, 1500 and 3000 tokens) with a summarize instruction.
Each goes through the cluster's streaming chat API (temperature 0) to time the first token, and the
generated tokens are compared with transformers generate() on this laptop (FP16 CUDA, FP32 CPU), plain
greedy. Run from the repo root while the cluster is serving:
    python results/20261205-193554-two-laptop-cuda-mps/long_prompts.py
"""
import json
import os
import time
import urllib.request

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
API = "http://127.0.0.1:8000/v1/chat/completions"
N = 128
TARGETS = [600, 1500, 3000]
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

tok = AutoTokenizer.from_pretrained(MODEL)
corpus = "\n\n".join(open(os.path.join(ROOT, f), encoding="utf-8").read() for f in ("REPORT.md", "docs/REVIEW.md"))
corpus_ids = tok(corpus)["input_ids"]


def make_prompt(n_tokens):
    doc = tok.decode(corpus_ids[:n_tokens])
    return f"Summarize the following project notes in five short bullet points.\n\n{doc}"


def chat_ids(prompt):
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True)
    return list(ids["input_ids"] if hasattr(ids, "keys") else ids)


def cluster(prompt):
    body = json.dumps({"messages": [{"role": "user", "content": prompt}], "max_tokens": N, "temperature": 0,
                       "stream": True}).encode()
    t0 = time.time()
    first, text = None, ""
    with urllib.request.urlopen(urllib.request.Request(API, body, {"Content-Type": "application/json"}),
                                timeout=900) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            delta = json.loads(line[6:])["choices"][0]["delta"].get("content")
            if delta:
                first = first or time.time()
                text += delta
    return text, (first - t0) if first else None, time.time() - t0


def hf(model, device, prompt):
    x = torch.tensor([chat_ids(prompt)], device=device)
    out = model.generate(x, max_new_tokens=N, do_sample=False, repetition_penalty=1.0, top_k=None, top_p=None,
                         temperature=None, attention_mask=torch.ones_like(x))[0, x.shape[1]:]
    return tok.decode(out, skip_special_tokens=True)


def first_diff(a, b):
    ta, tb = tok(a)["input_ids"], tok(b)["input_ids"]
    d = next((i for i, (p, q) in enumerate(zip(ta, tb)) if p != q), None)
    return d if d is not None or len(ta) == len(tb) else min(len(ta), len(tb))


refs = {
    "hf_fp16_cuda": AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).to("cuda").eval(),
    "hf_fp32_cpu": AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval(),
}
rows = []
for n in TARGETS:
    p = make_prompt(n)
    n_in = len(chat_ids(p))
    text, ttft, total = cluster(p)
    n_out = len(tok(text)["input_ids"])
    row = {"target_tokens": n, "prompt_tokens": n_in, "prefill_chunks": -(-n_in // 512), "cluster": text,
           "ttft_s": round(ttft, 2) if ttft else None, "total_s": round(total, 2), "out_tokens": n_out,
           "decode_tok_s": round((n_out - 1) / (total - ttft), 1) if ttft and n_out > 1 else None}
    for name, m in refs.items():
        ref = hf(m, "cuda" if "cuda" in name else "cpu", p)
        row[name] = ref
        row[name + "_exact"] = ref == text
        row[name + "_first_diff_token"] = None if ref == text else first_diff(text, ref)
    rows.append(row)
    print(f"prompt {n_in:5d} tok ({row['prefill_chunks']} chunks): TTFT {row['ttft_s']} s, total {row['total_s']} s, "
          f"{n_out} out, {row['decode_tok_s']} tok/s | fp16 exact={row['hf_fp16_cuda_exact']} "
          f"(diff {row['hf_fp16_cuda_first_diff_token']}) fp32 exact={row['hf_fp32_cpu_exact']} "
          f"(diff {row['hf_fp32_cpu_first_diff_token']})", flush=True)

json.dump(rows, open(os.path.join(HERE, "long_prompts.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
