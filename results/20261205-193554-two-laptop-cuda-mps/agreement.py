"""Greedy token agreement: the live CUDA + MPS cluster vs stock transformers on one machine.

Sends each prompt to the cluster's chat API (temperature 0) and compares the generated tokens with
transformers generate() on this laptop in FP16 on CUDA and in FP32 on CPU. Run from the repo root
while the cluster is serving:  python results/20261205-193554-two-laptop-cuda-mps/agreement.py
"""
import json
import os
import time
import urllib.request

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
API = "http://127.0.0.1:8000/v1/chat/completions"
N = 64
PROMPTS = [
    "Explain pipeline parallelism in two sentences.",
    "What is the capital of Australia, and why is it not Sydney?",
    "Write a haiku about a laptop overheating.",
    "List three differences between TCP and UDP.",
    "What is 17 times 23? Show the steps.",
    "Give a one-paragraph summary of how a transformer decoder layer works.",
    "Translate 'the model is split across two laptops' into Spanish and French.",
    "Why does unified memory matter for running language models on a Mac?",
]

tok = AutoTokenizer.from_pretrained(MODEL)


def ids_for(prompt):
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=True)
    return list(ids["input_ids"] if hasattr(ids, "keys") else ids)


def cluster(prompt):
    body = json.dumps({"messages": [{"role": "user", "content": prompt}], "max_tokens": N, "temperature": 0}).encode()
    t0 = time.time()
    r = json.loads(urllib.request.urlopen(urllib.request.Request(API, body, {"Content-Type": "application/json"}),
                                          timeout=300).read())
    return r["choices"][0]["message"]["content"], time.time() - t0, r["usage"]["completion_tokens"]


def hf(model, device, prompt):
    x = torch.tensor([ids_for(prompt)], device=device)
    # plain greedy: Qwen's generation_config sets repetition_penalty 1.1, which HF applies even with
    # do_sample=False; LANShard has no repetition penalty
    out = model.generate(x, max_new_tokens=N, do_sample=False, repetition_penalty=1.0, top_k=None, top_p=None,
                         temperature=None, attention_mask=torch.ones_like(x))[0, x.shape[1]:]
    return tok.decode(out, skip_special_tokens=True)


def first_diff(a, b):
    ta, tb = tok(a)["input_ids"], tok(b)["input_ids"]
    return next((i for i, (p, q) in enumerate(zip(ta, tb)) if p != q), None if len(ta) == len(tb) else min(len(ta), len(tb)))


refs = {
    "hf_fp16_cuda": AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16).to("cuda").eval(),
    "hf_fp32_cpu": AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval(),
}
rows = []
for p in PROMPTS:
    text, secs, ntok = cluster(p)
    row = {"prompt": p, "cluster": text, "cluster_s": round(secs, 2), "cluster_tokens": ntok}
    for name, m in refs.items():
        ref = hf(m, "cuda" if "cuda" in name else "cpu", p)
        row[name] = ref
        row[name + "_exact"] = ref == text
        row[name + "_first_diff_token"] = None if ref == text else first_diff(text, ref)
    rows.append(row)
    print(f"{p[:50]:50s} fp16 exact={row['hf_fp16_cuda_exact']!s:5s} fp32 exact={row['hf_fp32_cpu_exact']!s:5s} "
          f"{ntok} tok in {secs:.2f}s", flush=True)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agreement.json")
json.dump(rows, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
for name in refs:
    print(f"{name}: {sum(r[name + '_exact'] for r in rows)}/{len(rows)} exact")
