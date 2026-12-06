"""Build a ~800-token prompt from REPORT.md and compute HF greedy references (MPS fp16, CPU fp32)."""
import json, os, re, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import snapshot_download

OUT = os.path.dirname(os.path.abspath(__file__))
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
d = snapshot_download(MODEL, local_files_only=True, allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.model"])
tok = AutoTokenizer.from_pretrained(d)

report = open(os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")), "REPORT.md"), encoding="utf-8").read()
sec = report[report.index("## 2. System"):]
words = sec.split()
# grow the excerpt until the chat-formatted prompt is ~800 tokens
q = "\n\nQuestion: In three sentences, what does the coordinator do and what does each worker do?"
lo, hi = 50, len(words)
while lo < hi:
    mid = (lo + hi + 1) // 2
    ids = tok.apply_chat_template([{"role": "user", "content": " ".join(words[:mid]) + q}], add_generation_prompt=True, tokenize=True)
    ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
    if len(ids) <= 800: lo = mid
    else: hi = mid - 1
content = " ".join(words[:lo]) + q
ids = tok.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True, tokenize=True)
ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
print("prompt tokens:", len(ids))
json.dump({"messages": [{"role": "user", "content": content}], "prompt_ids": ids}, open(os.path.join(OUT, "prompt.json"), "w"))

refs = {}
for dev, dt in (("mps", torch.float16), ("cpu", torch.float32)):
    m = AutoModelForCausalLM.from_pretrained(d, dtype=dt).to(dev).eval()
    t0 = time.time()
    out = m.generate(torch.tensor([ids], device=dev), max_new_tokens=100, do_sample=False, repetition_penalty=1.0, top_k=None, top_p=None, temperature=None)
    gen = out[0, len(ids):].tolist()
    refs[dev] = {"ids": gen, "text": tok.decode(gen, skip_special_tokens=True), "s": round(time.time() - t0, 2)}
    print(f"\n== HF {dev} {dt} ({refs[dev]['s']} s, {len(gen)} tokens)\n{refs[dev]['text']}")
    del m
    if dev == "mps": torch.mps.empty_cache()
json.dump(refs, open(os.path.join(OUT, "refs.json"), "w"))
a, b = refs["mps"]["ids"], refs["cpu"]["ids"]
div = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
print("\nHF mps vs cpu:", "identical" if a == b else f"diverge at token {div}")
