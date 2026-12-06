import json, os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
from lanshard.cluster import local_cluster
from lanshard.coordinator import DriftConfig
HERE = os.path.dirname(os.path.abspath(__file__))
p = json.load(open(os.path.join(HERE, "prompt.json"))); refs = json.load(open(os.path.join(HERE, "refs.json")))
log_dir = os.path.join(HERE, "mac_only_logs")
with local_cluster("Qwen/Qwen2.5-0.5B-Instruct", [{"node_id": "mps-a"}, {"node_id": "mps-b"}], drift=DriftConfig(enabled=False),
                   log_dir=log_dir, profile_budget=3) as c:
    print("plan:", c.plans[c.active_version].summary())
    t0 = time.time()
    r = c.submit(p["prompt_ids"], max_new=100)
    out = r.future.result(timeout=300)
    dt = time.time() - t0
    prefill_mbs = [m for m in c.mb_records if m["kind"] == "prefill"]
print(f"{len(out)} tokens in {dt:.2f} s; prefill micro-batches: {[m['n_tok'] for m in prefill_mbs]}")
ref = refs["mps"]["ids"]
out_trim = [t for t in out]
div = next((i for i, (x, y) in enumerate(zip(out_trim, ref)) if x != y), None)
same = out_trim[:len(ref)] == ref
print("matches HF reference:", same, "" if same else f"(first divergence at token {div})")
from transformers import AutoTokenizer
from lanshard.model_utils import resolve_model_dir
print("TEXT:", AutoTokenizer.from_pretrained(resolve_model_dir("Qwen/Qwen2.5-0.5B-Instruct")).decode(out, skip_special_tokens=True))
json.dump({"ids": out, "seconds": dt}, open(os.path.join(HERE, "mac_only_out.json"), "w"))
