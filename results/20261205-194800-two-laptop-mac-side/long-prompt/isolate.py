"""Run all 24 layers in one StageRunner: one-chunk vs two-chunk prefill, on MPS fp16 and CPU fp32."""
import json, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
import torch
from lanshard.model_utils import HeadModules, LayerLoader, Segment, StageRunner
HERE = os.path.dirname(os.path.abspath(__file__))
M = "Qwen/Qwen2.5-0.5B-Instruct"
ids = json.load(open(os.path.join(HERE, "prompt.json")))["prompt_ids"]
ref = json.load(open(os.path.join(HERE, "refs.json")))["mps"]["ids"]
P, N = len(ids), 68
L = LayerLoader(M); n = L.geom.num_layers

def run(dev, dt, chunks, rid):
    r = StageRunner(L.cfg, dev, dt); r.layers = L.load_layers(range(n), dev, dt); head = HeadModules(M, dev, dt)
    start, h = 0, None
    for c in chunks:
        seg = [Segment(rid, start, c, P + N + 1)]
        h = r.forward(head.embed_tokens(torch.tensor(ids[start:start + c])), seg, range(n)); start += c
    last = h[-1:].float().cpu()
    out = [int(head.logits(h[-1:]).argmax())]
    while len(out) < N:
        seg = [Segment(rid, P + len(out) - 1, 1, P + N + 1)]
        out.append(int(head.logits(r.forward(head.embed_tokens(torch.tensor([out[-1]])), seg, range(n))).argmax()))
    return out, last

res = {}
for dev, dt in (("mps", torch.float16), ("cpu", torch.float32)):
    for name, chunks in (("one-chunk", [P]), ("two-chunk", [512, P - 512])):
        out, last = run(dev, dt, chunks, 1)
        div = next((i for i, (x, y) in enumerate(zip(out, ref)) if x != y), None)
        res[(dev, name)] = last
        print(f"{dev:3} {str(dt).replace('torch.',''):8} {name:9}: " + ("matches HF reference" if div is None else f"diverges from HF at token {div}"))
    d = (res[(dev, 'one-chunk')] - res[(dev, 'two-chunk')]).abs().max().item()
    print(f"    {dev}: max |difference| in last-token hidden state, one- vs two-chunk: {d:.4g}")
