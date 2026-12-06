"""Mixed-precision checks for pipelines that mix devices (for example CUDA + MPS + CPU laptops).

Three things are checked on the tiny model, all on CPU:
  1. the wire format moves FP16, BF16 and FP32 tensors byte for byte;
  2. an all-FP32 three-stage pipeline gives exactly the tokens of stock ``transformers`` in FP32;
  3. a mixed FP16 + FP32 + FP16 pipeline (like a GPU laptop, a CPU laptop and a Mac) runs, produces
     every token over three stages, and starts with the FP32 reference's first token. Where it then
     diverges from FP32 is printed, not asserted: it comes from FP16 rounding and moves with the cut
     points the profiler picks (seen at token 90 locally and at 12 and later in two CI runs of one commit).

Real CUDA and MPS kernels are not exercised here.
"""

import json

import pytest
import torch

from lanshard.model_utils import LayerLoader
from lanshard.transport import pack, unpack_tensor

PROMPT = list(range(5, 45))
MAX_NEW = 200
KV_BUDGET = 4096
OVERHEAD_GB = 0.01
MIN_AGREE_FP16 = 1  # the first token must match; later FP16 divergence depends on the cut points


# ------------------------------------------------------------------ wire format
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_wire_round_trip_is_byte_exact(dtype):
    torch.manual_seed(0)
    x = torch.randn(3, 7, 64).to(dtype)
    x[0, 0, :4] = torch.tensor([float("inf"), float("-inf"), 0.0, -0.0]).to(dtype)
    hb, payload = pack({"k": 1}, x)
    header = json.loads(hb.decode())
    y = unpack_tensor(header, bytearray(payload))
    assert y.dtype == dtype and list(y.shape) == [3, 7, 64]
    assert header["k"] == 1
    assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))


def test_wire_round_trip_from_non_contiguous():
    x = torch.randn(7, 3, 64, dtype=torch.float16).transpose(0, 1)  # not contiguous
    hb, payload = pack({}, x)
    y = unpack_tensor(json.loads(hb.decode()), bytearray(payload))
    assert torch.equal(x.contiguous().view(torch.uint8), y.view(torch.uint8))


# ------------------------------------------------------------------ pipelines
@pytest.fixture(scope="module")
def reference(tiny_model):
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(tiny_model, dtype=torch.float32).eval()
    out = hf.generate(
        torch.tensor([PROMPT]),
        max_new_tokens=MAX_NEW,
        min_new_tokens=MAX_NEW,
        do_sample=False,
        attention_mask=torch.ones(1, len(PROMPT), dtype=torch.long),
    )
    return out[0, len(PROMPT) :].tolist()


def _limit_gb(model, cap_layers):
    """Advertised memory that holds exactly ``cap_layers`` FP32 layers, so 3 workers x 3 layers must all be used."""
    g = LayerLoader(model)
    per = g.layer_param_bytes(0, torch.float32) + g.geom.kv_bytes_per_token_per_layer(torch.float32) * KV_BUDGET
    return OVERHEAD_GB + (cap_layers + 0.5) * per / (1 << 30)


def _run(model, dtypes, wire):
    from lanshard.cluster import local_cluster
    from lanshard.coordinator import DriftConfig, SchedulerConfig

    lim = _limit_gb(model, 3)
    workers = [
        {"node_id": f"w{i + 1}", "device": "cpu", "dtype": dt, "wire_dtype": wire, "mem_limit_gb": lim}
        for i, dt in enumerate(dtypes)
    ]
    with local_cluster(
        model,
        workers,
        sched=SchedulerConfig(kv_token_budget=KV_BUDGET),
        drift=DriftConfig(enabled=False),
        coord_netem=None,
        profile_budget=1,
        overhead_gb=OVERHEAD_GB,
        device="cpu",
        wire_dtype=wire,
    ) as c:
        stages = c.status()["plan"]["stages"]
        toks = list(c.submit(PROMPT, max_new=MAX_NEW, ignore_eos=True).future.result(timeout=300))[:MAX_NEW]
    return stages, toks


def _first_divergence(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)


def test_all_fp32_three_stage_pipeline_matches_reference(tiny_model, reference):
    stages, toks = _run(tiny_model, ["float32"] * 3, "float32")
    assert len(stages) == 3, stages
    assert len(toks) == MAX_NEW
    assert toks == reference, f"first divergence at token {_first_divergence(toks, reference)}"


def test_mixed_fp16_fp32_pipeline_runs_and_agrees_early(tiny_model, reference):
    stages, toks = _run(tiny_model, ["float16", "float32", "float16"], "float16")
    assert len(stages) == 3, stages
    assert len(toks) == MAX_NEW
    div = _first_divergence(toks, reference)
    cuts = [(s["node_id"], s["start"], s["end"]) for s in stages]
    print(f"mixed FP16+FP32+FP16 {cuts}: first divergence from FP32 reference at token {div}")
    assert div is None or div >= MIN_AGREE_FP16
