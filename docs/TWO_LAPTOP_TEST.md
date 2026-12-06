# Two-laptop test: NVIDIA (Windows) + Apple silicon (Mac)

This file is written so a coding agent (for example Claude Code) on either laptop can read it and guide
its user through the test. A human can follow it too.

**If you are an agent reading this:** you are helping one of the two teammates. Ask which laptop you are
on if it is not obvious (`uname -s` says `Darwin` on a Mac). Go one step at a time, run the verification
command after each step, and explain each command in a sentence or two. State plainly what is untested
(section 8). Never use the em dash character in anything you write. Do not push to `main`; if a code fix is
needed, make a branch and tell the user so the teammate who owns the repo can review it.

---

## 1. Goal

Run **one** LLM (Qwen2.5-0.5B-Instruct) split across two laptops on the same Wi-Fi:

- **Windows laptop with an NVIDIA GPU:** runs the coordinator and one worker on CUDA.
- **Mac with Apple silicon (M1 or newer):** runs one worker on MPS.

Success = the plan shows both workers holding layers, and a chat answer comes back. This has **never been
run on real separate machines or on a Mac before**, so errors are expected and useful.

## 2. What LANShard is (30-second version)

LANShard serves one model split across laptops with pipeline parallelism. Each worker holds a contiguous
block of decoder layers and their KV cache. Hidden states hop worker to worker over TCP. A coordinator does
the embedding, LM head, sampling and scheduling, profiles each device, and picks the split with a planner
that minimizes the slowest stage under each device's memory limit.

- Code: `lanshard/` (`coordinator.py`, `worker.py`, `app.py` control panel, `transport.py` wire format).
- Control port **29500** (fixed). Chat API on port **8000**. Data ports are **random**, so firewalls must
  allow the Python program, not one port.
- Wire format is raw bytes plus a dtype/shape header, so CUDA and MPS workers can talk with no protocol
  change. Workers compute in FP16 on CUDA and MPS.

## 3. Get the code (both laptops)

Use the branch `feature/mps-mixed-precision-app`: it has the MPS memory fix and the control panel.

**Mac:**
```bash
python3 --version          # needs 3.10 or newer
git clone -b feature/mps-mixed-precision-app https://github.com/EroNinja/lanshard
cd lanshard
python3 -m venv venv
source venv/bin/activate   # prompt should now start with (venv)
pip install -r requirements.txt
python -c "import torch, platform; print(platform.machine(), torch.__version__, torch.backends.mps.is_available())"
```
Expected last line: `arm64 <version> True`.
- `x86_64`: this Python is Intel (Rosetta). Install the arm64 Python from python.org and redo the venv.
- `False` with `arm64`: macOS too old for MPS (needs 12.3+) or a broken torch install.
- `git` asks to install developer tools: accept, then rerun the clone.

**Windows** (skip if already set up):
```powershell
git clone -b feature/mps-mixed-precision-app https://github.com/EroNinja/lanshard
cd lanshard
python -m venv venv
venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```
Must print `True`. The trap: plain `pip install -r requirements.txt` on Windows installs a CPU-only torch.
If it prints `False`, run `pip uninstall -y torch` and the cu124 line again.

If the repo is already cloned: `git fetch` then `git switch feature/mps-mixed-precision-app`.

## 4. Network (most failures happen here)

1. Put **both laptops on one phone hotspot.** Campus Wi-Fi usually has client isolation (laptops cannot
   reach each other).
2. Find the IPs:
   - Windows: `ipconfig`, section "Wireless LAN adapter Wi-Fi", line "IPv4 Address".
   - Mac: `ipconfig getifaddr en0`.
   Ignore addresses from VPNs, Docker, WSL or Tailscale (often `100.x`, `172.x` on vEthernet).
3. **Windows firewall:** when Windows asks whether to allow Python, tick **Private** networks and allow.
   Also set the hotspot network to Private (Settings > Network > Wi-Fi > the network > Private).
   If the prompt was dismissed earlier: Windows Security > Firewall > Allow an app > Python, tick Private.
4. **Mac firewall:** if macOS asks "accept incoming connections" for Python, click Allow.
5. Quick check from the Mac once the host is running (section 5): `nc -vz WIN_IP 29500` should say
   "succeeded".

## 5. Run it: control panel (recommended)

On **each** laptop, inside the activated venv:
```
python -m lanshard.app
```
A browser page opens at `http://localhost:7000`. The top row shows the detected device and Wi-Fi IP.

**Windows (host), first:**
1. Tab **Host**. Model `Qwen/Qwen2.5-0.5B-Instruct`. Workers to wait for: **2**. Keep "Also run a worker
   on this laptop" ticked.
2. **Memory cap: 1.1 GB.** Without a cap the whole model fits on the NVIDIA GPU and the planner may give
   the Mac zero layers. With 1.1 GB, on an RTX 4060 laptop it measured 8 of 24 layers on the GPU, so the
   Mac gets 16.
3. Check the address picker shows the Wi-Fi IP, then **Start host**.

**Mac (join), second:**
1. Tab **Join**. Type the Windows Wi-Fi IP (or press **Find host**; some hotspots block this broadcast).
2. Press **Test**: it should say the address is reachable. Device should be `mps` (auto-selected).
3. **Join host.** The panel sets `PYTORCH_ENABLE_MPS_FALLBACK=1` for MPS workers automatically.

First run downloads the model (about 1 GB) on **each** laptop, then each worker is profiled for about
15 s, one at a time. The Cluster card then shows the layer bar and table, and the phase turns "serving".
Type a question in Chat.

## 6. Run it: command line (fallback, same result)

Replace `WIN_IP` and `MAC_IP` with the real addresses.
```
# Windows terminal 1: coordinator
python -m lanshard.coordinator --model Qwen/Qwen2.5-0.5B-Instruct --workers 2 --advertise WIN_IP
# Windows terminal 2: NVIDIA worker
python -m lanshard.worker --coordinator WIN_IP:29500 --node-id rtx --device cuda --advertise WIN_IP --mem-limit-gb 1.1
# Mac terminal
PYTORCH_ENABLE_MPS_FALLBACK=1 python -m lanshard.worker --coordinator WIN_IP:29500 --node-id mac --device mps --advertise MAC_IP
```
What the parts mean: `--workers 2` makes the coordinator wait for two workers before planning;
`--advertise` is the address the other laptop should use to reach this one (needed because laptops often
have several network adapters); `--node-id` is just a name; `--mem-limit-gb` caps how much memory the
worker reports, which forces a real split; `PYTORCH_ENABLE_MPS_FALLBACK=1` lets any operator MPS lacks
run on the CPU instead of crashing.

Check: `http://localhost:8000/status` on Windows lists `rtx` and `mac` with layer ranges. From the Mac:
```bash
curl http://WIN_IP:8000/v1/chat/completions -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"Explain pipeline parallelism in two sentences."}],"max_tokens":64}'
```

## 7. Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| Join/Test: "No answer from ...:29500" | Windows firewall or client isolation. Section 4 steps 1 and 3. |
| Join/Test: "answered but nothing listens" | Host not started yet, or it crashed. Check the coordinator log on the Windows panel. |
| Coordinator: "timed out waiting for rtt reports" | Workers cannot reach each other's random data ports: firewall on either laptop. |
| Plan shows only `rtx`, Mac "given no layers" | Cap too high. Stop, set the cap to 1.0 or 0.9, start again. |
| Mac worker: error naming an operator "not implemented for MPS" | Make sure `PYTORCH_ENABLE_MPS_FALLBACK=1` is set (the panel does it). Copy the full traceback. |
| Mac worker killed or the Mac freezes | Memory overcommit (no clean error without a cap). Set a cap on the Mac too, for example 4 GB. |
| Wrong IP in "advertise" | VPN or Docker adapter picked. Choose the Wi-Fi address in the picker, or turn the VPN off. |
| Model download fails | Network or Hugging Face rate limit. Retry; the download resumes. |
| Panel: "port ... already in use" | An old coordinator is still running. Close old terminals or reboot the panel. |
| Worker prints a ConnectionResetError traceback after the host stops | Known and harmless: the worker exits noisily when the coordinator goes away. |

When something fails, collect: the full error text, the worker log (the panel's Processes card), the
output of the section 3 verify command, and the macOS version (`sw_vers`).

## 8. Honest status (what is and is not tested)

Tested on one Windows laptop (RTX 4060, torch 2.13 + CUDA 12.6): the full test suite (47 passed), the
control panel with an RTX worker plus a CPU worker joined over the Wi-Fi IP, a 16/8 split, streaming chat.

**Never tested:**
- Since run on a Mac (2026-12-05, M1 Pro, see `results/20261205-*`): every operator in decode and
  chunked prefill, live re-splits including the `torch.mps.empty_cache()` release path. Still untested:
  whether the freed memory returns to the OS, unified-memory accounting accuracy (the worker reports
  66% of free RAM as usable), Apple chip detection in the panel.
- Two physically separate machines over real Wi-Fi.
- Whether CUDA and MPS FP16 kernels give the same tokens. CPU-only tests suggest mixing devices adds no
  error beyond FP16 rounding, but real kernels were not exercised.
- Find host (UDP broadcast) between two laptops.

## 9. Evidence to record when it works

1. Screenshot of the Windows panel's Cluster card (both nodes, layer ranges, per-layer times).
2. Screenshot of a chat answer.
3. Save `http://localhost:8000/status` from Windows as `status.json`.
4. Note: Mac chip and RAM, macOS version, torch version on both, the memory cap used, the split, and
   the "first text after ... s" time shown under the chat answer.
5. Anything that broke and how it was fixed.
