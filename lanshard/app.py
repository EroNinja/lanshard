"""Local control panel: ``python -m lanshard.app`` opens http://localhost:7000.

Host starts a coordinator (and optionally a worker) on this laptop; Join starts a worker that connects
to a host. The page shows the detected device and Wi-Fi IP, the live layer plan and a chat box.

Stdlib only (plus psutil, already a dependency). The coordinator and workers run as child processes,
exactly as the CLI would start them, so their logs show in the page and Stop kills them cleanly.
This process never imports torch: device detection runs in a short child process, so the panel holds
no GPU memory that the worker needs.
"""
from __future__ import annotations

import argparse
import atexit
import collections
import ipaddress
import json
import os
import platform
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional

import psutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.html")
CONTROL_PORT = 29500
DISCOVERY_PORT = 29499
MODELS = ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"]

# ----------------------------------------------------------------------------- detection
_PROBE = r"""
import json, platform, shutil, subprocess, psutil, torch
vm = psutil.virtual_memory()
d = {"torch": torch.__version__, "torch_cuda": torch.version.cuda, "os": platform.system(),
     "machine": platform.machine(), "ram_total": vm.total, "ram_free": vm.available, "warnings": []}
if torch.cuda.is_available():
    free, total = torch.cuda.mem_get_info(0)
    d.update(kind="cuda", name=torch.cuda.get_device_name(0), mem_total=total, mem_free=free)
elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
    chip = "Apple silicon"
    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                              timeout=5).stdout.strip() or chip
    except Exception:
        pass
    d.update(kind="mps", name=chip + " GPU (MPS)", mem_total=vm.total, mem_free=int(vm.available * 0.66))
else:
    d.update(kind="cpu", name=platform.processor() or platform.machine() or "CPU", mem_total=vm.total,
             mem_free=int(vm.available * 0.8))
    if shutil.which("nvidia-smi") and not torch.version.cuda:
        d["warnings"].append("An NVIDIA GPU is present but this PyTorch is CPU-only. Reinstall with: "
                             "pip install torch --index-url https://download.pytorch.org/whl/cu124")
    elif shutil.which("nvidia-smi"):
        d["warnings"].append("PyTorch has CUDA support but cannot see the GPU. Check the NVIDIA driver.")
    if platform.system() == "Darwin" and platform.machine() != "arm64":
        d["warnings"].append("This Mac (or this Python) is not Apple silicon, so MPS is unavailable. "
                             "On an M-series Mac, use an arm64 Python.")
print("PROBE" + json.dumps(d))
"""


def probe_device() -> Dict:
    try:
        r = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True, timeout=180,
                           encoding="utf-8", errors="replace")
        line = next((ln for ln in r.stdout.splitlines() if ln.startswith("PROBE")), None)
        if line:
            return json.loads(line[5:])
        return {"kind": "cpu", "name": "unknown", "error": (r.stderr or r.stdout)[-800:]}
    except Exception as e:  # torch missing or broken
        return {"kind": "cpu", "name": "unknown", "error": repr(e)}


def default_route_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


_WIFI = re.compile(r"wi-?fi|wlan|wireless|^en0$|airport", re.I)
_VIRTUAL = re.compile(r"vethernet|docker|wsl|vmware|virtualbox|vbox|hyper-v|tailscale|zerotier|utun|bridge|"
                      r"loopback|vpn|tun|tap|awdl|llw", re.I)


def lan_ips() -> List[Dict]:
    """IPv4 addresses of interfaces that are up, best guess for the Wi-Fi address first."""
    route = default_route_ip()
    stats = psutil.net_if_stats()
    out = []
    for name, addrs in psutil.net_if_addrs().items():
        if name in stats and not stats[name].isup:
            continue
        for a in addrs:
            if a.family != socket.AF_INET or a.address.startswith(("127.", "169.254.")):
                continue
            score = 0
            score += 4 if _WIFI.search(name) else 0
            score += 2 if a.address == route else 0
            score -= 6 if _VIRTUAL.search(name) else 0
            score -= 3 if ipaddress.ip_address(a.address) in ipaddress.ip_network("100.64.0.0/10") else 0
            out.append({"iface": name, "ip": a.address, "netmask": a.netmask, "score": score,
                        "wifi": bool(_WIFI.search(name))})
    out.sort(key=lambda r: -r["score"])
    return out


def broadcast_addresses() -> List[str]:
    addrs = {"255.255.255.255"}
    for r in lan_ips():
        if r["score"] < 0 or not r["netmask"]:
            continue
        try:
            addrs.add(str(ipaddress.ip_network(f"{r['ip']}/{r['netmask']}", strict=False).broadcast_address))
        except ValueError:
            pass
    return sorted(addrs)


# ----------------------------------------------------------------------------- child processes
class Proc:
    """A child process whose combined output is kept in a ring buffer for the page."""

    def __init__(self, name: str, args: List[str], env: Optional[Dict] = None):
        self.name, self.args = name, args
        self.lines: collections.deque = collections.deque(maxlen=500)
        self.lines.append("$ " + " ".join(args[1:]))
        full_env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""),
                        PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", **(env or {}))
        self.p = subprocess.Popen(args, cwd=ROOT, env=full_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", bufsize=1)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:  # text mode splits on \r too, so progress bars become lines
            line = line.rstrip()
            if line:
                self.lines.append(line)
        self.lines.append(f"[process exited with code {self.p.wait()}]")

    @property
    def alive(self) -> bool:
        return self.p.poll() is None

    def stop(self):
        if self.alive:
            self.p.terminate()
            try:
                self.p.wait(5)
            except subprocess.TimeoutExpired:
                self.p.kill()

    def view(self, n: int = 80) -> Dict:
        return {"alive": self.alive, "code": self.p.poll(), "args": self.args[1:], "log": list(self.lines)[-n:]}


class Panel:
    def __init__(self, http_port: int):
        self.http_port = http_port
        self.lock = threading.Lock()
        self.role: Optional[str] = None
        self.host_ip: Optional[str] = None
        self.model: Optional[str] = None
        self.n_workers = 0
        self.procs: Dict[str, Proc] = {}
        self.device: Optional[Dict] = None
        self._discovery: Optional[socket.socket] = None
        threading.Thread(target=self._probe, daemon=True).start()

    def _probe(self):
        self.device = probe_device()

    # -- helpers
    def api_base(self) -> Optional[str]:
        if self.role == "host":
            return f"http://127.0.0.1:{self.http_port}"
        if self.role == "join" and self.host_ip:
            return f"http://{self.host_ip}:{self.http_port}"
        return None

    def _worker_args(self, coordinator: str, node_id: str, advertise: str, device: str, mem_cap: float) -> List[str]:
        a = [sys.executable, "-m", "lanshard.worker", "--coordinator", coordinator, "--node-id", node_id,
             "--advertise", advertise, "--transport", "tcp"]
        if device and device != "auto":
            a += ["--device", device]
        if mem_cap and mem_cap > 0:
            a += ["--mem-limit-gb", f"{mem_cap:g}"]
        return a

    def _worker_env(self, device: str) -> Dict:
        kind = device if device and device != "auto" else (self.device or {}).get("kind")
        return {"PYTORCH_ENABLE_MPS_FALLBACK": "1"} if kind == "mps" else {}

    # -- actions
    def host(self, req: Dict) -> Dict:
        with self.lock:
            if self.role:
                return {"error": f"already running as {self.role}; press Stop first"}
            ip = req.get("advertise") or default_route_ip()
            model = (req.get("model") or MODELS[0]).strip()
            n = int(req.get("workers", 2))
            if n < 1:
                return {"error": "need at least 1 worker"}
            busy = [p for p in (CONTROL_PORT, self.http_port) if port_in_use(p)]
            if busy:
                return {"error": f"port {busy} already in use on this laptop; is another coordinator running?"}
            self.procs["coordinator"] = Proc("coordinator", [
                sys.executable, "-m", "lanshard.coordinator", "--model", model, "--workers", str(n),
                "--advertise", ip, "--port", str(CONTROL_PORT), "--http", str(self.http_port)])
            self.role, self.host_ip, self.model, self.n_workers = "host", ip, model, n
            if req.get("local_worker", True):
                time.sleep(1.0)  # let the control port open first
                dev = req.get("device", "auto")
                self.procs["worker"] = Proc("worker", self._worker_args(
                    f"{ip}:{CONTROL_PORT}", req.get("node_id") or short_host(), ip, dev,
                    float(req.get("mem_cap") or 0)), self._worker_env(dev))
            self._start_discovery()
            return {"ok": True}

    def join(self, req: Dict) -> Dict:
        with self.lock:
            if self.role:
                return {"error": f"already running as {self.role}; press Stop first"}
            host = (req.get("host_ip") or "").strip()
            if not host:
                return {"error": "enter the host's IP address (or press Find host)"}
            chk = check_reachable(host, CONTROL_PORT)
            if not chk["ok"]:
                return {"error": chk["message"]}
            ip = req.get("advertise") or default_route_ip()
            dev = req.get("device", "auto")
            self.procs["worker"] = Proc("worker", self._worker_args(
                f"{host}:{CONTROL_PORT}", req.get("node_id") or short_host(), ip, dev,
                float(req.get("mem_cap") or 0)), self._worker_env(dev))
            self.role, self.host_ip = "join", host
            return {"ok": True}

    def stop(self) -> Dict:
        with self.lock:
            for p in self.procs.values():
                p.stop()
            self.procs.clear()
            self.role, self.host_ip, self.model, self.n_workers = None, None, None, 0
            if self._discovery:
                self._discovery.close()
                self._discovery = None
            return {"ok": True}

    # -- discovery: the host answers a UDP broadcast so Join can find it without typing an IP
    def _start_discovery(self):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("", DISCOVERY_PORT))
        except OSError:
            return  # discovery is optional; typing the IP still works
        self._discovery = s

        def loop():
            while True:
                try:
                    data, addr = s.recvfrom(256)
                except OSError:
                    return
                if data == b"LANSHARD?" and self.role == "host":
                    reply = {"lanshard": 1, "ip": self.host_ip, "hostname": socket.gethostname(),
                             "model": self.model, "workers": self.n_workers}
                    try:
                        s.sendto(json.dumps(reply).encode(), addr)
                    except OSError:
                        pass

        threading.Thread(target=loop, daemon=True).start()

    # -- state for the page
    def state(self) -> Dict:
        st, err = None, None
        base = self.api_base()
        if base:
            try:
                with urllib.request.urlopen(base + "/status", timeout=1.5) as r:
                    st = json.loads(r.read())
            except Exception as e:
                err = str(getattr(e, "reason", e))
        procs = {k: p.view() for k, p in self.procs.items()}
        return {"role": self.role, "host_ip": self.host_ip, "model": self.model, "n_workers": self.n_workers,
                "procs": procs, "status": st, "status_error": err, "phase": self._phase(procs, st)}

    def _phase(self, procs: Dict, st: Optional[Dict]) -> str:
        if not self.role:
            return "idle"
        dead = [k for k, p in procs.items() if not p["alive"]]
        if dead:
            return f"{', '.join(dead)} stopped (see its log below)"
        if st and st.get("plan"):
            return "serving"
        if self.role == "host":
            log = self.procs["coordinator"].lines if "coordinator" in self.procs else []
            joined = sum(1 for ln in list(log) if "event join " in ln)
            profiled = sum(1 for ln in list(log) if "event profiled " in ln)
            return (f"{joined} of {self.n_workers} workers joined, {profiled} profiled; "
                    "first run downloads the model on every laptop")
        return "connected to host; waiting for the host to finish planning"


def port_in_use(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def short_host() -> str:
    return re.sub(r"[^a-z0-9-]", "", socket.gethostname().split(".")[0].lower())[:20] or "node"


def check_reachable(host: str, port: int, timeout: float = 3.0) -> Dict:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return {"ok": True, "message": f"{host}:{port} is reachable"}
    except socket.timeout:
        return {"ok": False, "message": f"No answer from {host}:{port}. Usually the host's firewall (allow Python "
                                        "on Private networks) or a network with client isolation (use a phone "
                                        "hotspot)."}
    except ConnectionRefusedError:
        return {"ok": False, "message": f"{host} answered but nothing listens on port {port}. Press Host on the "
                                        "other laptop first."}
    except OSError as e:
        return {"ok": False, "message": f"Cannot reach {host}:{port}: {e}"}


def discover(wait_s: float = 1.5) -> List[Dict]:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    s.settimeout(0.2)
    found = {}
    try:
        for addr in broadcast_addresses():
            try:
                s.sendto(b"LANSHARD?", (addr, DISCOVERY_PORT))
            except OSError:
                pass
        end = time.time() + wait_s
        while time.time() < end:
            try:
                data, (ip, _) = s.recvfrom(1024)
                d = json.loads(data)
                if d.get("lanshard"):
                    found[d.get("ip") or ip] = d
            except (socket.timeout, ValueError):
                continue
    finally:
        s.close()
    return list(found.values())


# ----------------------------------------------------------------------------- HTTP
def make_handler(panel: Panel):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, code: int, obj):
            body = json.dumps(obj, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> Dict:
            try:
                return json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except ValueError:
                return {}

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                with open(PAGE, "rb") as f:
                    body = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/info":
                self._json(200, {"device": panel.device, "ips": lan_ips(), "default_ip": default_route_ip(),
                                 "hostname": socket.gethostname(), "node_id": short_host(), "os": platform.system(),
                                 "python": platform.python_version(), "models": MODELS,
                                 "control_port": CONTROL_PORT, "http_port": panel.http_port})
            elif path == "/api/state":
                self._json(200, panel.state())
            elif path == "/api/discover":
                self._json(200, {"hosts": discover()})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            path = self.path.split("?")[0]
            req = self._body()
            if path == "/api/host":
                return self._json(200, panel.host(req))
            if path == "/api/join":
                return self._json(200, panel.join(req))
            if path == "/api/stop":
                return self._json(200, panel.stop())
            if path == "/api/check":
                return self._json(200, check_reachable(req.get("host", ""), int(req.get("port", CONTROL_PORT))))
            if path == "/api/chat":
                return self._chat(req)
            self._json(404, {"error": "not found"})

        def _chat(self, req: Dict):
            """Forward a streaming chat request to the coordinator's OpenAI-compatible API."""
            base = panel.api_base()
            if not base:
                return self._json(409, {"error": "not connected: press Host or Join first"})
            body = json.dumps({"messages": req.get("messages", []), "max_tokens": int(req.get("max_tokens", 256)),
                               "temperature": float(req.get("temperature", 0.0)), "stream": True}).encode()
            up = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                        headers={"Content-Type": "application/json"})
            try:
                resp = urllib.request.urlopen(up, timeout=600)
            except urllib.error.HTTPError as e:
                return self._json(e.code, {"error": e.read().decode(errors="replace")[:500]})
            except Exception as e:
                return self._json(502, {"error": f"cluster API not reachable yet: {getattr(e, 'reason', e)}"})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                with resp:
                    for line in resp:
                        self.wfile.write(line)
                        if line.strip() == b"":
                            self.wfile.flush()
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

    return H


def main(argv=None):
    ap = argparse.ArgumentParser(description="LANShard local control panel")
    ap.add_argument("--port", type=int, default=7000, help="port of this page (bound to localhost only)")
    ap.add_argument("--api-port", type=int, default=8000, help="port of the coordinator's chat API")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    panel = Panel(a.api_port)
    atexit.register(panel.stop)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(panel))
    url = f"http://localhost:{a.port}"
    print(f"LANShard control panel on {url}  (Ctrl+C to stop; this also stops the coordinator and worker)",
          flush=True)
    if not a.no_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        panel.stop()


if __name__ == "__main__":
    main()
