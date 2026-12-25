#!/usr/bin/env python3
"""Qwen4 perf-profile baseline and A/B measurement harness (stdlib only).

Runs on the GPU host. Acquires /tmp/qwen4_gpu.lock per server arm (flock),
checks preflight (GPU < 500 MiB, no nvcc/cicc/ptxas, MemAvailable >= 54 GiB),
starts the canonical genai_perf_server with DRAGHAENGINE_PROFILE=perf (or arm
overrides), measures throughput / prefill / decode guards / concurrency
scaling / long-context needles, and samples GPU VRAM, host RSS and swap.

Modes:
  baseline | arm : one arm across requested phases
  ab             : ABBA perf gate + optional quality gate across two arms

Examples:
  # representative baseline (small C=1/8/28, W4 prefill, needles)
  python3 scripts/perf_profile_baseline.py --mode baseline --out reports/perf-profile/baseline-r1

  # A/B candidate env flags (ABBA perf gate)
  python3 scripts/perf_profile_baseline.py --mode ab --candidate-name bm64 \
      --candidate-env DRAGHAENGINE_MOE_FP8_PREFILL_BM64=1 --out reports/perf-profile/ab-bm64
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import dataclasses
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = Path(__file__).resolve().parent
DEFAULT_REPO = HERE.parent
sys.path.insert(0, str(HERE))
import perf_gate as pg  # noqa: E402
from bench_paper_parity import send_streaming_request  # noqa: E402
from bench_real_agentic_3engines import normalize_request_body  # noqa: E402

MODEL_DEFAULT = "Qwen4-35B-A3B-FP8"
MODEL_PATH_DEFAULT = "/workspace/models/Qwen4-35B-A3B-FP8"
SUITE_DEFAULT = "/workspace/agentic_suite.jsonl.gz"
LOCK_PATH = "/tmp/qwen4_gpu.lock"
BLOCK_BYTES_FP4_INT8 = 97920  # 16 tokens * 6,120 B/token (FP4 KV + INT8 idx)
BLOCK_TOKENS = 16

FILLER_UNIT = (
    "The archive entry records routine operational metadata from the regional "
    "facility: shift handover notes, calibration timestamps, sensor drift tables, "
    "inventory counts, and maintenance sign-offs. None of these entries contain "
    "an extraordinary event; they are retained solely for audit continuity. "
)


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def to_jsonable(obj):
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    return obj


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(to_jsonable(data), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def artifact_hashes(args: argparse.Namespace, shim_dir: Path) -> dict[str, str]:
    paths = [args.binary, args.model_path / "config.json",
             args.model_path / "model.safetensors.index.json",
             args.model_path / "tokenizer_config.json",
             HERE / "perf_profile_baseline.py",
             HERE / "bench_paper_parity.py", HERE / "perf_gate.py"]
    paths.extend(sorted(shim_dir.glob("libdragha_engine_*.so")))
    out: dict[str, str] = {}
    for p in paths:
        h = sha256_file(p)
        if h:
            out[str(p)] = h
    return out


def parse_env_list(items: list[str] | None) -> dict[str, str]:
    env: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"env override must be KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        env[k] = v
    return env


# --------------------------------------------------------------------------
# GPU lock + preflight
# --------------------------------------------------------------------------
class GpuLock:
    """Exclusive flock on /tmp/qwen4_gpu.lock with preflight, released on exit."""

    def __init__(self, timeout_s: float, events: list[dict]):
        self.timeout_s = timeout_s
        self.events = events
        self.fd = None

    @staticmethod
    def preflight() -> tuple[bool, str]:
        try:
            used = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True, timeout=15).splitlines()[0].strip()
            used_mib = int(float(used))
        except Exception as exc:  # noqa: BLE001
            return False, f"nvidia-smi failed: {exc}"
        try:
            meminfo = Path("/proc/meminfo").read_text()
            avail_kb = next(int(l.split()[1]) for l in meminfo.splitlines()
                            if l.startswith("MemAvailable:"))
        except Exception as exc:  # noqa: BLE001
            return False, f"meminfo failed: {exc}"
        avail_gib = avail_kb / 1048576.0
        comps = []
        try:
            ps = subprocess.check_output(["ps", "-eo", "comm="], text=True, timeout=10)
            forbidden = {"nvcc", "cicc", "ptxas"}
            comps = sorted({c.strip() for c in ps.splitlines() if c.strip() in forbidden})
        except Exception:
            pass
        ok = used_mib < 500 and avail_gib >= 54.0 and not comps
        detail = f"gpu_used_mib={used_mib} mem_avail_gib={avail_gib:.1f} compilers={comps}"
        return ok, detail

    def acquire(self) -> None:
        import fcntl  # Linux only

        deadline = time.time() + self.timeout_s
        while True:
            fd = open(LOCK_PATH, "a+")
            acquired = False
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
            except BlockingIOError:
                pass
            if acquired:
                ok, detail = self.preflight()
                if ok:
                    self.fd = fd
                    ev = {"event": "lock_acquired", "t": now_utc(), "preflight": detail}
                    self.events.append(ev)
                    print(f"[lock] acquired {detail}", flush=True)
                    return
                # Preflight failed while holding lock: release and wait.
                fcntl.flock(fd, fcntl.LOCK_UN)
                fd.close()
                print(f"[lock] preflight not ready: {detail}; waiting", flush=True)
                if time.time() > deadline:
                    raise TimeoutError(f"preflight timeout: {detail}")
                time.sleep(10)
                continue
            fd.close()
            if time.time() > deadline:
                raise TimeoutError("timed out waiting for GPU lock")
            time.sleep(2)

    def release(self) -> None:
        if self.fd is not None:
            import fcntl
            try:
                fcntl.flock(self.fd, fcntl.LOCK_UN)
            finally:
                self.fd.close()
                self.fd = None
                self.events.append({"event": "lock_released", "t": now_utc()})
                print("[lock] released", flush=True)


@contextlib.contextmanager
def gpu_lock(args: argparse.Namespace, events: list[dict]):
    lock = GpuLock(args.lock_timeout, events)
    lock.acquire()
    try:
        yield lock
    finally:
        lock.release()


# --------------------------------------------------------------------------
# Telemetry sampler
# --------------------------------------------------------------------------
class Telemetry:
    def __init__(self, url: str, pid: int, interval_s: float = 1.0):
        self.url = url.rstrip("/")
        self.pid = pid
        self.interval_s = interval_s
        self.stop_evt = threading.Event()
        self.thread = None
        self.samples: list[dict] = []
        self.peak = {
            "vram_mib": 0.0, "rss_mib": 0.0, "swap_mib": 0.0,
            "kv_used_blocks": 0, "kv_total_blocks": 0,
            "sys_swap_used_mib": 0.0, "min_mem_available_mib": None,
        }
        self._last_metrics: dict = {}

    def reset_peak(self) -> None:
        self.peak = {
            "vram_mib": 0.0, "rss_mib": 0.0, "swap_mib": 0.0,
            "kv_used_blocks": 0, "kv_total_blocks": 0,
            "sys_swap_used_mib": 0.0, "min_mem_available_mib": None,
        }

    def start(self) -> None:
        self.stop_evt.clear()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self) -> dict:
        self.stop_evt.set()
        if self.thread:
            self.thread.join(timeout=3.0)
        return {"samples": len(self.samples), "peak": dict(self.peak),
                "last_metrics": self._last_metrics}

    def _sample(self) -> None:
        s: dict = {"t": round(time.time(), 3)}
        try:
            status = Path(f"/proc/{self.pid}/status").read_text()
            for line in status.splitlines():
                if line.startswith("VmRSS:"):
                    s["rss_mib"] = int(line.split()[1]) / 1024.0
                elif line.startswith("VmSwap:"):
                    s["swap_mib"] = int(line.split()[1]) / 1024.0
        except Exception:
            pass
        try:
            meminfo = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                parts = line.replace(":", "").split()
                if len(parts) >= 2:
                    meminfo[parts[0]] = int(parts[1])
            if "MemAvailable" in meminfo:
                s["mem_available_mib"] = meminfo["MemAvailable"] / 1024.0
            if "SwapTotal" in meminfo and "SwapFree" in meminfo:
                s["sys_swap_used_mib"] = (meminfo["SwapTotal"] - meminfo["SwapFree"]) / 1024.0
        except Exception:
            pass
        try:
            used = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True, timeout=10).splitlines()[0].strip()
            s["vram_mib"] = float(used)
        except Exception:
            pass
        try:
            st, body = pg.http_get_json(self.url + "/metrics", timeout=3.0)
            if st == 200 and body:
                eng = body.get("engine") or {}
                self._last_metrics = body
                if "kv_used_blocks" in eng:
                    s["kv_used_blocks"] = int(eng["kv_used_blocks"])
                if "kv_total_blocks" in eng:
                    s["kv_total_blocks"] = int(eng["kv_total_blocks"])
                s["active_requests"] = eng.get("active_requests")
        except Exception:
            pass
        self.samples.append(s)
        p = self.peak
        if "vram_mib" in s:
            p["vram_mib"] = max(p["vram_mib"], s["vram_mib"])
        if "rss_mib" in s:
            p["rss_mib"] = max(p["rss_mib"], s["rss_mib"])
        if "swap_mib" in s:
            p["swap_mib"] = max(p["swap_mib"], s["swap_mib"])
        if "kv_used_blocks" in s:
            p["kv_used_blocks"] = max(p["kv_used_blocks"], s["kv_used_blocks"])
        if "kv_total_blocks" in s:
            p["kv_total_blocks"] = max(p["kv_total_blocks"], s["kv_total_blocks"])
        if "sys_swap_used_mib" in s:
            p["sys_swap_used_mib"] = max(p["sys_swap_used_mib"], s["sys_swap_used_mib"])
        if "mem_available_mib" in s:
            cur = p["min_mem_available_mib"]
            p["min_mem_available_mib"] = s["mem_available_mib"] if cur is None else min(cur, s["mem_available_mib"])

    def _run(self) -> None:
        while not self.stop_evt.is_set():
            self._sample()
            self.stop_evt.wait(self.interval_s)


def startup_footprint(pid: int) -> dict:
    out: dict = {}
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                out["server_rss_mib"] = round(int(line.split()[1]) / 1024.0, 1)
            elif line.startswith("VmSwap:"):
                out["server_swap_mib"] = round(int(line.split()[1]) / 1024.0, 1)
    except Exception:
        pass
    try:
        out["gpu_used_mib"] = float(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=10).splitlines()[0].strip())
    except Exception:
        pass
    try:
        mi = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            p = line.replace(":", "").split()
            if len(p) >= 2:
                mi[p[0]] = int(p[1])
        out["mem_available_mib"] = round(mi.get("MemAvailable", 0) / 1024.0, 1)
        out["sys_swap_used_mib"] = round((mi.get("SwapTotal", 0) - mi.get("SwapFree", 0)) / 1024.0, 1)
    except Exception:
        pass
    return out


# --------------------------------------------------------------------------
# Server lifecycle
# --------------------------------------------------------------------------
@contextlib.contextmanager
def perf_server(args, arm_env: dict[str, str], shim_dir: Path, out_dir: Path,
                tag: str, extra_args: list[str] | None = None,
                max_model_len: int | None = None):
    port = pg.pick_port()
    url = f"http://127.0.0.1:{port}"
    mml = max_model_len if max_model_len is not None else args.max_model_len
    cmd = [
        str(args.binary), "--model", args.model,
        "--model-path", str(args.model_path), "--load-format", "cuda",
        "--host", "127.0.0.1", "--port", str(port),
        "--chunked-prefill", "--max-num-batched-tokens", str(args.prefill_chunk),
        "--max-model-len", str(mml), "--max-num-seqs", str(args.max_num_seqs),
        "--gpu-memory-utilization", str(args.gpu_util),
        "--mtp-spec-steps", str(args.mtp_spec_steps),
        "--answer-room", "off", "--disable-prefix-cache", "--disable-dashboard",
    ]
    cmd.extend(extra_args or [])
    config = {"DRAGHAENGINE_PROFILE": args.profile, "DRAGHAENGINE_CUDA_SHIM_DIR": str(shim_dir)}
    config.update(arm_env)
    env = {k: v for k, v in os.environ.items() if not k.startswith("DRAGHAENGINE_")}
    env.update(config)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / f"{tag}-server-config.json", {"command": cmd, "env": config})
    log_path = out_dir / f"{tag}-server.log"
    t_spawn = time.monotonic()
    with log_path.open("wb") as log:
        proc = subprocess.Popen(cmd, cwd=args.repo, env=env, stdout=log, stderr=subprocess.STDOUT)
        ready = False
        reason = ""
        try:
            deadline = time.monotonic() + args.health_timeout
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    reason = f"server exited rc={proc.returncode}"
                    break
                st, body = pg.http_get_json(url + "/health", timeout=5.0)
                if st == 200 and body.get("engine_ready", True) is not False:
                    ready = True
                    break
                time.sleep(2.0)
            if not ready and not reason:
                reason = f"health timeout after {args.health_timeout}s"
            startup_s = time.monotonic() - t_spawn
            if not ready:
                tail = pg.log_tail(log_path)
                raise RuntimeError(f"server not ready for {tag}: {reason}\n{tail}")
            st, metrics0 = pg.http_get_json(url + "/metrics", timeout=5.0)
            time.sleep(2.0)
            boot = startup_footprint(proc.pid)
            ready_lines = [l for l in log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                           if "engine ready" in l or "dashboard:" in l]
            info = {
                "tag": tag, "url": url, "port": port, "pid": proc.pid,
                "startup_ready_s": round(startup_s, 3), "ready_at": now_utc(),
                "startup_footprint": boot,
                "server_ready_lines": ready_lines[-4:],
                "metrics_initial": metrics0 if st == 200 else None,
            }
            write_json(out_dir / f"{tag}-startup.json", info)
            print(f"[server:{tag}] ready pid={proc.pid} port={port} startup={startup_s:.1f}s", flush=True)
            yield url, proc.pid, info
        finally:
            if proc.poll() is None:
                pg.stop_proc(proc, args.stop_timeout)
            time.sleep(0.5)
            print(f"[server:{tag}] stopped", flush=True)


# --------------------------------------------------------------------------
# Helpers: parity subprocess + W4 prefill + needles
# --------------------------------------------------------------------------
def run_parity(args, out_dir: Path, tag: str, url: str, pid: int,
               workloads: str, fixed_cells: str, concurrency: int,
               requests: int, repeats: int, warmup: int,
               chat_max_tokens: int = 256, timeout_s: float = 1200.0,
               extra: list[str] | None = None) -> dict:
    report_path = out_dir / f"{tag}.json"
    log_path = out_dir / f"{tag}.log"
    cmd = [
        sys.executable, str(HERE / "bench_paper_parity.py"),
        "--url", url, "--model", args.model, "--server-pid", str(pid),
        "--engine-label", tag, "--workloads", workloads,
        "--fixed-cells", fixed_cells, "--concurrency", str(concurrency),
        "--warmup", str(warmup), "--requests", str(requests),
        "--repeats", str(repeats), "--chat-max-tokens", str(chat_max_tokens),
        "--out-json", str(report_path),
    ]
    cmd.extend(extra or [])
    t0 = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        try:
            cp = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout_s)
            rc = cp.returncode
        except subprocess.TimeoutExpired:
            log.write(f"\n[TIMEOUT after {timeout_s}s]\n")
            rc = -9
    elapsed = time.monotonic() - t0
    result = {"tag": tag, "command": cmd, "rc": rc, "elapsed_s": round(elapsed, 2),
              "report": str(report_path), "log": str(log_path)}
    if rc == 0 and report_path.is_file():
        data = json.loads(report_path.read_text(encoding="utf-8"))
        out = {}
        for cell in data.get("results", []):
            s = cell["summary"]
            key = f"{cell['workload']}|{cell['cell']}|C={cell['concurrency']}"
            out[key] = {
                "agg_out_tps": s["agg_out_tps"],
                "per_user_tps": s["per_user_tps"],
                "ttft_p50_ms": s["ttft_p50_ms"],
                "ttft_p95_ms": s["ttft_p95_ms"],
                "tpot_p50_ms": s["tpot_p50_ms"],
                "peak_vram_mib": s.get("peak_vram_mib"),
                "peak_rss_mib": s.get("peak_rss_mib"),
                "mean_power_w": s.get("mean_power_w"),
                "ok_total": s["ok_total"], "err_total": s["err_total"],
                "exact_len_matches_total": s["exact_len_matches_total"],
                "per_repeat": s["per_repeat"],
            }
        result["cells"] = out
    else:
        result["error"] = f"rc={rc} or missing report"
        if log_path.is_file():
            result["log_tail"] = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
    return result


def read_w4_turn(suite: Path) -> dict:
    with gzip.open(suite, "rt", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["workload"].startswith("W4_") and row["step"] == 1:
                return row
    raise ValueError(f"{suite} does not contain the first W4 turn")


def run_w4(args, out_dir: Path, url: str, suite: Path, repeats: int) -> dict:
    turn = read_w4_turn(suite)
    payload = normalize_request_body(turn["request_body"], args.model, "high", 8)
    rows = []
    for i in range(repeats):
        res = send_streaming_request(urllib.parse.urlparse(url), turn["path"], payload, timeout_s=args.w4_timeout)
        row = dataclasses.asdict(res)
        row["prefill_tok_s"] = (res.prompt_tokens / (res.ttft_ms / 1000.0)) if (res.ok and res.ttft_ms > 0) else 0.0
        rows.append(row)
        print(f"[w4] rep {i+1}/{repeats} ok={res.ok} prompt={res.prompt_tokens} cached={res.cached_tokens} "
              f"ttft={res.ttft_ms:.1f}ms total={res.total_ms:.1f}ms tok/s={row['prefill_tok_s']:.0f}", flush=True)
    return {
        "repeats": rows,
        "ok": all(r["ok"] and r["cached_tokens"] == 0 and r["completion_tokens"] == 8 for r in rows),
        "ttft_ms_median": statistics.median([r["ttft_ms"] for r in rows if r["ok"]]) if any(r["ok"] for r in rows) else None,
        "prefill_tok_s_median": statistics.median([r["prefill_tok_s"] for r in rows if r["ok"]]) if any(r["ok"] for r in rows) else None,
    }


def probe_chars_per_tok(url: str, model: str, varied: bool = True) -> float:
    if varied:
        text = "\n".join(f"Record {i:06d}: {FILLER_UNIT}" for i in range(200))
    else:
        text = FILLER_UNIT * 200
    body = {"model": model, "prompt": text, "max_tokens": 1, "temperature": 0.0, "stream": False}
    data = json.dumps(body).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/completions", data=data,
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            r = json.loads(resp.read().decode())
        pt = (r.get("usage") or {}).get("prompt_tokens") or 0
        if pt > 0:
            return len(text) / pt
    except Exception as exc:  # noqa: BLE001
        print(f"[needle] probe failed: {exc}", flush=True)
    return 3.6


def build_needle_prompt(target_tokens: int, tag: str, cpt: float, varied: bool = True,
                        depth: float = 0.5, seed: int = 0) -> str:
    inst = ("\n\nRead the archive above. It contains one line starting with "
            "[AUDIT_CHECKPOINT] Verification tag: followed by a code. "
            "Reply with that exact code and nothing else.\n")
    total_chars = int(target_tokens * cpt)
    filler_chars = max(0, total_chars - len(inst) - 200)
    unit_len = len(FILLER_UNIT) + 1
    repeat = max(1, filler_chars // unit_len)
    if varied:
        lines = [f"Record {seed * 1_000_000 + i:06d}: {FILLER_UNIT}" for i in range(repeat)]
        filler = "\n".join(lines)
    else:
        filler = (FILLER_UNIT + "\n") * repeat
    half = int(len(filler) * max(0.0, min(1.0, depth)))
    needle = f"\n[AUDIT_CHECKPOINT] Verification tag: {tag}\n"
    return filler[:half] + needle + filler[half:] + inst


def post_json(url: str, path: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url.rstrip("/") + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def run_needle(url: str, model: str, target_tokens: int, tag: str, cpt: float,
               varied: bool, timeout_s: float, depth: float = 0.5,
               max_prompt_tokens: int | None = None) -> dict:
    tgt = target_tokens if max_prompt_tokens is None else min(target_tokens, max_prompt_tokens)
    prompt = build_needle_prompt(tgt, tag, cpt, varied=varied, depth=depth)
    body = {"model": model, "prompt": prompt, "max_tokens": 24,
            "temperature": 0.0, "stream": False}
    t0 = time.monotonic()
    try:
        r = post_json(url, "/v1/completions", body, timeout_s)
        elapsed = time.monotonic() - t0
        text = (r.get("choices") or [{}])[0].get("text") or ""
        usage = r.get("usage") or {}
        pt = usage.get("prompt_tokens") or 0
        ct = usage.get("completion_tokens") or 0
        return {
            "target_tokens": target_tokens, "prompt_tokens": pt, "completion_tokens": ct,
            "elapsed_s": round(elapsed, 3), "prefill_tok_s": round(pt / max(elapsed, 1e-3), 1),
            "chars_per_tok": round(cpt, 3), "needle_ok": tag in text,
            "reply": text[:160], "varied": varied, "depth": depth, "tag": tag,
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {"target_tokens": target_tokens, "needle_ok": False, "error": str(exc),
                "varied": varied, "depth": depth, "tag": tag,
                "elapsed_s": round(time.monotonic() - t0, 3)}


# --------------------------------------------------------------------------
# Phase runs
# --------------------------------------------------------------------------
def phase_throughput(args, arm_env, shim_dir, out_dir: Path, phases: dict) -> dict:
    """Fresh server: throughput C=1/8/28 + prefill guards + decode guards."""
    plan = [
        # tag, workloads, cells, C, requests, repeats, warmup, chat_max
        ("tp-c1", "W-fixed,W-chat", "1024/256,8192/512", 1, 4, 2, 2, 256),
        ("tp-c8", "W-fixed,W-chat", "1024/256,8192/512", 8, 16, 2, 4, 256),
        ("tp-c28", "W-fixed,W-chat", "1024/256,8192/512", 28, 28, 1, 4, 256),
    ]
    if args.skip_prefill_phase:
        plan = []
    result = {"parity": []}
    with gpu_lock(args, phases.setdefault("lock_events", [])):
        with perf_server(args, arm_env, shim_dir, out_dir, "tp") as (url, pid, info):
            tel = Telemetry(url, pid)
            tel.start()
            try:
                for tag, wl, cells, c, nreq, rep, warm, cmax in plan:
                    r = run_parity(args, out_dir, f"tp-c{c}-{tag}", url, pid, wl, cells,
                                   c, nreq, rep, warm, cmax)
                    result["parity"].append(r)
                    for k, v in (r.get("cells") or {}).items():
                        print(f"[{tag}] {k} agg={v['agg_out_tps']['mean']:.1f} tok/s "
                              f"ttft={v['ttft_p50_ms']['mean']:.1f}ms tpot={v['tpot_p50_ms']['mean']:.2f}ms "
                              f"ok={v['ok_total']} err={v['err_total']}", flush=True)
            finally:
                result["telemetry"] = tel.stop()
            result["startup"] = info
        result["end_metrics_available"] = False
    return result


def phase_prefill(args, arm_env, shim_dir, out_dir: Path, phases: dict) -> dict:
    """Fresh server: W4 cold TTFT + medium prefill + decode guards C=1/64."""
    result: dict = {}
    with gpu_lock(args, phases.setdefault("lock_events", [])):
        with perf_server(args, arm_env, shim_dir, out_dir, "prefill") as (url, pid, info):
            tel = Telemetry(url, pid)
            tel.start()
            try:
                result["w4"] = run_w4(args, out_dir, url, args.suite, args.w4_repeats)
                med = run_parity(args, out_dir, "prefill-medium", url, pid,
                                 "W-fixed", "8192/1,16384/1", 1, 2, 2, 1, 1)
                result["medium"] = med
                # decode guards
                g1 = run_parity(args, out_dir, "guard-c1", url, pid,
                                "W-fixed,W-chat", "1024/256", 1, 6, 2, 3, 256)
                result["guard_c1"] = g1
                g64 = run_parity(args, out_dir, "guard-c64", url, pid,
                                 "W-fixed,W-chat", "1024/256", 64, 64, 2, 8, 256)
                result["guard_c64"] = g64
            finally:
                result["telemetry"] = tel.stop()
            result["startup"] = info
            st, m = pg.http_get_json(url + "/metrics")
            result["final_metrics"] = m if st == 200 else None
    return result


def phase_scaling(args, arm_env, shim_dir, out_dir: Path, phases: dict) -> dict:
    """Concurrency sweep 1..28 sessions + 28-session 8K stress probes."""
    result = {"sweep": [], "stress": []}
    with gpu_lock(args, phases.setdefault("lock_events", [])):
        with perf_server(args, arm_env, shim_dir, out_dir, "scaling") as (url, pid, info):
            tel = Telemetry(url, pid)
            tel.start()
            try:
                for c in args.scaling_cs:
                    nreq = max(2 * c, 4) if c < 28 else args.c28_requests
                    rep = 2 if c <= 8 else 1
                    warm = 2 if c <= 8 else 3
                    r = run_parity(args, out_dir, f"scale-c{c}", url, pid,
                                   "W-fixed", "1024/128", c, nreq, rep, warm, 128)
                    result["sweep"].append(r)
                    for k, v in (r.get("cells") or {}).items():
                        print(f"[scaling C={c}] {k} agg={v['agg_out_tps']['mean']:.1f} tok/s "
                              f"ttft={v['ttft_p50_ms']['mean']:.1f}ms tpot={v['tpot_p50_ms']['mean']:.2f}ms "
                              f"ok={v['ok_total']} err={v['err_total']} vram={v['peak_vram_mib']}", flush=True)
                # 28-session stress: 8K prompts / 128 output, one request per session
                r = run_parity(args, out_dir, "stress-c28-8k", url, pid,
                               "W-fixed", "8192/128", 28, 28, 1, 2, 128,
                               timeout_s=args.parity_timeout)
                result["stress"].append(r)
                # 28-session W-chat probe
                r2 = run_parity(args, out_dir, "stress-c28-chat", url, pid,
                                "W-chat", "1024/128", 28, 28, 1, 2, 128,
                                timeout_s=args.parity_timeout)
                result["stress"].append(r2)
                for r in (result["stress"]):
                    for k, v in (r.get("cells") or {}).items():
                        print(f"[stress {r['tag']}] {k} agg={v['agg_out_tps']['mean']:.1f} tok/s "
                              f"ttft={v['ttft_p50_ms']['mean']:.1f}ms tpot={v['tpot_p50_ms']['mean']:.2f}ms "
                              f"ok={v['ok_total']} err={v['err_total']} vram={v['peak_vram_mib']}", flush=True)
            finally:
                result["telemetry"] = tel.stop()
            result["startup"] = info
            st, m = pg.http_get_json(url + "/metrics")
            result["final_metrics"] = m if st == 200 else None
    return result


def phase_verify_profile(args, arm_env, shim_dir, out_dir: Path, phases: dict) -> dict:
    """C=1 decode diagnostics with DRAGHAENGINE_PROFILE_DECODE_OPS + MTP timing logs."""
    extra_env = {"DRAGHAENGINE_PROFILE_DECODE_OPS": "1", "DRAGHAENGINE_MTP_TIMING": "1",
                 "DRAGHAENGINE_MTP_LOG_STATS": "1"}
    merged = dict(arm_env)
    merged.update(extra_env)
    res: dict = {"env_extra": extra_env}
    with gpu_lock(args, phases.setdefault("lock_events", [])):
        with perf_server(args, merged, shim_dir, out_dir, "verify-profile") as (url, pid, info):
            r = run_parity(args, out_dir, "verify-profile-c1", url, pid,
                           "W-fixed", "1024/256", 1, 4, 1, 2, 256)
            res["parity"] = r
            res["startup"] = info
            log = (out_dir / "verify-profile-server.log").read_text(encoding="utf-8", errors="replace")
            lines = [l for l in log.splitlines()
                     if any(k in l.lower() for k in ("decode_ops", "qwen4-mtp", "op ", "ms:", "profile"))]
            res["log_lines"] = lines[-200:]
            write_json(out_dir / "verify-profile-summary.json", res)
    return res


def phase_needle(args, arm_env, shim_dir, out_dir: Path, phases: dict) -> dict:
    """Fresh server: 425K and ~1M varied-filler needles + optional 4x64K concurrency probe."""
    result: dict = {"needles": [], "concurrency": None}
    with gpu_lock(args, phases.setdefault("lock_events", [])):
        with perf_server(args, arm_env, shim_dir, out_dir, "needle") as (url, pid, info):
            tel = Telemetry(url, pid, interval_s=1.0)
            tel.start()
            try:
                cpt = probe_chars_per_tok(url, args.model, varied=True)
                result["chars_per_tok_probe"] = round(cpt, 4)
                print(f"[needle] probe chars/tok={cpt:.3f}", flush=True)
                for target, tag in [(425000, "KV4-FP4-0-425000"), (args.long_target, "KV4-FP4-0-1M")]:
                    tel.reset_peak()
                    time.sleep(1.5)
                    attempts = [target] if target <= 500000 else [target, 990000, 980000]
                    res = None
                    for tgt in attempts:
                        res = run_needle(url, args.model, tgt, tag, cpt, varied=True,
                                         timeout_s=args.needle_timeout,
                                         max_prompt_tokens=tgt)
                        if not res.get("error") and (res.get("prompt_tokens") or 0) > 0:
                            break
                        print(f"[needle {tag}] retry lower after error: {res.get('error')}", flush=True)
                    time.sleep(1.0)
                    res["peak_during"] = dict(tel.peak)
                    result["needles"].append(res)
                    write_json(out_dir / f"needle-{target}.json", res)
                    print(f"[needle {tag}] prompt={res.get('prompt_tokens')} ok={res.get('needle_ok')} "
                          f"elapsed={res.get('elapsed_s')}s tok/s={res.get('prefill_tok_s')} "
                          f"kv_total_peak={tel.peak['kv_total_blocks']} vram_peak={tel.peak['vram_mib']}", flush=True)
                # Optional concurrent long-context growth probe
                if args.capacity_sessions > 0:
                    tel.reset_peak()
                    time.sleep(1.5)
                    n = args.capacity_sessions
                    tgt = args.capacity_tokens
                    prompts = [build_needle_prompt(tgt, f"CAP-{i}-65536", cpt, varied=True,
                                                   depth=0.5, seed=i + 1) for i in range(n)]
                    body = lambda i: {
                        "model": args.model, "prompt": prompts[i], "max_tokens": 8,
                        "temperature": 0.0, "stream": False,
                    }
                    t0 = time.monotonic()
                    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
                        futs = [pool.submit(post_json, url, "/v1/completions", body(i), args.needle_timeout)
                                for i in range(n)]
                        rows = []
                        for i, fut in enumerate(futs):
                            try:
                                r = fut.result()
                                usage = r.get("usage") or {}
                                rows.append({"i": i, "ok": True,
                                             "prompt_tokens": usage.get("prompt_tokens"),
                                             "completion_tokens": usage.get("completion_tokens")})
                            except Exception as exc:  # noqa: BLE001
                                rows.append({"i": i, "ok": False, "error": str(exc)})
                    wall = time.monotonic() - t0
                    total_prompt = sum(r.get("prompt_tokens") or 0 for r in rows if r.get("ok"))
                    result["concurrency"] = {
                        "sessions": n, "target_tokens": tgt, "wall_s": round(wall, 2),
                        "total_prompt_tokens": total_prompt,
                        "aggregate_prefill_tok_s": round(total_prompt / max(wall, 1e-3), 1),
                        "rows": rows, "peak_during": dict(tel.peak),
                        "ok_all": all(r.get("ok") for r in rows),
                    }
                    print(f"[capacity] {n}x{tgt} ok={result['concurrency']['ok_all']} wall={wall:.1f}s "
                          f"prompt_total={total_prompt} peak_kv_total={tel.peak['kv_total_blocks']} "
                          f"vram_peak={tel.peak['vram_mib']}", flush=True)
            finally:
                result["telemetry"] = tel.stop()
            result["startup"] = info
    return result


# --------------------------------------------------------------------------
# ABBA A/B mode
# --------------------------------------------------------------------------
def run_ab_arm(args, arm_name: str, arm_env: dict, shim_dir: Path, out_dir: Path,
               phases_events: list[dict], do_needle: bool = False,
               do_quality: bool = False) -> dict:
    """One arm for ABBA perf gate: W4, medium prefill, decode guards C=1/64."""
    res: dict = {"arm": arm_name}
    with gpu_lock(args, phases_events):
        with perf_server(args, arm_env, shim_dir, out_dir, f"ab-{arm_name}") as (url, pid, info):
            tel = Telemetry(url, pid)
            tel.start()
            try:
                res["w4"] = run_w4(args, out_dir, url, args.suite, args.ab_w4_repeats)
                med = run_parity(args, out_dir, "medium", url, pid,
                                 "W-fixed", "8192/1,16384/1", 1, 2, 2, 1, 1)
                res["medium"] = med
                g1 = run_parity(args, out_dir, "guard-c1", url, pid,
                                "W-fixed,W-chat", "1024/256", 1, 6, 2, 3, 256)
                res["guard_c1"] = g1
                g64 = run_parity(args, out_dir, "guard-c64", url, pid,
                                 "W-fixed,W-chat", "1024/256", 64, 64, 2, 8, 256)
                res["guard_c64"] = g64
                # optional needle
                if do_needle:
                    cpt = probe_chars_per_tok(url, args.model, varied=True)
                    res["needle_425k"] = run_needle(url, args.model, 425000, "AB-425K", cpt,
                                                    varied=True, timeout_s=args.needle_timeout)
                # optional quality gate
                if do_quality:
                    qab = load_quality_module()
                    cases = qab.load_cases(args.quality_cases)
                    qargs = argparse.Namespace(timeout=180, needle_max_tokens=128,
                                               tool_max_tokens=1024, temperature=0.0,
                                               reasoning_effort="off")
                    ep = qab.Endpoint(name=arm_name, url=url, model=args.model, role=arm_name)
                    qerrors: list = []
                    qdata = qab.run_endpoint(ep, cases, qargs, qerrors)
                    res["quality"] = {"data": qdata, "errors": [str(e) for e in qerrors]}
                    write_json(out_dir / "quality.json", res["quality"])
            finally:
                res["telemetry"] = tel.stop()
            res["startup"] = info
    return res


def load_quality_module():
    spec = importlib.util.spec_from_file_location("quality_ab", HERE / "quality_ab.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["quality_ab"] = mod
    spec.loader.exec_module(mod)
    return mod


def phase_ab(args, out_dir: Path, phases: dict) -> dict:
    candidate_env = parse_env_list(args.candidate_env)
    baseline_env = parse_env_list(args.baseline_env)
    candidate_shim = args.candidate_shim_dir or args.shim_dir
    order = [
        ("baseline", baseline_env),
        (args.candidate_name, candidate_env),
        (args.candidate_name, candidate_env),
        ("baseline", baseline_env),
    ]
    arms = []
    seen_needle: set = set()
    seen_quality: set = set()
    for i, (name, env) in enumerate(order, 1):
        arm_out = out_dir / f"{i:02d}-{name}"
        shim = candidate_shim if name == args.candidate_name else args.shim_dir
        do_needle = bool(args.ab_needle) and name not in seen_needle
        do_quality = (bool(args.quality_cases) and name not in seen_quality
                      and not (name == "baseline" and args.quality_ref))
        if do_needle:
            seen_needle.add(name)
        if do_quality:
            seen_quality.add(name)
        arm = run_ab_arm(args, name, env, shim, arm_out, phases.setdefault("lock_events", []),
                         do_needle=do_needle, do_quality=do_quality)
        arms.append(arm)
        write_json(out_dir / "ab-arms.json", arms)
        print(f"[ab {i}/4 {name}] W4={arm['w4']['ttft_ms_median']}ms", flush=True)

    def metrics(arm: dict) -> dict:
        out = {"w4_ttft_ms": arm["w4"]["ttft_ms_median"]}
        for k, v in (arm["medium"].get("cells") or {}).items():
            if k.startswith("W-fixed|"):
                cell = k.split("|")[1]
                rows = v["per_repeat"]
                out[f"prefill_{cell}_tok_s"] = statistics.median(
                    r["total_prompt_tokens"] / r["wall_s"] if r["wall_s"] > 0 else 0.0 for r in rows)
        for key, g in (("c1", arm["guard_c1"]), ("c64", arm["guard_c64"])):
            for k, v in (g.get("cells") or {}).items():
                wl = k.split("|")[0]
                out[f"{wl}_{key}_out_tok_s"] = v["agg_out_tps"]["mean"]
                out[f"{wl}_{key}_tpot_ms"] = v["tpot_p50_ms"]["mean"]
        return out

    rows = [metrics(a) for a in arms]
    keys = sorted(set().union(*(r.keys() for r in rows)))
    base_vals = {k: statistics.median([rows[0][k], rows[3][k]])
                 for k in keys if rows[0].get(k) is not None and rows[3].get(k) is not None}
    cand_vals = {k: statistics.median([rows[1][k], rows[2][k]])
                 for k in keys if rows[1].get(k) is not None and rows[2].get(k) is not None}
    deltas = {}
    for k in keys:
        if k in base_vals and k in cand_vals and base_vals[k]:
            deltas[k] = (cand_vals[k] - base_vals[k]) * 100.0 / base_vals[k]
    regressions = []
    for k, d in deltas.items():
        adverse = d if k.endswith("_ms") else -d
        if adverse > args.threshold_pct:
            regressions.append({"metric": k, "delta_pct": round(d, 4)})
    w4_pairs = []
    for before, after in ((0, 1), (3, 2)):
        b = rows[before].get("w4_ttft_ms")
        c = rows[after].get("w4_ttft_ms")
        if b and c:
            w4_pairs.append((c - b) * 100.0 / b)
    verdict = {
        "baseline": baseline_env, "candidate": candidate_env,
        "candidate_name": args.candidate_name, "threshold_pct": args.threshold_pct,
        "per_arm": [{"arm": a["arm"], "metrics": metrics(a)} for a in arms],
        "deltas_pct": deltas, "w4_pair_deltas_pct": w4_pairs,
        "regressions": regressions,
        "perf_passed": bool(deltas.get("w4_ttft_ms", 0) < -args.threshold_pct
                            and max(w4_pairs or [0]) < 0 and not regressions),
    }
    # optional quality pairing
    qbase = [a.get("quality") for a in arms if a["arm"] == "baseline" and a.get("quality")]
    qcand = [a.get("quality") for a in arms if a["arm"] == args.candidate_name and a.get("quality")]
    if not qbase and args.quality_ref:
        ref = args.quality_ref
        ref_file = ref / "quality.json" if ref.is_dir() else ref
        if ref_file.is_file():
            qbase = [json.loads(ref_file.read_text(encoding="utf-8"))]
    if qbase and qcand:
        qmod = load_quality_module()
        errors = qbase[0]["errors"] + qcand[0]["errors"]
        bdata, cdata = qbase[0]["data"], qcand[0]["data"]
        comp = qmod.paired_comparison(bdata["text"], cdata["text"],
                                      bdata["text_metrics"], cdata["text_metrics"],
                                      args.candidate_name, errors)
        needle_ok = all(v.get("pass") for v in cdata.get("needle", {}).values())
        tool_ok = all(v.get("json_valid") for v in cdata.get("tool", {}).values())
        verdict["quality"] = {
            "delta_mean_nll": comp.get("delta_mean_nll"),
            "scored_tokens": (comp.get("paired") or {}).get("scored_token_count"),
            "comparison_valid": comp.get("valid"),
            "needle_ok": needle_ok, "tool_json_valid": tool_ok,
            "error_count": len(errors),
            "passed": bool(comp.get("valid") and comp.get("delta_mean_nll") is not None
                           and comp["delta_mean_nll"] <= 0.005 and not errors and needle_ok and tool_ok),
        }
    write_json(out_dir / "perf-gate.json", verdict)
    print("[ab verdict] " + json.dumps({k: verdict[k] for k in
          ("deltas_pct", "w4_pair_deltas_pct", "regressions", "perf_passed")}), flush=True)
    return verdict


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    ap.add_argument("--binary", type=Path, default=DEFAULT_REPO / "target/release/examples/genai_perf_server")
    ap.add_argument("--model-path", type=Path, default=Path(MODEL_PATH_DEFAULT))
    ap.add_argument("--shim-dir", type=Path, default=DEFAULT_REPO / "build/release/cuda_shims")
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--profile", default="perf")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=("baseline", "arm", "ab"), default="baseline")
    ap.add_argument("--arm-name", default="baseline")
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE override for baseline/arm")
    ap.add_argument("--phases", default="all",
                    help="baseline/arm: comma list or all of throughput,prefill,scaling,needle,verify_profile")
    ap.add_argument("--max-model-len", type=int, default=1000000)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--prefill-chunk", type=int, default=8192)
    ap.add_argument("--gpu-util", type=float, default=0.92)
    ap.add_argument("--mtp-spec-steps", type=int, default=2)
    ap.add_argument("--suite", type=Path, default=Path(SUITE_DEFAULT))
    ap.add_argument("--w4-tokens", type=int, default=420668)
    ap.add_argument("--w4-repeats", type=int, default=3)
    ap.add_argument("--w4-timeout", type=float, default=300.0)
    ap.add_argument("--needle-timeout", type=float, default=900.0)
    ap.add_argument("--parity-timeout", type=float, default=1800.0)
    ap.add_argument("--long-target", type=int, default=998000)
    ap.add_argument("--capacity-sessions", type=int, default=4)
    ap.add_argument("--capacity-tokens", type=int, default=65536)
    ap.add_argument("--scaling-cs", default="1,2,4,8,14,21,28")
    ap.add_argument("--c28-requests", type=int, default=28)
    ap.add_argument("--skip-prefill-phase", action="store_true")
    ap.add_argument("--health-timeout", type=float, default=600.0)
    ap.add_argument("--stop-timeout", type=float, default=20.0)
    ap.add_argument("--lock-timeout", type=float, default=7200.0)
    ap.add_argument("--clean-env", action="store_true", help="strip DRAGHAENGINE_* from parent env (always done)")
    # AB options
    ap.add_argument("--candidate-name", default="candidate")
    ap.add_argument("--candidate-env", action="append", default=[])
    ap.add_argument("--candidate-shim-dir", type=Path, default=None)
    ap.add_argument("--baseline-env", action="append", default=[],
                    help="KEY=VALUE override for the baseline arm in ab mode")
    ap.add_argument("--ab-w4-repeats", type=int, default=2)
    ap.add_argument("--ab-needle", action="store_true")
    ap.add_argument("--quality-cases", type=Path, default=None)
    ap.add_argument("--quality-ref", type=Path, default=None,
                    help="reuse prior baseline arm dir/file quality.json instead of re-running baseline quality")
    ap.add_argument("--threshold-pct", type=float, default=3.0)
    args = ap.parse_args()
    args.scaling_cs = [int(x) for x in args.scaling_cs.split(",") if x.strip()]
    args.out = args.out.resolve()
    args.repo = args.repo.resolve()
    args.binary = args.binary.resolve()
    args.shim_dir = args.shim_dir.resolve()
    if args.candidate_shim_dir is not None:
        args.candidate_shim_dir = args.candidate_shim_dir.resolve()
    if not args.binary.is_file():
        raise SystemExit(f"binary not found: {args.binary}")
    args.out.mkdir(parents=True, exist_ok=True)

    events: list[dict] = []
    base_env = parse_env_list(args.env)
    if args.mode == "ab":
        result = phase_ab(args, args.out, {"lock_events": events})
        write_json(args.out / "run.json", {
            "mode": "ab", "started_utc": now_utc(), "args": dict(vars(args)),
            "sha256": artifact_hashes(args, args.shim_dir),
            "lock_events": events,
        })
        return 0 if result.get("perf_passed") else 1

    selected = set(args.phases.split(",")) if args.phases != "all" else \
        {"throughput", "prefill", "scaling", "needle"}
    arm_dir = args.out / (args.arm_name if args.mode == "arm" else "baseline")
    arm_dir.mkdir(parents=True, exist_ok=True)
    run_info = {
        "mode": args.mode, "arm": args.arm_name, "started_utc": now_utc(),
        "args": to_jsonable(dict(vars(args))),
        "sha256": artifact_hashes(args, args.shim_dir),
        "env_profile": args.profile, "env_overrides": base_env,
    }
    write_json(arm_dir / "run.json", run_info)
    summary: dict = {}
    if "throughput" in selected:
        summary["throughput"] = phase_throughput(args, base_env, args.shim_dir, arm_dir, {"lock_events": events})
        write_json(arm_dir / "summary.json", {"phases": summary, "lock_events": events})
    if "prefill" in selected:
        summary["prefill"] = phase_prefill(args, base_env, args.shim_dir, arm_dir, {"lock_events": events})
        write_json(arm_dir / "summary.json", {"phases": summary, "lock_events": events})
    if "scaling" in selected:
        summary["scaling"] = phase_scaling(args, base_env, args.shim_dir, arm_dir, {"lock_events": events})
        write_json(arm_dir / "summary.json", {"phases": summary, "lock_events": events})
    if "needle" in selected:
        summary["needle"] = phase_needle(args, base_env, args.shim_dir, arm_dir, {"lock_events": events})
        write_json(arm_dir / "summary.json", {"phases": summary, "lock_events": events})
    if "verify_profile" in selected:
        summary["verify_profile"] = phase_verify_profile(args, base_env, args.shim_dir, arm_dir, {"lock_events": events})
        write_json(arm_dir / "summary.json", {"phases": summary, "lock_events": events})
    run_info["finished_utc"] = now_utc()
    run_info["lock_events"] = events
    write_json(arm_dir / "run.json", run_info)
    write_json(arm_dir / "summary.json", {"phases": summary, "lock_events": events})
    print(f"DONE {arm_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
