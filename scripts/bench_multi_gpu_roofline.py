#!/usr/bin/env python3
"""Multi-GPU profile roofline: theoretical limits vs achieved decode/prefill.

Probes every visible NVIDIA GPU (driver API via ctypes, `nvidia-smi` fallback),
derives the hardware roofline for the Qwen4-35B-A3B geometry, then (optionally)
boots the engine under `DRAGHAENGINE_PROFILE=multi-gpu` and measures decode and
prefill throughput against that roofline (target: ``--target``, default 0.85).

Examples
--------
Probe + print theoretical limits only (no GPU work, no lock needed)::

    python3 scripts/bench_multi_gpu_roofline.py --probe-only

Measure the engine under the shared GPU lock (Linux)::

    flock /tmp/qwen4_gpu.lock -c "python3 scripts/bench_multi_gpu_roofline.py \\
        --binary target/release/examples/genai_perf_server \\
        --model-path ~/models/Qwen4-35B-A3B-FP8 \\
        --shim-dir build/release/cuda_shims --out reports/multi_gpu_roofline.json"

Offline planning for architectures not attached to this host::

    python3 scripts/bench_multi_gpu_roofline.py --probe-only --simulate t4_16gb:4
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

GIB = 1024.0 ** 3

# CUdevice_attribute ids (cuda.h)
CU_ATTR_MAX_THREADS_PER_BLOCK = 1
CU_ATTR_CLOCK_RATE = 13  # kHz, SM boost clock
CU_ATTR_MULTIPROCESSOR_COUNT = 16
CU_ATTR_MEMORY_CLOCK_RATE = 36  # kHz
CU_ATTR_GLOBAL_MEMORY_BUS_WIDTH = 37  # bits
CU_ATTR_L2_CACHE_SIZE = 38
CU_ATTR_CC_MAJOR = 75
CU_ATTR_CC_MINOR = 76

# Dense tensor-core FLOPs per SM per clock (FMA = 2 FLOPs).  These are the
# architectural rates; `theoretical_peak_tflops` multiplies by SM count and the
# reported max SM clock.  Evidence for sm_120: G7e measured 452 BF16 / 883 FP8
# TFLOP/s with 188 SMs @ 2.43 GHz => 989 / 1933 FLOP/clk/SM ~= 1024 / 2048.
def tensor_flops_per_clk_sm(major: int, minor: int) -> tuple[float, float]:
    """(bf16_fp16_flops_per_clk_sm, fp8_flops_per_clk_sm); fp8=0 => no native FP8 TC.

    Supported architectures are sm_75 (Turing) onwards (the oldest compute
    capability CUDA 13 still compiles); sm_70/Volta (major == 7, minor == 0) is
    unsupported and returns zeros so the roofline flags it.
    """
    if major == 7:
        if minor == 5:
            return 512.0, 0.0  # Turing T4/RTX 20xx: FP16 TC only
        return 0.0, 0.0  # sm_70 (V100) unsupported
    if major == 8:
        if minor in (0, 2):
            return 2048.0, 0.0  # A100/A30: BF16/FP16 dense, no FP8
        if minor == 9:
            return 1024.0, 2048.0  # Ada (L40S, RTX 40xx): FP8 TC at 2x BF16
        return 1024.0, 0.0  # GA10x (RTX 30xx, A10/A40): BF16/FP16 only
    if major == 9:
        return 4096.0, 8192.0  # Hopper H100/H200
    if major == 10:
        return 8192.0, 16384.0  # Blackwell datacenter (B100/B200)
    if major == 12:
        return 1024.0, 2048.0  # Blackwell workstation/consumer (RTX PRO 6000, RTX 50xx)
    return 1024.0, 0.0


def supports_fp8_tc(major: int, minor: int) -> bool:
    return tensor_flops_per_clk_sm(major, minor)[1] > 0.0


def kv_bytes_per_token_for(major: int, minor: int) -> int:
    """KV+indexer bytes per token across all full-attention layers.

    Production geometry: 10 QSA layers x 2 KV heads x 256 dim x K,V = 10,240
    scalars/token + 320 indexer scalars/token.  FP4 KV + INT8 indexer (measured
    production format) = 6,120 B/token; FP8 KV = 11,520 B/token; BF16 KV =
    20,480 + 640 = 21,120 B/token.  FP4 KV kernels require sm_89+/sm_100/sm_120;
    older cards use FP8 (sm_89+) or BF16 (sm_75/80).  sm_70 is unsupported
    (zeros => BF16), which callers should treat as an unsupported device.
    """
    if not supports_fp8_tc(major, minor):
        return 21120
    if major == 8 and minor == 9:
        return 11520  # FP4 KV fallback on Ada unless kernels support it
    if major in (10, 12):
        return 6120
    return 11520  # sm_90


@dataclass
class GpuSpec:
    ordinal: int
    name: str
    major: int
    minor: int
    sm_count: int
    total_vram_bytes: int
    free_vram_bytes: int
    sm_clock_mhz: float
    mem_clock_mhz: float
    bus_width_bits: int
    l2_bytes: int = 0
    source: str = "libcuda"

    @property
    def sm(self) -> int:
        return self.major * 10 + self.minor

    @property
    def theoretical_mem_bw_gbps(self) -> float:
        if self.mem_clock_mhz <= 0 or self.bus_width_bits <= 0:
            return 0.0
        # DDR: transfers on both edges; bus width in bits => bytes = bits / 8.
        return self.mem_clock_mhz * 1e6 * 2.0 * (self.bus_width_bits / 8.0) / 1e9

    def peak_tflops(self, dtype: str) -> float:
        bf16_clk, fp8_clk = tensor_flops_per_clk_sm(self.major, self.minor)
        if dtype == "fp8":
            if fp8_clk <= 0:
                return 0.0  # no native FP8 tensor core on this arch
            per_clk = fp8_clk
        else:
            per_clk = bf16_clk
        return per_clk * self.sm_count * (self.sm_clock_mhz / 1000.0) / 1000.0

    @property
    def effective_weight_dtype(self) -> str:
        """Precision the roofline assumes for FP8-block MoE weights on this card."""
        if self.major == 7 and self.minor != 5:
            return "unsupported (sm_70)"
        if supports_fp8_tc(self.major, self.minor):
            return "fp8"
        return "fp16" if self.major == 7 else "bf16"

    @property
    def effective_tflops(self) -> float:
        return self.peak_tflops(self.effective_weight_dtype)

    @property
    def kv_bytes_per_token(self) -> int:
        return kv_bytes_per_token_for(self.major, self.minor)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ordinal": self.ordinal,
            "name": self.name,
            "compute_capability": f"{self.major}.{self.minor}",
            "sm_count": self.sm_count,
            "total_vram_gib": round(self.total_vram_bytes / GIB, 2),
            "free_vram_gib": round(self.free_vram_bytes / GIB, 2),
            "sm_clock_mhz": round(self.sm_clock_mhz, 1),
            "mem_clock_mhz": round(self.mem_clock_mhz, 1),
            "bus_width_bits": self.bus_width_bits,
            "l2_mib": round(self.l2_bytes / (1024.0 * 1024.0), 1),
            "theoretical_mem_bw_gbps": round(self.theoretical_mem_bw_gbps, 1),
            "bf16_fp16_peak_tflops": round(self.peak_tflops("bf16"), 1),
            "fp8_peak_tflops": round(self.peak_tflops("fp8"), 1),
            "effective_weight_dtype": self.effective_weight_dtype,
            "effective_peak_tflops": round(self.effective_tflops, 1),
            "supports_fp8_tensor_core": supports_fp8_tc(self.major, self.minor),
            "kv_bytes_per_token": self.kv_bytes_per_token,
            "source": self.source,
        }


# Sustained-ish reference presets for offline planning (sm75/sm80/sm89/sm90/sm120).
# Supported architectures are sm_75 onwards (CUDA 13 minimum); sm_70/V100 is not
# supported. Fields: major, minor, sm_count, vram_gib, sm_clock_mhz, mem_clock_mhz,
# bus_width_bits, link.
PRESET_SPECS: dict[str, dict[str, Any]] = {
    "t4_16gb": dict(name="NVIDIA Tesla T4", major=7, minor=5, sm_count=40,
                    vram=16, sm_clock=1590, mem_clock=5001, bus=256, link=13.0),
    "a100_sxm_80gb": dict(name="NVIDIA A100-SXM4-80GB", major=8, minor=0, sm_count=108,
                          vram=80, sm_clock=1410, mem_clock=1215, bus=5120, link=25.0),
    "a100_pcie_40gb": dict(name="NVIDIA A100-PCIE-40GB", major=8, minor=0, sm_count=108,
                           vram=40, sm_clock=1410, mem_clock=1215, bus=5120, link=25.0),
    "l40s_48gb": dict(name="NVIDIA L40S", major=8, minor=9, sm_count=142,
                      vram=48, sm_clock=2520, mem_clock=1125, bus=3840, link=25.0),
    "h100_sxm_80gb": dict(name="NVIDIA H100 80GB HBM3", major=9, minor=0, sm_count=132,
                          vram=80, sm_clock=1980, mem_clock=2619, bus=5120, link=450.0),
    "h200_sxm_141gb": dict(name="NVIDIA H200", major=9, minor=0, sm_count=132,
                           vram=141, sm_clock=1980, mem_clock=2390, bus=6144, link=450.0),
    "rtx_pro_6000_96gb": dict(name="NVIDIA RTX PRO 6000 Blackwell Server Edition", major=12, minor=0,
                              sm_count=188, vram=96, sm_clock=2430, mem_clock=12481, bus=512,
                              link=55.0),
}


def preset_spec(name: str, count: int, ordinal_base: int = 0) -> list[GpuSpec]:
    p = PRESET_SPECS[name]
    return [
        GpuSpec(
            ordinal=ordinal_base + i,
            name=p["name"],
            major=p["major"],
            minor=p["minor"],
            sm_count=p["sm_count"],
            total_vram_bytes=int(p["vram"] * GIB),
            free_vram_bytes=int(p["vram"] * GIB),
            sm_clock_mhz=float(p["sm_clock"]),
            mem_clock_mhz=float(p["mem_clock"]),
            bus_width_bits=int(p["bus"]),
            source="preset",
        )
        for i in range(count)
    ]


def preset_link_gbps(name: str) -> float:
    return float(PRESET_SPECS[name]["link"])


def probe_gpus_libcuda() -> list[GpuSpec]:
    libname = "nvcuda.dll" if os.name == "nt" else "libcuda.so.1"
    try:
        cuda = ctypes.CDLL(libname)
    except OSError:
        cuda = None
    if cuda is None:
        raise RuntimeError(f"cannot load {libname}")
    if cuda.cuInit(0) != 0:
        raise RuntimeError("cuInit failed")
    count = ctypes.c_int(0)
    if cuda.cuDeviceGetCount(ctypes.byref(count)) != 0 or count.value <= 0:
        raise RuntimeError("no CUDA devices")

    def attr(dev: int, a: int) -> int:
        val = ctypes.c_int(0)
        rc = cuda.cuDeviceGetAttribute(ctypes.byref(val), a, dev)
        return val.value if rc == 0 else 0

    specs: list[GpuSpec] = []
    for ordinal in range(count.value):
        dev = ctypes.c_int(0)
        if cuda.cuDeviceGet(ctypes.byref(dev), ordinal) != 0:
            continue
        name_buf = ctypes.create_string_buffer(256)
        cuda.cuDeviceGetName(name_buf, 256, dev)
        total = ctypes.c_size_t(0)
        cuda.cuDeviceTotalMem_v2(ctypes.byref(total), dev)
        free = total.value
        try:
            f = ctypes.c_size_t(0)
            t = ctypes.c_size_t(0)
            if cuda.cuMemGetInfo_v2(ctypes.byref(f), ctypes.byref(t)) == 0 and t.value > 0:
                free, total_v = f.value, t.value
            else:
                total_v = total.value
        except Exception:
            total_v = total.value
        specs.append(
            GpuSpec(
                ordinal=ordinal,
                name=name_buf.value.decode("utf-8", "replace"),
                major=attr(dev, CU_ATTR_CC_MAJOR),
                minor=attr(dev, CU_ATTR_CC_MINOR),
                sm_count=attr(dev, CU_ATTR_MULTIPROCESSOR_COUNT),
                total_vram_bytes=int(total_v),
                free_vram_bytes=int(free),
                sm_clock_mhz=attr(dev, CU_ATTR_CLOCK_RATE) / 1000.0,
                mem_clock_mhz=attr(dev, CU_ATTR_MEMORY_CLOCK_RATE) / 1000.0,
                bus_width_bits=attr(dev, CU_ATTR_GLOBAL_MEMORY_BUS_WIDTH),
                l2_bytes=attr(dev, CU_ATTR_L2_CACHE_SIZE),
                source="libcuda",
            )
        )
    if not specs:
        raise RuntimeError("libcuda reported zero devices")
    return specs


def probe_gpus_nvidia_smi() -> list[GpuSpec]:
    smi = shutil.which("nvidia-smi")
    if smi is None:
        raise RuntimeError("nvidia-smi not found")
    out = subprocess.check_output(
        [smi, "--query-gpu=index,name,compute_cap,memory.total,memory.free,clocks.max.sm,"
              "clocks.max.memory", "--format=csv,noheader"],
        text=True,
    )
    specs: list[GpuSpec] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            continue
        cap = parts[2].replace(".", " ")
        major, minor = [int(x) for x in cap.split()[:2]]
        mem_total = float(parts[3].split()[0]) * 1024 * 1024
        mem_free = float(parts[4].split()[0]) * 1024 * 1024
        sm_clock = float(parts[5].split()[0])
        mem_clock = float(parts[6].split()[0])
        # nvidia-smi does not expose bus width; use the arch table.
        bus = 5120 if major == 9 else 5120 if (major == 8 and minor == 0) else 512
        specs.append(
            GpuSpec(
                ordinal=int(parts[0]),
                name=parts[1],
                major=major,
                minor=minor,
                sm_count=0,
                total_vram_bytes=int(mem_total),
                free_vram_bytes=int(mem_free),
                sm_clock_mhz=sm_clock,
                mem_clock_mhz=mem_clock,
                bus_width_bits=bus,
                source="nvidia-smi",
            )
        )
    return specs


def probe_gpus() -> list[GpuSpec]:
    try:
        return probe_gpus_libcuda()
    except Exception as exc:  # pragma: no cover - depends on host
        print(f"[roofline] libcuda probe failed ({exc}); falling back to nvidia-smi", file=sys.stderr)
        return probe_gpus_nvidia_smi()


# ---------------------------------------------------------------------------
# Model geometry & roofline (mirrors multi_gpu/src/model.rs and the FP8 profile)
# ---------------------------------------------------------------------------

@dataclass
class ModelGeometry:
    hidden_size: int
    num_hidden_layers: int
    vocab_size: int
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    hc_count: int
    hc_lowrank: int
    full_attn_layers: int
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    layer_types: list[str] = field(default_factory=list)

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "ModelGeometry":
        tc = cfg.get("text_config", cfg)
        layer_types = tc.get("layer_types") or []
        if not layer_types:
            interval = int(tc.get("full_attention_interval", 4) or 4)
            n = int(tc["num_hidden_layers"])
            layer_types = ["full_attention" if (i + 1) % interval == 0 else "linear_attention"
                           for i in range(n)]
        full = sum(1 for t in layer_types if t == "full_attention" or t == "qsa")
        return cls(
            hidden_size=int(tc["hidden_size"]),
            num_hidden_layers=int(tc["num_hidden_layers"]),
            vocab_size=int(tc.get("vocab_size", 248320)),
            num_experts=int(tc["num_experts"]),
            num_experts_per_tok=int(tc["num_experts_per_tok"]),
            moe_intermediate_size=int(tc["moe_intermediate_size"]),
            shared_expert_intermediate_size=int(tc.get("shared_expert_intermediate_size", 512)),
            num_attention_heads=int(tc["num_attention_heads"]),
            num_key_value_heads=int(tc["num_key_value_heads"]),
            head_dim=int(tc["head_dim"]),
            hc_count=int(tc.get("hc_count", 4)),
            hc_lowrank=int(tc.get("hc_lowrank", 256)),
            full_attn_layers=full,
            linear_num_key_heads=int(tc.get("linear_num_key_heads", 16)),
            linear_num_value_heads=int(tc.get("linear_num_value_heads", 32)),
            linear_key_head_dim=int(tc.get("linear_key_head_dim", 128)),
            linear_value_head_dim=int(tc.get("linear_value_head_dim", 128)),
            indexer_n_heads=int(tc.get("indexer_n_heads", 4)),
            indexer_kv_heads=int(tc.get("indexer_kv_heads", 1)),
            indexer_head_dim=int(tc.get("indexer_head_dim", 128)),
            indexer_budget=int(tc.get("indexer_budget", 2048)),
            layer_types=layer_types,
        )

    def gdn_qkv_width(self) -> int:
        return (self.linear_num_key_heads * self.linear_key_head_dim * 2
                + self.linear_num_value_heads * self.linear_value_head_dim)

    def gdn_value_width(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    def layer_dense_elems(self, is_full_attn: bool) -> int:
        h = self.hidden_size
        if is_full_attn:
            qkv = (2 * self.num_attention_heads * self.head_dim
                   + 2 * self.num_key_value_heads * self.head_dim
                   + (self.indexer_n_heads + self.indexer_kv_heads) * self.indexer_head_dim) * h
            out = self.num_attention_heads * self.head_dim * h
            attn = qkv + out
        else:
            fused_rows = (self.gdn_qkv_width() + self.gdn_value_width()
                          + 2 * self.linear_num_value_heads)
            attn = (fused_rows * h + self.gdn_value_width() * h
                    + 2 * h * self.linear_num_value_heads)
        hc = 2 * self.hc_count * (h * self.hc_count + h * self.hc_lowrank + self.hc_count)
        shared = 3 * h * self.shared_expert_intermediate_size
        norms = 4 * h
        return attn + hc + shared + norms

    def expert_elems(self) -> int:
        return 3 * self.hidden_size * self.moe_intermediate_size

    def dense_params(self, include_lm_head: bool = True) -> float:
        layers = 0
        for i in range(self.num_hidden_layers):
            is_full = (self.layer_types[i] == "full_attention") if i < len(self.layer_types) else (i % 4 == 3)
            layers += self.layer_dense_elems(is_full)
        embed = self.vocab_size * self.hidden_size
        lm_head = self.vocab_size * self.hidden_size if include_lm_head else 0
        return float(layers + embed + lm_head)

    def active_expert_params(self) -> float:
        return float(self.num_experts_per_tok * self.expert_elems() * self.num_hidden_layers)

    def total_params(self, include_ple: bool = False) -> float:
        # dense_params() includes shared experts once per layer and the lm_head;
        # total weights add all routed experts (num_experts instead of k active).
        return (self.dense_params()
                + self.expert_elems() * self.num_experts * self.num_hidden_layers)

    def active_params_per_token(self, include_lm_head: bool, include_shared: bool = True) -> float:
        """Dense (non-shared-expert) + shared expert + k routed experts per layer."""
        dense_layers = self.dense_params(include_lm_head=include_lm_head) - self.vocab_size * self.hidden_size
        if not include_shared:
            dense_layers -= self.num_hidden_layers * 3 * self.hidden_size * self.shared_expert_intermediate_size
        return dense_layers + self.active_expert_params()

    def active_weight_bytes_per_token(
        self,
        include_lm_head: bool = True,
        expert_bytes: float = 1.0,
        dense_bytes: float = 2.0,
        lm_head_bytes: float = 2.0,
    ) -> float:
        """Bytes streamed from HBM per generated token (weights only, excludes KV read)."""
        dense_layers_elems = 0
        for i in range(self.num_hidden_layers):
            is_full = (self.layer_types[i] == "full_attention") if i < len(self.layer_types) else (i % 4 == 3)
            dense_layers_elems += self.layer_dense_elems(is_full)
        expert_elems_active = self.num_experts_per_tok * self.expert_elems() * self.num_hidden_layers
        lm_head_elems = self.vocab_size * self.hidden_size if include_lm_head else 0
        return dense_layers_elems * dense_bytes + expert_elems_active * expert_bytes + lm_head_elems * lm_head_bytes

    def kv_read_bytes_per_token(self, context_len: int, kv_bytes_per_token: int) -> float:
        if context_len <= 0:
            return 0.0
        per_layer = kv_bytes_per_token / max(self.full_attn_layers, 1)
        return float(self.full_attn_layers * min(context_len, self.indexer_budget) * per_layer)


@dataclass
class Roofline:
    """Theoretical roofline for a fleet (even weight/KV sharding across devices)."""

    devices: list[GpuSpec]
    model: ModelGeometry
    context_len: int
    link_gbps: float
    parallel_rank: int  # TP/EP width used for the collective model
    rank: int = 0

    @property
    def count(self) -> int:
        return len(self.devices)

    @property
    def aggregate_bw_gbps(self) -> float:
        return sum(d.theoretical_mem_bw_gbps for d in self.devices)

    @property
    def aggregate_tflops(self) -> float:
        return sum(d.effective_tflops for d in self.devices)

    @property
    def weight_dtype(self) -> str:
        """Effective compute dtype for the FP8-block MoE weights on this fleet."""
        return self.devices[0].effective_weight_dtype

    def bytes_per_token_decode(self, kv_bytes_override: Optional[int] = None) -> float:
        n = self.count
        # Even sharding: every GPU holds 1/n of weights and 1/n of KV.
        weights = self.model.active_weight_bytes_per_token() / n
        kv_per_tok = kv_bytes_override if kv_bytes_override is not None else self.devices[0].kv_bytes_per_token
        kv = self.model.kv_read_bytes_per_token(self.context_len, kv_per_tok) / n
        return weights + kv

    def collective_bytes_per_token(self) -> float:
        """All-reduce bytes per token for TP-rank collectives (2 all-reduces/layer, BF16)."""
        r = max(self.parallel_rank, 1)
        if r <= 1:
            return 0.0
        h = self.model.hidden_size
        layers = self.model.num_hidden_layers
        # ring all-reduce: 2*(r-1)/r * payload, payload = BF16 hidden vector
        return 2.0 * (r - 1) / r * (h * 2) * layers * 2

    def decode_roofline(self, batch_size: int = 1, tokens_per_step: float = 1.0) -> dict[str, Any]:
        """Decode roofline.

        At batch ``B`` one step streams the sharded active weights once and
        reads KV for each of the B sequences, producing up to ``B * tokens_per_step``
        tokens (``tokens_per_step`` > 1 models speculative/MTP verification,
        which amortizes weight bytes over the accepted draft tokens).
        """
        b = max(batch_size, 1)
        tps = max(tokens_per_step, 1.0)
        weights = self.model.active_weight_bytes_per_token() / self.count
        kv = self.bytes_per_token_decode() - weights
        bytes_per_step = weights + kv * b
        out_tokens_per_step = b * tps
        mem_tok_s = (self.aggregate_bw_gbps * 1e9 / bytes_per_step * out_tokens_per_step
                     if bytes_per_step > 0 else 0.0)
        active = self.model.active_params_per_token(include_lm_head=True)
        flops_per_step = 2.0 * active * out_tokens_per_step
        compute_tok_s = (self.aggregate_tflops * 1e12 / flops_per_step * out_tokens_per_step
                         if flops_per_step > 0 else 0.0)
        comm_bytes = self.collective_bytes_per_token()
        comm_us = comm_bytes / (self.link_gbps * 1e3) if self.link_gbps > 0 else 0.0
        comm_tok_s = (1e6 / comm_us) * out_tokens_per_step if comm_us > 0 else float("inf")
        theoretical = min(mem_tok_s, compute_tok_s, comm_tok_s)
        return {
            "batch_size": b,
            "tokens_per_step": tps,
            "bytes_per_step": bytes_per_step,
            "bytes_per_token_amortized": bytes_per_step / b,
            "theoretical_decode_tok_s": theoretical,
            "memory_bound_tok_s": mem_tok_s,
            "compute_cap_tok_s": compute_tok_s,
            "comm_cap_tok_s": (comm_tok_s if comm_bytes > 0 else None),
            "comm_us_per_step": comm_us,
            "aggregate_bw_gbps": self.aggregate_bw_gbps,
            "bound": ("memory" if theoretical == mem_tok_s
                      else "compute" if theoretical == compute_tok_s else "communication"),
        }

    def prefill_roofline(self) -> dict[str, Any]:
        active = self.model.active_params_per_token(include_lm_head=False)
        flops_per_tok = 2.0 * active
        compute_tok_s = self.aggregate_tflops * 1e12 / flops_per_tok if flops_per_tok > 0 else 0.0
        comm_bytes = self.collective_bytes_per_token()
        comm_us = comm_bytes / (self.link_gbps * 1e3) if self.link_gbps > 0 else 0.0
        comm_tok_s = 1e6 / comm_us if comm_us > 0 else float("inf")
        theoretical = min(compute_tok_s, comm_tok_s)
        return {
            "active_params_prefill": active,
            "flops_per_token": flops_per_tok,
            "theoretical_prefill_tok_s": theoretical,
            "compute_bound_tok_s": compute_tok_s,
            "comm_cap_tok_s": (comm_tok_s if comm_bytes > 0 else None),
            "aggregate_effective_tflops": self.aggregate_tflops,
            "effective_weight_dtype": self.weight_dtype,
            "bound": "compute" if theoretical == compute_tok_s else "communication",
        }


# ---------------------------------------------------------------------------
# Optional hardware microbenchmark (copy BW + dense BF16 GEMM TFLOP/s)
# ---------------------------------------------------------------------------

def run_microbench(matmul_n: int = 8192, copy_gib: float = 1.0, iters: int = 10) -> dict[str, Any]:
    """Measure practical memory bandwidth and dense GEMM TFLOPS via torch."""
    try:
        import torch  # type: ignore
    except Exception as exc:
        return {"available": False, "error": f"torch import failed: {exc}"}
    if not torch.cuda.is_available():
        return {"available": False, "error": "torch.cuda not available"}
    result: dict[str, Any] = {"available": True, "torch": torch.__version__}
    try:
        nbytes = int(copy_gib * GIB)
        src = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
        dst = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
        for _ in range(3):
            dst.copy_(src)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            dst.copy_(src)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        result["copy_gbps"] = round(2.0 * nbytes * iters / dt / 1e9, 1)
        del src, dst
    except Exception as exc:
        result["copy_error"] = str(exc)
    try:
        a = torch.randn(matmul_n, matmul_n, dtype=torch.bfloat16, device="cuda")
        b = torch.randn(matmul_n, matmul_n, dtype=torch.bfloat16, device="cuda")
        for _ in range(3):
            torch.matmul(a, b)
        torch.cuda.synchronize()
        iters2 = 5
        t0 = time.perf_counter()
        for _ in range(iters2):
            torch.matmul(a, b)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        result["bf16_gemm_tflops"] = round(2.0 * matmul_n ** 3 * iters2 / dt / 1e12, 1)
        del a, b
        torch.cuda.empty_cache()
    except Exception as exc:
        result["gemm_error"] = str(exc)
    return result


# ---------------------------------------------------------------------------
# Engine measurement (server + bench_paper_parity)
# ---------------------------------------------------------------------------

def measure_decode_and_prefill(args: argparse.Namespace) -> dict[str, Any]:
    sys.path.insert(0, str(args.repo / "scripts"))
    from perf_gate import pick_port, stop_proc, wait_health  # type: ignore

    port = pick_port()
    url = f"http://127.0.0.1:{port}"
    cmd = [
        str(args.binary), "--model", args.model, "--model-path", str(args.model_path),
        "--load-format", "cuda", "--host", "127.0.0.1", "--port", str(port),
        "--chunked-prefill", "--max-num-batched-tokens", str(args.prefill_chunk),
        "--max-model-len", "524288", "--max-num-seqs", "64",
        "--gpu-memory-utilization", "0.85", "--mtp-spec-steps", "2",
        "--answer-room", "off", "--disable-prefix-cache",
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith("DRAGHAENGINE_")}
    env.update({
        "DRAGHAENGINE_PROFILE": args.profile,
        "DRAGHAENGINE_CUDA_SHIM_DIR": str(args.shim_dir),
    })
    if args.model_parallel:
        env["DRAGHAENGINE_MULTI_GPU_STRATEGY"] = args.model_parallel
    out_dir = args.out.parent if args.out else Path.cwd()
    out_dir.mkdir(parents=True, exist_ok=True)
    server_log = out_dir / "multi_gpu_roofline_server.log"
    (out_dir / "multi_gpu_roofline_server_config.json").write_text(
        json.dumps({"command": cmd, "env": {k: v for k, v in env.items() if k.startswith("DRAGHAENGINE_")}},
                   indent=2) + "\n", encoding="utf-8")
    measured: dict[str, Any] = {}
    with server_log.open("wb") as log:
        proc = subprocess.Popen(cmd, cwd=args.repo, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            ready, reason = wait_health(url, proc, timeout_s=args.startup_timeout)
            if not ready:
                raise RuntimeError(f"server {reason}; see {server_log}")
            parity = str(args.repo / "scripts" / "bench_paper_parity.py")

            def run_parity(label: str, workloads: str, cells: str, concurrency: int,
                           warmup: int, requests: int, repeats: int) -> dict[str, Any]:
                report = out_dir / f"multi_gpu_roofline_{label}.json"
                pcmd = [
                    sys.executable, parity, "--model", args.model, "--url", url,
                    "--server-pid", str(proc.pid), "--engine-label", label,
                    "--workloads", workloads, "--fixed-cells", cells,
                    "--concurrency", str(concurrency), "--warmup", str(warmup),
                    "--requests", str(requests), "--repeats", str(repeats),
                    "--chat-max-tokens", "256", "--out-json", str(report),
                ]
                subprocess.run(pcmd, check=True, stdout=subprocess.DEVNULL,
                               stderr=subprocess.STDOUT, timeout=args.bench_timeout)
                return json.loads(report.read_text(encoding="utf-8"))

            # Decode: C=1 (latency / per-user tok/s) and C=64 (aggregate throughput)
            for c, warmup, requests in [(1, 3, 8), (64, 32, 64)]:
                rep = run_parity(f"decode_c{c}", "W-fixed", "1024/256", c, warmup, requests, 2)
                cell = rep["results"][0]
                rows = cell["summary"]["per_repeat"]
                measured[f"decode_c{c}"] = {
                    "agg_out_tok_s": statistics.mean(r["agg_out_tps"] for r in rows),
                    "per_user_tok_s": statistics.mean(r["per_user_tps"] for r in rows),
                    "tpot_ms": statistics.mean(r["tpot_p50_ms"] for r in rows),
                    "ttft_ms": statistics.mean(r["ttft_p50_ms"] for r in rows),
                }
            # Prefill: short-prompt compute-bound cells (output 1 token)
            rep = run_parity("prefill", "W-fixed", "8192/1,16384/1", 1, 1, 2, 2)
            prefill: dict[str, Any] = {}
            for cell in rep["results"]:
                rows = cell["summary"]["per_repeat"]
                prefill[cell["cell"]] = statistics.mean(
                    r["total_prompt_tokens"] / r["wall_s"] for r in rows if r["wall_s"] > 0)
            measured["prefill_input_tok_s"] = prefill
        finally:
            stop_proc(proc, 15)
    return measured


def evaluate_against_roofline(
    devices: list[GpuSpec],
    model: ModelGeometry,
    args: argparse.Namespace,
    measured: Optional[dict[str, Any]],
) -> dict[str, Any]:
    rank = args.tp_rank if args.tp_rank > 0 else len(devices)
    rf = Roofline(devices=devices, model=model, context_len=args.context_len,
                  link_gbps=args.link_gbps, parallel_rank=rank)
    report: dict[str, Any] = {
        "profile": args.profile,
        "hardware": {
            "device_count": len(devices),
            "devices": [d.to_dict() for d in devices],
            "aggregate_theoretical_mem_bw_gbps": round(rf.aggregate_bw_gbps, 1),
            "aggregate_effective_tflops": round(rf.aggregate_tflops, 1),
            "effective_weight_dtype": rf.weight_dtype,
        },
        "model": {
            "hidden_size": model.hidden_size,
            "num_hidden_layers": model.num_hidden_layers,
            "num_experts": model.num_experts,
            "num_experts_per_tok": model.num_experts_per_tok,
            "total_params_b": round(model.total_params() / 1e9, 2),
            "active_params_per_token_b": round(model.active_params_per_token(True) / 1e9, 2),
            "active_weight_bytes_per_token": model.active_weight_bytes_per_token(),
            "kv_bytes_per_token": devices[0].kv_bytes_per_token,
        },
        "roofline": {
            "decode": rf.decode_roofline(batch_size=1, tokens_per_step=args.mtp_tokens_per_step),
            "decode_b64": rf.decode_roofline(batch_size=64, tokens_per_step=args.mtp_tokens_per_step),
            "prefill": rf.prefill_roofline(),
        },
        "microbench": args.microbench_result,
    }
    if measured:
        pre = rf.prefill_roofline()
        achieved: dict[str, Any] = {"decode": {}, "prefill": {}}
        for key, batch in (("decode_c1", 1), ("decode_c64", 64)):
            m = measured.get(key)
            if not m:
                continue
            dec = rf.decode_roofline(batch_size=batch, tokens_per_step=args.mtp_tokens_per_step)
            # C=1 uses per-user tok/s, C=64 uses aggregate throughput
            tok_s = m["per_user_tok_s"] if key == "decode_c1" else m["agg_out_tok_s"]
            achieved["decode"][key] = {
                **m,
                "roofline": dec,
                "effective_tok_s": tok_s,
                "pct_of_theoretical": round(100.0 * tok_s / dec["theoretical_decode_tok_s"], 1)
                if dec["theoretical_decode_tok_s"] else None,
                "target_tok_s_at_target_pct": round(dec["theoretical_decode_tok_s"] * args.target, 1),
            }
        for cell, tok_s in measured.get("prefill_input_tok_s", {}).items():
            achieved["prefill"][cell] = {
                "input_tok_s": tok_s,
                "pct_of_theoretical": round(100.0 * tok_s / pre["theoretical_prefill_tok_s"], 1)
                if pre["theoretical_prefill_tok_s"] else None,
                "target_tok_s_at_target_pct": round(pre["theoretical_prefill_tok_s"] * args.target, 1),
            }
        report["measured"] = measured
        report["achieved"] = achieved
    return report


def format_report(report: dict[str, Any], target: float) -> str:
    hw = report["hardware"]
    lines = [
        f"profile={report.get('profile')} devices={hw['device_count']} "
        f"aggregate_bw={hw['aggregate_theoretical_mem_bw_gbps']} GB/s "
        f"aggregate_eff_tflops={hw['aggregate_effective_tflops']} ({hw['effective_weight_dtype']})",
    ]
    for d in hw["devices"]:
        lines.append(
            f"  gpu{d['ordinal']} {d['name']} sm{d['compute_capability']} {d['sm_count']} SM "
            f"{d['total_vram_gib']} GiB bw={d['theoretical_mem_bw_gbps']} GB/s "
            f"bf16={d['bf16_fp16_peak_tflops']} fp8={d['fp8_peak_tflops']} "
            f"eff={d['effective_peak_tflops']} {d['effective_weight_dtype']}"
        )
    m = report["model"]
    lines.append(
        f"model: {m['total_params_b']}B total, {m['active_params_per_token_b']}B active/token, "
        f"{m['active_weight_bytes_per_token'] / 1e9:.2f} GB weights/token, "
        f"{m['kv_bytes_per_token']} B KV/token"
    )
    dec = report["roofline"]["decode"]
    pre = report["roofline"]["prefill"]
    lines.append(
        f"roofline decode (B=1): {dec['bytes_per_step'] / 1e9:.2f} GB/step -> "
        f"{dec['memory_bound_tok_s']:.1f} tok/s memory-bound, "
        f"{dec['compute_cap_tok_s']:.0f} tok/s compute cap"
        + (f", comm cap {dec['comm_cap_tok_s']:.0f} tok/s" if dec.get("comm_cap_tok_s") else "")
        + f" => theoretical {dec['theoretical_decode_tok_s']:.1f} tok/s [{dec['bound']}-bound] "
          f"(target {target * 100:.0f}% = {dec['theoretical_decode_tok_s'] * target:.1f})"
    )
    dec64 = report["roofline"].get("decode_b64")
    if dec64:
        lines.append(
            f"roofline decode (B=64): {dec64['bytes_per_step'] / 1e9:.2f} GB/step -> "
            f"{dec64['memory_bound_tok_s']:.0f} tok/s memory-bound, "
            f"{dec64['compute_cap_tok_s']:.0f} tok/s compute cap => theoretical "
            f"{dec64['theoretical_decode_tok_s']:.0f} tok/s [{dec64['bound']}-bound]"
        )
    lines.append(
        f"roofline prefill: {pre['flops_per_token'] / 1e9:.2f} GFLOP/token -> "
        f"{pre['compute_bound_tok_s']:.0f} tok/s compute-bound"
        + (f", comm cap {pre['comm_cap_tok_s']:.0f} tok/s" if pre.get("comm_cap_tok_s") else "")
        + f" => theoretical {pre['theoretical_prefill_tok_s']:.0f} tok/s (target {target * 100:.0f}% = "
          f"{pre['theoretical_prefill_tok_s'] * target:.0f})"
    )
    if "achieved" in report:
        ach = report["achieved"]
        for key, v in ach.get("decode", {}).items():
            lines.append(f"  measured {key}: {v['effective_tok_s']:.1f} tok/s "
                         f"= {v['pct_of_theoretical']}% of theoretical")
        for cell, v in ach.get("prefill", {}).items():
            lines.append(f"  measured prefill {cell}: {v['input_tok_s']:.0f} input tok/s "
                         f"= {v['pct_of_theoretical']}% of theoretical")
    mb = report.get("microbench")
    if mb:
        if mb.get("available"):
            lines.append(f"microbench (torch {mb.get('torch')}): copy={mb.get('copy_gbps')} GB/s, "
                         f"bf16 gemm={mb.get('bf16_gemm_tflops')} TFLOP/s")
        else:
            lines.append(f"microbench unavailable: {mb.get('error')}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--model-path", type=Path, help="Qwen4 checkpoint dir (config.json)")
    parser.add_argument("--model", default="Qwen4-35B-A3B-FP8")
    parser.add_argument("--binary", type=Path, help="genai_perf_server binary (enables measurement)")
    parser.add_argument("--shim-dir", type=Path, help="CUDA shim dir")
    parser.add_argument("--profile", default="multi-gpu")
    parser.add_argument("--model-parallel", default="", help="DRAGHAENGINE_MULTI_GPU_STRATEGY override")
    parser.add_argument("--probe-only", action="store_true", help="print roofline, do not start a server")
    parser.add_argument("--simulate", action="append", default=[],
                        help="offline preset fleet, e.g. a100_sxm_80gb:2 (repeatable)")
    parser.add_argument("--target", type=float, default=0.85, help="fraction of theoretical roofline to flag")
    parser.add_argument("--context-len", type=int, default=1024, help="decode context length for KV read term")
    parser.add_argument("--mtp-tokens-per-step", type=float, default=1.0,
                        help="decode outputs per step for the roofline (2.0 models MTP-2 verification)")
    parser.add_argument("--link-gbps", type=float, default=0.0,
                        help="inter-GPU link GB/s (default: 55 PCIe5, 26 PCIe4)")
    parser.add_argument("--tp-rank", type=int, default=0,
                        help="TP/EP collective width to model (default: device count)")
    parser.add_argument("--microbench", action="store_true", help="measure copy BW + dense GEMM TFLOPS via torch")
    parser.add_argument("--prefill-chunk", type=int, default=8192)
    parser.add_argument("--startup-timeout", type=int, default=300)
    parser.add_argument("--bench-timeout", type=int, default=900)
    parser.add_argument("--out", type=Path, help="write JSON report here")
    args = parser.parse_args()

    if args.simulate:
        devices: list[GpuSpec] = []
        for entry in args.simulate:
            name, _, count = entry.partition(":")
            count_i = int(count) if count else 1
            if name not in PRESET_SPECS:
                parser.error(f"unknown preset '{name}'; choose from {', '.join(PRESET_SPECS)}")
            devices.extend(preset_spec(name, count_i, ordinal_base=len(devices)))
        if args.link_gbps <= 0:
            args.link_gbps = preset_link_gbps(args.simulate[0].partition(":")[0])
    else:
        devices = probe_gpus()
        unsupported = [d for d in devices if not (d.major > 7 or (d.major == 7 and d.minor >= 5))]
        if unsupported:
            names = ", ".join(f"{d.name} (sm {d.major}.{d.minor})" for d in unsupported)
            parser.error(
                f"unsupported device(s): {names}; supported architectures are sm_75 (Turing) "
                "onwards — Volta sm_70 (V100) is not supported"
            )
        if args.link_gbps <= 0:
            # Host link default: PCIe5 for Blackwell/Ada, PCIe4 for older parts.
            modern = devices[0].sm >= 120 or (devices[0].major == 8 and devices[0].minor == 9)
            args.link_gbps = 55.0 if modern else 26.0

    # Model geometry: from checkpoint config.json when available, else built-in Qwen4-35B-A3B.
    model: ModelGeometry
    if args.model_path and (args.model_path / "config.json").is_file():
        cfg = json.loads((args.model_path / "config.json").read_text(encoding="utf-8"))
        model = ModelGeometry.from_config(cfg)
    else:
        model = ModelGeometry(
            hidden_size=2048, num_hidden_layers=40, vocab_size=248320, num_experts=256,
            num_experts_per_tok=8, moe_intermediate_size=512, shared_expert_intermediate_size=512,
            num_attention_heads=16, num_key_value_heads=2, head_dim=256, hc_count=4,
            hc_lowrank=256, full_attn_layers=10,
        )

    args.microbench_result = None
    if args.microbench:
        args.microbench_result = run_microbench()

    measured = None
    if not args.probe_only and args.binary is not None:
        if args.shim_dir is None or args.model_path is None:
            parser.error("measurement mode needs --shim-dir and --model-path")
        args.binary = args.binary.resolve()
        args.shim_dir = args.shim_dir.resolve()
        args.model_path = args.model_path.resolve()
        measured = measure_decode_and_prefill(args)
    elif not args.probe_only:
        args.probe_only = True

    report = evaluate_against_roofline(devices, model, args, measured)
    text = format_report(report, args.target)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[roofline] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
