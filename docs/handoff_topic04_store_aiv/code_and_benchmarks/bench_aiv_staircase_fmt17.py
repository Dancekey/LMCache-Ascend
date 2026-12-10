#!/usr/bin/env python3
"""Format-17 STORE AIV contention & 3-tier staircase (8 -> 16 -> 24) benchmark.

Measures on a single Ascend NPU:
  (A) Foreground AIV vector-op chain (SwiGLU + Mul + Add) vs Cube GEMM (4096^3)
      dual-stream overlap with background 41-layer format-17 STORE across
      8 / 16 / 24 / 48 AIV cores.
  (B) Light (5.0 ms), Medium (1.5 ms), and Heavy (0.60 ms ~ 42.7 GiB/s) arrival
      cadences comparing Fixed-8, Fixed-24, Fixed-48, and 3-tier Staircase
      (8 -> 16 -> 24) under a 32-job backlog cap.

Requires an lmcache_ascend c_ops build with KS_STORE_AIV_CAP support
(see patches/02_lmcache_ascend_store_aiv_dynamic_cap.patch).
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import sys
import time


def pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    if not s:
        return 0.0
    pos = p * (len(s) - 1)
    lo = int(pos)
    hi = min(len(s) - 1, lo + 1)
    return s[lo] + (pos - lo) * (s[hi] - s[lo])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", type=int, default=0, help="NPU device index")
    ap.add_argument(
        "--aiv-cops-dir",
        default="",
        help="Optional directory prepended to sys.path to load patched lmcache_ascend.c_ops",
    )
    ap.add_argument("--out", default="aiv_staircase_summary.json", help="Output JSON path")
    args = ap.parse_args()

    if args.aiv_cops_dir:
        sys.path.insert(0, args.aiv_cops_dir)

    import torch
    import torch_npu  # noqa: F401
    import lmcache_ascend.c_ops as c_ops

    torch.npu.set_device(args.device)
    dev = torch.device(f"npu:{args.device}")

    # Realistic 41-layer MLA single-chunk paged layout:
    # 41 layers, 1 plane per layer, 256 blocks, bs=128, hidden=640 bf16 (1280 B/tok)
    # 1 chunk = 512 tokens = 4 blocks -> 41 * 512 * 1280 = 26,869,760 B (~25.625 MiB)
    nl = 41
    nb = 256
    bs = 128
    hidden_elems = 640
    chunk_tokens = 512
    bpc = chunk_tokens // bs
    chunk_bytes = nl * chunk_tokens * hidden_elems * 2

    paged_layers = [
        torch.randn((nb, bs, hidden_elems), dtype=torch.bfloat16, device=dev)
        for _ in range(nl)
    ]
    ptr_tensor = torch.tensor(
        [t.data_ptr() for t in paged_layers], dtype=torch.int64, device=dev
    )
    scatter_ids = [(i * 5 + 3) % nb for i in range(bpc)]
    block_ids_dev = torch.tensor(scatter_ids, dtype=torch.int64, device=dev)

    n_slots = 8
    stage_devs = [
        torch.empty((chunk_bytes,), dtype=torch.uint8, device=dev) for _ in range(n_slots)
    ]
    host_ring = [
        torch.empty((chunk_bytes,), dtype=torch.uint8, pin_memory=True)
        for _ in range(n_slots)
    ]

    shape_desc = c_ops.PageBufferShapeDesc()
    shape_desc.nl = nl
    shape_desc.nb = nb
    shape_desc.bs = bs
    shape_desc.nh = 1
    shape_desc.hs = hidden_elems
    shape_desc.kv_size = 1
    shape_desc.element_size = 2
    shape_desc.block_stride_elems = bs * hidden_elems
    shape_desc.num_planes = 1
    shape_desc.plane_slot_bytes = [hidden_elems * 2]
    shape_desc.plane_block_stride_bytes = [bs * hidden_elems * 2]

    dir_d2h = c_ops.TransferDirection.D2H
    fmt = c_ops.EngineKVFormat.NL_X_NP_X_NB_BS_ONE_HS

    def submit_real_store(bg_stream, slot_idx: int, aiv_cap: int) -> None:
        os.environ["KS_STORE_AIV_CAP"] = str(aiv_cap)
        s_dev = stage_devs[slot_idx]
        h_dst = host_ring[slot_idx]
        with torch.npu.stream(bg_stream):
            c_ops.multi_layer_block_kv_transfer(
                ptr_tensor,
                [s_dev.data_ptr()],
                block_ids_dev,
                dev,
                dir_d2h,
                shape_desc,
                chunk_tokens,
                fmt,
                0,
            )
            h_dst.copy_(s_dev, non_blocking=True)

    bg_stream = torch.npu.Stream(device=dev)
    fg_stream = torch.npu.Stream(device=dev)

    # Standalone gather + D2H timing across 8/16/24/48 cores
    standalone = {}
    for cap in (8, 16, 24, 48):
        g_ms, tot_ms = [], []
        for r in range(-3, 20):
            os.environ["KS_STORE_AIV_CAP"] = str(cap)
            e0 = torch.npu.Event(enable_timing=True)
            e1 = torch.npu.Event(enable_timing=True)
            e2 = torch.npu.Event(enable_timing=True)
            with torch.npu.stream(bg_stream):
                e0.record()
                c_ops.multi_layer_block_kv_transfer(
                    ptr_tensor,
                    [stage_devs[0].data_ptr()],
                    block_ids_dev,
                    dev,
                    dir_d2h,
                    shape_desc,
                    chunk_tokens,
                    fmt,
                    0,
                )
                e1.record()
                host_ring[0].copy_(stage_devs[0], non_blocking=True)
                e2.record()
            torch.npu.synchronize()
            if r >= 0:
                g_ms.append(e0.elapsed_time(e1))
                tot_ms.append(e0.elapsed_time(e2))
        standalone[str(cap)] = {
            "gather_p50_ms": round(pct(g_ms, 0.5), 4),
            "gather_p90_ms": round(pct(g_ms, 0.9), 4),
            "total_p50_ms": round(pct(tot_ms, 0.5), 4),
            "total_p90_ms": round(pct(tot_ms, 0.9), 4),
        }
    print("STANDALONE_STORE:", json.dumps(standalone), flush=True)

    # Experiment A: Foreground AIV vector chain vs Cube GEMM overlap
    va = torch.randn((8192, 2048), dtype=torch.bfloat16, device=dev)
    vb = torch.randn((8192, 2048), dtype=torch.bfloat16, device=dev)
    vc = torch.empty_like(va)

    def run_fg_aiv(stream) -> None:
        with torch.npu.stream(stream):
            for _ in range(3):
                torch.nn.functional.silu(va, inplace=False)
                torch.mul(va, vb, out=vc)
                vc.add_(va)

    ma = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
    mb = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
    mc = torch.empty((4096, 4096), dtype=torch.bfloat16, device=dev)

    def run_fg_cube(stream) -> None:
        with torch.npu.stream(stream):
            torch.matmul(ma, mb, out=mc)

    exp_a = {}
    for fg_name, fg_fn in (("AIV_vector_chain", run_fg_aiv), ("Cube_GEMM_4096", run_fg_cube)):
        caps = [0, 8, 16, 24, 48]
        fg_samples = {c: [] for c in caps}
        bg_samples = {c: [] for c in caps}
        for c in caps:
            for _ in range(3):
                torch.npu.synchronize()
                if c > 0:
                    submit_real_store(bg_stream, 0, c)
                fg_fn(fg_stream)
                torch.npu.synchronize()
        for r in range(30):
            order = caps if (r % 2 == 0) else list(reversed(caps))
            for c in order:
                torch.npu.synchronize()
                f0, f1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                b0, b1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                if c > 0:
                    os.environ["KS_STORE_AIV_CAP"] = str(c)
                    with torch.npu.stream(bg_stream):
                        b0.record()
                        for s_i in range(2):
                            c_ops.multi_layer_block_kv_transfer(
                                ptr_tensor,
                                [stage_devs[s_i].data_ptr()],
                                block_ids_dev,
                                dev,
                                dir_d2h,
                                shape_desc,
                                chunk_tokens,
                                fmt,
                                0,
                            )
                            host_ring[s_i].copy_(stage_devs[s_i], non_blocking=True)
                        b1.record()
                with torch.npu.stream(fg_stream):
                    f0.record()
                    fg_fn(fg_stream)
                    f1.record()
                torch.npu.synchronize()
                fg_samples[c].append(f0.elapsed_time(f1))
                if c > 0:
                    bg_samples[c].append(b0.elapsed_time(b1))

        base_p50 = pct(fg_samples[0], 0.5)
        res_by_cap = {}
        for c in caps:
            p50 = pct(fg_samples[c], 0.5)
            p90 = pct(fg_samples[c], 0.9)
            delta_ms = p50 - base_p50
            delta_pct = (delta_ms / base_p50 * 100.0) if base_p50 > 0 else 0.0
            res_by_cap[str(c)] = {
                "fg_p50_ms": round(p50, 4),
                "fg_p90_ms": round(p90, 4),
                "fg_delta_vs_idle_ms": round(delta_ms, 4),
                "fg_delta_vs_idle_pct": round(delta_pct, 2),
                "bg_2chunk_p50_ms": round(pct(bg_samples[c], 0.5), 4) if c > 0 else 0.0,
            }
        exp_a[fg_name] = res_by_cap
    print("EXP_A_OVERLAP:", json.dumps(exp_a), flush=True)

    # Experiment B: Light / Medium / Heavy cadence x 4 policies
    def choose_cap(policy: str, backlog: int) -> int:
        if policy == "fixed_8":
            return 8
        if policy == "fixed_24":
            return 24
        if policy == "fixed_48":
            return 48
        if backlog <= 2:
            return 8
        if backlog <= 8:
            return 16
        return 24

    cadences = [
        ("light_5.0ms", 0.0050, 120),
        ("medium_1.5ms", 0.0015, 200),
        ("heavy_0.60ms", 0.0006, 300),
    ]
    policies = ["fixed_8", "fixed_24", "fixed_48", "staircase_8_16_24"]
    backlog_limit = 32
    exp_b = {}

    for cname, interval_s, total_jobs in cadences:
        exp_b[cname] = {}
        for pol in policies:
            torch.npu.synchronize()
            inflight: deque[tuple[float, object]] = deque()
            done_lat_ms: list[float] = []
            fg_lat_ms: list[float] = []
            cap_hist = {8: 0, 16: 0, 24: 0, 48: 0}
            truncated_at = None
            max_backlog = 0
            completed = 0

            t_start = time.monotonic()
            for j in range(total_jobs):
                target_t = t_start + j * interval_s
                while True:
                    while inflight and inflight[0][1].query():
                        st_t, _ev = inflight.popleft()
                        done_lat_ms.append((time.monotonic() - st_t) * 1e3)
                        completed += 1
                    now = time.monotonic()
                    if now >= target_t:
                        break
                    if (target_t - now) > 0.0012 and (j % 3 == 0):
                        f0 = torch.npu.Event(enable_timing=True)
                        f1 = torch.npu.Event(enable_timing=True)
                        with torch.npu.stream(fg_stream):
                            f0.record()
                            run_fg_aiv(fg_stream)
                            f1.record()
                        f1.synchronize()
                        fg_lat_ms.append(f0.elapsed_time(f1))
                    else:
                        time.sleep(min(0.0001, target_t - now))

                while inflight and inflight[0][1].query():
                    st_t, _ev = inflight.popleft()
                    done_lat_ms.append((time.monotonic() - st_t) * 1e3)
                    completed += 1

                cur_backlog = len(inflight)
                if cur_backlog > max_backlog:
                    max_backlog = cur_backlog
                if cur_backlog >= backlog_limit:
                    truncated_at = j
                    break

                cap = choose_cap(pol, cur_backlog)
                cap_hist[cap] += 1
                ev = torch.npu.Event(enable_timing=False)
                submit_t = time.monotonic()
                submit_real_store(bg_stream, j % n_slots, cap)
                ev.record(bg_stream)
                inflight.append((submit_t, ev))

            while inflight:
                st_t, ev = inflight.popleft()
                ev.synchronize()
                done_lat_ms.append((time.monotonic() - st_t) * 1e3)
                completed += 1
            total_drain_ms = (time.monotonic() - t_start) * 1e3

            exp_b[cname][pol] = {
                "planned_jobs": total_jobs,
                "completed_jobs": completed,
                "truncated_at": truncated_at,
                "max_backlog": max_backlog,
                "store_p50_ms": round(pct(done_lat_ms, 0.5), 3),
                "store_p90_ms": round(pct(done_lat_ms, 0.9), 3),
                "total_drain_ms": round(total_drain_ms, 2),
                "fg_aiv_p50_ms": round(pct(fg_lat_ms, 0.5), 3) if fg_lat_ms else None,
                "cap_hist": cap_hist,
            }
    print("EXP_B_STAIRCASE:", json.dumps(exp_b), flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "chunk_bytes": chunk_bytes,
                "standalone": standalone,
                "exp_a_overlap": exp_a,
                "exp_b_staircase": exp_b,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("AIV_STAIRCASE_BENCH_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
