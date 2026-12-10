#!/usr/bin/env python3
"""M1: Mooncake Native Multi-Buffer (SDMA/Batch) vs Device Stage Buffer + AIV Gather/Scatter.

Compares three paths on the EXACT same real GLM-5.2 93-plane scattered paged KV layout,
same MooncakeDistributedStore, same keys, same total bytes, and same bound NUMA node:

  - Arm A (Native-Multi): pass scattered 93-plane per-block (addrs, sizes) directly to
      store.batch_put_from_multi_buffers / store.batch_get_into_multi_buffers.
  - Arm B1 (Stage+PyTorchVec): gather scattered 93-plane blocks into a contiguous device
      stage buffer using torch_npu vector ops, then issue 1 contiguous buffer per block
      (or 1 merged contiguous buffer for the batch) to Mooncake put/get; reverse on get.
  - Arm B2 (Stage+AscendC-AIV): gather/scatter homogeneous multi-layer paged MLA blocks
      in 1 Ascend C AIV kernel launch (multi_layer_block_kv_transfer, configurable AIV cap
      8 or 24 cores) into the contiguous device stage buffer, then issue 1 contiguous
      buffer to Mooncake put/get.

Measures both PUT (D2H) and GET (H2D), both idle and overlapped with a foreground AIV
vector-op chain (SwiGLU + Mul + Add), with 100% byte-exact verification.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

ALIGN = 2 * 1024 * 1024  # 2 MiB alignment for Mooncake buffer registration
REAL_93_SIZES = [
    131072, 16384, 131072, 16384, 16384, 256, 131072, 16384, 131072, 16384,
    131072, 16384, 131072, 16384, 16384, 256, 131072, 16384, 131072, 16384,
    131072, 16384, 131072, 16384, 16384, 256, 131072, 16384, 131072, 16384,
    131072, 16384, 131072, 16384, 16384, 256, 131072, 16384, 131072, 16384,
    131072, 16384, 131072, 16384, 16384, 256, 131072, 16384, 131072, 16384,
    131072, 16384, 131072, 16384, 16384, 256, 131072, 16384, 131072, 16384,
    131072, 16384, 131072, 16384, 16384, 256, 131072, 16384, 131072, 16384,
    131072, 16384, 131072, 16384, 32768, 131072, 16384, 131072, 16384, 131072,
    16384, 131072, 16384, 32768, 131072, 16384, 131072, 16384, 131072, 16384,
    131072, 16384, 32768,
]
assert len(REAL_93_SIZES) == 93 and sum(REAL_93_SIZES) == 5818112

KEEPALIVE: list[Any] = []


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    pos = p * (len(s) - 1)
    lo = int(pos)
    hi = min(len(s) - 1, lo + 1)
    return s[lo] + (pos - lo) * (s[hi] - s[lo])


def round_up(val: int, align: int = ALIGN) -> int:
    return ((val + align - 1) // align) * align


def alloc_aligned_region(torch: Any, device: str, size_bytes: int) -> tuple[Any, Any, int, int]:
    """Allocate a 2 MiB-aligned contiguous device uint8 region."""
    reg_len = round_up(size_bytes)
    raw = torch.empty(reg_len + ALIGN, dtype=torch.uint8, device=device)
    raw.zero_()
    base = raw.data_ptr()
    aligned = round_up(base)
    off = aligned - base
    view = raw[off : off + reg_len]
    assert view.data_ptr() == aligned and view.data_ptr() % ALIGN == 0
    KEEPALIVE.append(raw)
    return raw, view, aligned, reg_len


def build_paged_93_views(torch: Any, region: Any, num_blocks: int, sizes: list[int]) -> list[Any]:
    """Carve 93 separate [num_blocks, plane_bytes] paged KV plane tensors inside one registered region."""
    views = []
    cursor = 0
    for sz in sizes:
        cursor = round_up(cursor, 256)
        nbytes = num_blocks * sz
        t = region[cursor : cursor + nbytes].view(num_blocks, sz)
        views.append(t)
        cursor += nbytes
    return views


def make_scattered_block_ids(num_blocks: int, count: int) -> list[int]:
    """Deterministic non-contiguous block IDs (stride 7 mod num_blocks)."""
    ids: list[int] = []
    seen: set[int] = set()
    cur = 3
    while len(ids) < count:
        b = cur % num_blocks
        if b not in seen:
            seen.add(b)
            ids.append(b)
        cur += 7
    return ids


def gather_93_pytorch(torch: Any, planes: list[Any], block_ids_dev: Any, stage_flat: Any, sizes: list[int]) -> None:
    """Gather N scattered blocks across 93 planes into contiguous stage_flat using int32 views."""
    n_blk = int(block_ids_dev.numel())
    total_w = sum(sizes) // 4
    stage_2d = stage_flat[: n_blk * total_w * 4].view(torch.int32).view(n_blk, total_w)
    col = 0
    for p, sz in zip(planes, sizes):
        w = sz // 4
        gathered = p.view(torch.int32).index_select(0, block_ids_dev)
        stage_2d[:, col : col + w].copy_(gathered)
        col += w


def scatter_93_pytorch(torch: Any, planes: list[Any], block_ids_dev: Any, stage_flat: Any, sizes: list[int]) -> None:
    """Scatter contiguous stage_flat back into 93 scattered paged planes using int32 index_put_."""
    n_blk = int(block_ids_dev.numel())
    total_w = sum(sizes) // 4
    stage_2d = stage_flat[: n_blk * total_w * 4].view(torch.int32).view(n_blk, total_w)
    col = 0
    for p, sz in zip(planes, sizes):
        w = sz // 4
        src = stage_2d[:, col : col + w].contiguous()
        p.view(torch.int32).index_put_((block_ids_dev,), src, accumulate=False)
        col += w


def build_block_multi_addrs(planes: list[Any], block_ids: list[int], sizes: list[int]) -> tuple[list[list[int]], list[list[int]]]:
    """Build Mooncake batch_put/get_multi_buffers (addrs_per_key, sizes_per_key), 1 key per block (93 planes)."""
    addrs_per_key = []
    sizes_per_key = []
    for bid in block_ids:
        ptrs = [int(p.data_ptr()) + bid * sz for p, sz in zip(planes, sizes)]
        addrs_per_key.append(ptrs)
        sizes_per_key.append(list(sizes))
    return addrs_per_key, sizes_per_key


def build_stage_per_block_addrs(stage_ptr: int, num_blocks: int, block_bytes: int) -> tuple[list[list[int]], list[list[int]]]:
    """1 contiguous buffer per block key inside stage_buf (preserves exact per-block Mooncake keys)."""
    addrs = [[stage_ptr + i * block_bytes] for i in range(num_blocks)]
    sizes = [[block_bytes] for _ in range(num_blocks)]
    return addrs, sizes


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import torch_npu  # noqa: F401
    from mooncake.store import MooncakeDistributedStore, ReplicateConfig
    from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import global_te

    c_ops = None
    if args.aiv_cops_dir:
        sys.path.insert(0, args.aiv_cops_dir)
        import lmcache_ascend.c_ops as c_ops_mod
        c_ops = c_ops_mod

    device = f"npu:{args.device}"
    torch.npu.set_device(args.device)

    te = global_te.get_transfer_engine(args.self_ip, device_name=None)
    segment = f"{args.self_ip}:{te.get_rpc_port()}"
    store = MooncakeDistributedStore()
    rc = int(store.setup(
        local_hostname=segment,
        metadata_server=args.metadata,
        global_segment_size=args.global_segment_gb << 30,
        local_buffer_size=0,
        protocol="ascend",
        rdma_devices="",
        master_server_addr=args.master,
        engine=te.get_engine(),
    ))
    if rc != 0:
        raise RuntimeError(f"Mooncake store.setup failed rc={rc}")

    nb = 128
    block_bytes_93 = sum(REAL_93_SIZES)  # 5,818,112 B
    pool_93_bytes = round_up(nb * (block_bytes_93 + 93 * 256))
    stage_bytes = round_up(64 * block_bytes_93)

    # Homogeneous 41-layer MLA pool for real Ascend C AIV kernel (Arm B2)
    nl_aiv = 41
    bs_aiv = 128
    hs_aiv = 640
    blk_bytes_aiv = nl_aiv * bs_aiv * hs_aiv * 2  # 6,717,440 B per block
    pool_aiv_bytes = round_up(nl_aiv * nb * bs_aiv * hs_aiv * 2 + nl_aiv * 256)
    stage_aiv_bytes = round_up(64 * blk_bytes_aiv)

    _, reg_src93, ptr_src93, len_src93 = alloc_aligned_region(torch, device, pool_93_bytes)
    _, reg_dst93, ptr_dst93, len_dst93 = alloc_aligned_region(torch, device, pool_93_bytes)
    _, reg_stg93, ptr_stg93, len_stg93 = alloc_aligned_region(torch, device, stage_bytes)
    _, reg_srcaiv, ptr_srcaiv, len_srcaiv = alloc_aligned_region(torch, device, pool_aiv_bytes)
    _, reg_dstaiv, ptr_dstaiv, len_dstaiv = alloc_aligned_region(torch, device, pool_aiv_bytes)
    _, reg_stgaiv, ptr_stgaiv, len_stgaiv = alloc_aligned_region(torch, device, stage_aiv_bytes)

    global_te.register_buffer(
        [ptr_src93, ptr_dst93, ptr_stg93, ptr_srcaiv, ptr_dstaiv, ptr_stgaiv],
        [len_src93, len_dst93, len_stg93, len_srcaiv, len_dstaiv, len_stgaiv],
    )

    src_planes_93 = build_paged_93_views(torch, reg_src93, nb, REAL_93_SIZES)
    dst_planes_93 = build_paged_93_views(torch, reg_dst93, nb, REAL_93_SIZES)

    for pi, p in enumerate(src_planes_93):
        vals = torch.tensor([(pi * 31 + b * 17 + 7) & 0xFF for b in range(nb)], dtype=torch.uint8, device=device)
        p.copy_(vals.unsqueeze(1).expand_as(p))

    src_aiv_layers = []
    dst_aiv_layers = []
    layer_bytes = nb * bs_aiv * hs_aiv * 2
    for li in range(nl_aiv):
        off = li * round_up(layer_bytes, 256)
        st = reg_srcaiv[off : off + layer_bytes].view(torch.bfloat16).view(nb, bs_aiv, hs_aiv)
        dt = reg_dstaiv[off : off + layer_bytes].view(torch.bfloat16).view(nb, bs_aiv, hs_aiv)
        st.fill_(float((li % 13) + 1))
        src_aiv_layers.append(st)
        dst_aiv_layers.append(dt)
    src_aiv_ptrs_t = torch.tensor([t.data_ptr() for t in src_aiv_layers], dtype=torch.int64, device=device)
    dst_aiv_ptrs_t = torch.tensor([t.data_ptr() for t in dst_aiv_layers], dtype=torch.int64, device=device)
    torch.npu.synchronize()

    config = ReplicateConfig()
    config.prefer_alloc_in_same_node = True
    config.preferred_segment = segment

    va = torch.randn((8192, 2048), dtype=torch.bfloat16, device=device)
    vb = torch.randn((8192, 2048), dtype=torch.bfloat16, device=device)
    vc = torch.empty_like(va)
    fg_stream = torch.npu.Stream(device=device)
    bg_stream = torch.npu.Stream(device=device)

    def run_fg_aiv(reps: int = 3) -> float:
        e0 = torch.npu.Event(enable_timing=True)
        e1 = torch.npu.Event(enable_timing=True)
        with torch.npu.stream(fg_stream):
            e0.record()
            for _ in range(reps):
                torch.nn.functional.silu(va)
                torch.mul(va, vb, out=vc)
                vc.add_(va)
            e1.record()
        e1.synchronize()
        return float(e0.elapsed_time(e1))

    for _ in range(5):
        run_fg_aiv()
    fg_idle_samples = [run_fg_aiv() for _ in range(20)]
    fg_idle_p50 = pct(fg_idle_samples, 0.5)

    results: dict[str, Any] = {
        "device": device,
        "numa_tag": args.numa_tag,
        "fg_aiv_idle_p50_ms": round(fg_idle_p50, 4),
        "real_93_plane_suite": [],
        "ascendc_aiv_41layer_suite": [],
        "fg_overlap_suite": {},
    }

    # SUITE 1: Real GLM-5.2 93-plane scattered layout
    for n_blk in args.block_counts:
        bids = make_scattered_block_ids(nb, n_blk)
        bids_dev = torch.tensor(bids, dtype=torch.long, device=device)
        total_bytes = n_blk * block_bytes_93
        native_src_addrs, native_sizes = build_block_multi_addrs(src_planes_93, bids, REAL_93_SIZES)
        native_dst_addrs, _ = build_block_multi_addrs(dst_planes_93, bids, REAL_93_SIZES)
        stg_blk_addrs, stg_blk_sizes = build_stage_per_block_addrs(ptr_stg93, n_blk, block_bytes_93)

        iters = args.iters if n_blk <= 16 else max(5, args.iters // 2)
        warmup = 2
        row: dict[str, Any] = {
            "blocks": n_blk,
            "native_segments": n_blk * 93,
            "total_bytes": total_bytes,
            "total_mb": round(total_bytes / 1e6, 2),
            "arms": {},
        }

        for arm in ("A_native_multi", "B1_stage_perblk_vec", "B1_stage_merged_vec"):
            put_gather_ms, put_mc_ms, put_tot_ms = [], [], []
            get_mc_ms, get_scatter_ms, get_tot_ms = [], [], []
            byte_ok = True

            for r in range(-warmup, iters):
                tag = f"{args.prefix}/{args.numa_tag}/b{n_blk}/{arm}/r{r}"
                if arm == "B1_stage_merged_vec":
                    keys = [f"{tag}/merged"]
                else:
                    keys = [f"{tag}/k{i}" for i in range(n_blk)]

                torch.npu.synchronize()
                t0 = time.perf_counter()
                if arm == "A_native_multi":
                    t_g = 0.0
                    t_m0 = t0
                    codes = list(store.batch_put_from_multi_buffers(keys, native_src_addrs, native_sizes, config))
                    t1 = time.perf_counter()
                elif arm == "B1_stage_perblk_vec":
                    gather_93_pytorch(torch, src_planes_93, bids_dev, reg_stg93, REAL_93_SIZES)
                    torch.npu.synchronize()
                    t_m0 = time.perf_counter()
                    t_g = (t_m0 - t0) * 1e3
                    codes = list(store.batch_put_from_multi_buffers(keys, stg_blk_addrs, stg_blk_sizes, config))
                    t1 = time.perf_counter()
                else:
                    gather_93_pytorch(torch, src_planes_93, bids_dev, reg_stg93, REAL_93_SIZES)
                    torch.npu.synchronize()
                    t_m0 = time.perf_counter()
                    t_g = (t_m0 - t0) * 1e3
                    codes = list(store.batch_put_from_multi_buffers(keys, [[ptr_stg93]], [[total_bytes]], config))
                    t1 = time.perf_counter()
                if any(int(c) < 0 for c in codes):
                    raise RuntimeError(f"PUT failed {arm} b={n_blk} codes={codes[:5]}")
                if r >= 0:
                    put_gather_ms.append(t_g)
                    put_mc_ms.append((t1 - t_m0) * 1e3)
                    put_tot_ms.append((t1 - t0) * 1e3)

                if r == 0:
                    for p in dst_planes_93:
                        p.fill_(0xA5)
                    reg_stg93[:total_bytes].fill_(0x5A)
                    torch.npu.synchronize()

                t0 = time.perf_counter()
                if arm == "A_native_multi":
                    codes = list(store.batch_get_into_multi_buffers(keys, native_dst_addrs, native_sizes))
                    t_m1 = time.perf_counter()
                    t_s = 0.0
                    t1 = t_m1
                elif arm == "B1_stage_perblk_vec":
                    codes = list(store.batch_get_into_multi_buffers(keys, stg_blk_addrs, stg_blk_sizes))
                    t_m1 = time.perf_counter()
                    scatter_93_pytorch(torch, dst_planes_93, bids_dev, reg_stg93, REAL_93_SIZES)
                    torch.npu.synchronize()
                    t1 = time.perf_counter()
                    t_s = (t1 - t_m1) * 1e3
                else:
                    codes = list(store.batch_get_into_multi_buffers(keys, [[ptr_stg93]], [[total_bytes]]))
                    t_m1 = time.perf_counter()
                    scatter_93_pytorch(torch, dst_planes_93, bids_dev, reg_stg93, REAL_93_SIZES)
                    torch.npu.synchronize()
                    t1 = time.perf_counter()
                    t_s = (t1 - t_m1) * 1e3

                if any(int(c) < 0 for c in codes):
                    raise RuntimeError(f"GET failed {arm} b={n_blk} codes={codes[:5]}")

                if r == 0:
                    for pi, (sp, dp) in enumerate(zip(src_planes_93, dst_planes_93)):
                        if not torch.equal(sp.index_select(0, bids_dev), dp.index_select(0, bids_dev)):
                            byte_ok = False
                            raise RuntimeError(f"Byte mismatch arm={arm} n_blk={n_blk} plane={pi}")

                if r >= 0:
                    get_mc_ms.append((t_m1 - t0) * 1e3)
                    get_scatter_ms.append(t_s)
                    get_tot_ms.append((t1 - t0) * 1e3)
                for k in keys:
                    try:
                        store.remove(k)
                    except Exception:
                        pass

            put_p50 = pct(put_tot_ms, 0.5)
            get_p50 = pct(get_tot_ms, 0.5)
            row["arms"][arm] = {
                "iters": iters,
                "byte_exact": byte_ok,
                "put_gather_p50_ms": round(pct(put_gather_ms, 0.5), 4),
                "put_mc_p50_ms": round(pct(put_mc_ms, 0.5), 4),
                "put_total_p50_ms": round(put_p50, 4),
                "put_total_p90_ms": round(pct(put_tot_ms, 0.9), 4),
                "put_eff_gbs": round((total_bytes / 1e9) / (put_p50 / 1e3), 2) if put_p50 > 0 else 0.0,
                "get_mc_p50_ms": round(pct(get_mc_ms, 0.5), 4),
                "get_scatter_p50_ms": round(pct(get_scatter_ms, 0.5), 4),
                "get_total_p50_ms": round(get_p50, 4),
                "get_total_p90_ms": round(pct(get_tot_ms, 0.9), 4),
                "get_eff_gbs": round((total_bytes / 1e9) / (get_p50 / 1e3), 2) if get_p50 > 0 else 0.0,
            }

        results["real_93_plane_suite"].append(row)
        print(f"[SUITE1-93PLANE] n_blk={n_blk} ({row['total_mb']}MB):", json.dumps(row["arms"]), flush=True)

    # SUITE 2: Real Ascend C AIV Kernel (41-layer format 17, 1 / 2 / 4 chunks)
    if c_ops is not None:
        shape_desc = c_ops.PageBufferShapeDesc()
        shape_desc.nl = nl_aiv
        shape_desc.nb = nb
        shape_desc.bs = bs_aiv
        shape_desc.nh = 1
        shape_desc.hs = hs_aiv
        shape_desc.kv_size = 1
        shape_desc.element_size = 2
        shape_desc.block_stride_elems = bs_aiv * hs_aiv
        shape_desc.num_planes = 1
        shape_desc.plane_slot_bytes = [hs_aiv * 2]
        shape_desc.plane_block_stride_bytes = [bs_aiv * hs_aiv * 2]
        fmt17 = c_ops.EngineKVFormat.NL_X_NP_X_NB_BS_ONE_HS
        dir_d2h = c_ops.TransferDirection.D2H
        dir_h2d = c_ops.TransferDirection.H2D
        chunk_tokens = 512
        chunk_bytes_aiv = 4 * blk_bytes_aiv
        layer_blk_bytes = bs_aiv * hs_aiv * 2

        for n_chunks in (1, 2, 4):
            n_blk = n_chunks * 4
            bids = make_scattered_block_ids(nb, n_blk)
            bids_dev = torch.tensor(bids, dtype=torch.int64, device=device)
            total_bytes = n_chunks * chunk_bytes_aiv

            nat_src_addrs = [[int(t.data_ptr()) + bid * layer_blk_bytes for t in src_aiv_layers] for bid in bids]
            nat_dst_addrs = [[int(t.data_ptr()) + bid * layer_blk_bytes for t in dst_aiv_layers] for bid in bids]
            nat_sizes = [[layer_blk_bytes] * nl_aiv for _ in bids]

            chunk_stage_ptrs = [ptr_stgaiv + c * chunk_bytes_aiv for c in range(n_chunks)]
            iters = args.iters if n_chunks <= 4 else max(5, args.iters // 2)
            row2: dict[str, Any] = {
                "chunks": n_chunks,
                "blocks": n_blk,
                "native_segments": n_blk * nl_aiv,
                "total_bytes": total_bytes,
                "total_mb": round(total_bytes / 1e6, 2),
                "arms": {},
            }

            for arm_name, aiv_cap in (("A_native_41xN", 0), ("B2_ascendc_aiv8_merged", 8), ("B2_ascendc_aiv24_merged", 24)):
                put_g, put_m, put_t = [], [], []
                get_m, get_s, get_t = [], [], []
                byte_ok = True
                for r in range(-2, iters):
                    tag = f"{args.prefix}/{args.numa_tag}/aiv_c{n_chunks}/{arm_name}/r{r}"
                    if aiv_cap == 0:
                        keys = [f"{tag}/b{i}" for i in range(n_blk)]
                        torch.npu.synchronize()
                        t0 = time.perf_counter()
                        codes = list(store.batch_put_from_multi_buffers(keys, nat_src_addrs, nat_sizes, config))
                        t1 = time.perf_counter()
                        assert all(int(c) >= 0 for c in codes)
                        if r >= 0:
                            put_g.append(0.0)
                            put_m.append((t1 - t0) * 1e3)
                            put_t.append((t1 - t0) * 1e3)

                        if r == 0:
                            for dt in dst_aiv_layers:
                                dt.index_fill_(0, bids_dev, -1.0)
                            torch.npu.synchronize()
                        t0 = time.perf_counter()
                        codes = list(store.batch_get_into_multi_buffers(keys, nat_dst_addrs, nat_sizes))
                        t1 = time.perf_counter()
                        assert all(int(c) >= 0 for c in codes)
                        if r >= 0:
                            get_m.append((t1 - t0) * 1e3)
                            get_s.append(0.0)
                            get_t.append((t1 - t0) * 1e3)
                    else:
                        keys = [f"{tag}/c{ci}" for ci in range(n_chunks)]
                        chk_addrs = [[p] for p in chunk_stage_ptrs]
                        chk_sizes = [[chunk_bytes_aiv] for _ in range(n_chunks)]
                        os.environ["KS_STORE_AIV_CAP"] = str(aiv_cap)
                        torch.npu.synchronize()
                        t0 = time.perf_counter()
                        c_ops.multi_layer_block_kv_transfer(
                            src_aiv_ptrs_t, chunk_stage_ptrs, bids_dev, torch.device(device),
                            dir_d2h, shape_desc, chunk_tokens, fmt17, 0
                        )
                        torch.npu.synchronize()
                        t_m0 = time.perf_counter()
                        codes = list(store.batch_put_from_multi_buffers(keys, chk_addrs, chk_sizes, config))
                        t1 = time.perf_counter()
                        assert all(int(c) >= 0 for c in codes)
                        if r >= 0:
                            put_g.append((t_m0 - t0) * 1e3)
                            put_m.append((t1 - t_m0) * 1e3)
                            put_t.append((t1 - t0) * 1e3)

                        if r == 0:
                            for dt in dst_aiv_layers:
                                dt.index_fill_(0, bids_dev, -1.0)
                            reg_stgaiv[:total_bytes].zero_()
                            torch.npu.synchronize()
                        t0 = time.perf_counter()
                        codes = list(store.batch_get_into_multi_buffers(keys, chk_addrs, chk_sizes))
                        t_m1 = time.perf_counter()
                        assert all(int(c) >= 0 for c in codes)
                        c_ops.multi_layer_block_kv_transfer(
                            dst_aiv_ptrs_t, chunk_stage_ptrs, bids_dev, torch.device(device),
                            dir_h2d, shape_desc, chunk_tokens, fmt17, 0
                        )
                        torch.npu.synchronize()
                        t1 = time.perf_counter()
                        if r >= 0:
                            get_m.append((t_m1 - t0) * 1e3)
                            get_s.append((t1 - t_m1) * 1e3)
                            get_t.append((t1 - t0) * 1e3)

                    if r == 0:
                        for li, (st, dt) in enumerate(zip(src_aiv_layers, dst_aiv_layers)):
                            if not torch.equal(st.index_select(0, bids_dev), dt.index_select(0, bids_dev)):
                                byte_ok = False
                                raise RuntimeError(f"AIV suite mismatch arm={arm_name} chunks={n_chunks} layer={li}")
                    for k in keys:
                        try:
                            store.remove(k)
                        except Exception:
                            pass

                p50_put = pct(put_t, 0.5)
                p50_get = pct(get_t, 0.5)
                row2["arms"][arm_name] = {
                    "iters": iters,
                    "byte_exact": byte_ok,
                    "put_aiv_p50_ms": round(pct(put_g, 0.5), 4),
                    "put_mc_p50_ms": round(pct(put_m, 0.5), 4),
                    "put_total_p50_ms": round(p50_put, 4),
                    "put_total_p90_ms": round(pct(put_t, 0.9), 4),
                    "put_eff_gbs": round((total_bytes / 1e9) / (p50_put / 1e3), 2) if p50_put > 0 else 0.0,
                    "get_mc_p50_ms": round(pct(get_m, 0.5), 4),
                    "get_aiv_p50_ms": round(pct(get_s, 0.5), 4),
                    "get_total_p50_ms": round(p50_get, 4),
                    "get_total_p90_ms": round(pct(get_t, 0.9), 4),
                    "get_eff_gbs": round((total_bytes / 1e9) / (p50_get / 1e3), 2) if p50_get > 0 else 0.0,
                }
            results["ascendc_aiv_41layer_suite"].append(row2)
            print(f"[SUITE2-ASCENDC-41L] chunks={n_chunks} ({row2['total_mb']}MB):", json.dumps(row2["arms"]), flush=True)

        # SUITE 3: Foreground AIV vector-chain contention during Mooncake PUT
        n_chunks_ov = 4
        n_blk_ov = n_chunks_ov * 4
        bids_ov = make_scattered_block_ids(nb, n_blk_ov)
        bids_ov_dev = torch.tensor(bids_ov, dtype=torch.int64, device=device)
        nat_src_ov = [[int(t.data_ptr()) + bid * layer_blk_bytes for t in src_aiv_layers] for bid in bids_ov]
        nat_sz_ov = [[layer_blk_bytes] * nl_aiv for _ in bids_ov]
        stg_ptrs_ov = [ptr_stgaiv + c * chunk_bytes_aiv for c in range(n_chunks_ov)]

        for ov_name, aiv_cap in (("A_native_41x16_put", 0), ("B2_stage_aiv8_put", 8), ("B2_stage_aiv24_put", 24)):
            stop_ev = threading.Event()
            bg_iters = [0]

            def bg_loop() -> None:
                torch.npu.set_device(args.device)
                idx = 0
                while not stop_ev.is_set():
                    tag = f"{args.prefix}/{args.numa_tag}/ov/{ov_name}/i{idx}"
                    if aiv_cap == 0:
                        ks = [f"{tag}/b{i}" for i in range(n_blk_ov)]
                        store.batch_put_from_multi_buffers(ks, nat_src_ov, nat_sz_ov, config)
                        for k in ks:
                            try:
                                store.remove(k)
                            except Exception:
                                pass
                    else:
                        os.environ["KS_STORE_AIV_CAP"] = str(aiv_cap)
                        with torch.npu.stream(bg_stream):
                            c_ops.multi_layer_block_kv_transfer(
                                src_aiv_ptrs_t, stg_ptrs_ov, bids_ov_dev, torch.device(device),
                                dir_d2h, shape_desc, chunk_tokens, fmt17, 0
                            )
                        bg_stream.synchronize()
                        cks = [f"{tag}/c{ci}" for ci in range(n_chunks_ov)]
                        store.batch_put_from_multi_buffers(cks, [[p] for p in stg_ptrs_ov], [[chunk_bytes_aiv]] * n_chunks_ov, config)
                        for ck in cks:
                            try:
                                store.remove(ck)
                            except Exception:
                                pass
                    idx += 1
                    bg_iters[0] = idx

            t = threading.Thread(target=bg_loop, daemon=True)
            t.start()
            time.sleep(0.15)
            fg_lat = [run_fg_aiv() for _ in range(25)]
            stop_ev.set()
            t.join(timeout=30)
            p50 = pct(fg_lat, 0.5)
            results["fg_overlap_suite"][ov_name] = {
                "fg_p50_ms": round(p50, 4),
                "fg_p90_ms": round(pct(fg_lat, 0.9), 4),
                "delta_vs_idle_ms": round(p50 - fg_idle_p50, 4),
                "delta_vs_idle_pct": round((p50 - fg_idle_p50) / fg_idle_p50 * 100.0, 2),
                "bg_completed_puts": bg_iters[0],
            }
        print("[SUITE3-FG-OVERLAP]:", json.dumps(results["fg_overlap_suite"]), flush=True)

    store.close()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-ip", default="127.0.0.1", help="Host IP for TransferEngine / Mooncake")
    ap.add_argument("--master", default="127.0.0.1:33560", help="Mooncake master RPC address")
    ap.add_argument("--metadata", default="http://127.0.0.1:33561/metadata", help="Mooncake HTTP metadata URL")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--global-segment-gb", type=int, default=8)
    ap.add_argument("--prefix", default="m1-bench")
    ap.add_argument("--numa-tag", default="numa0")
    ap.add_argument("--block-counts", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--aiv-cops-dir", default="", help="Optional path containing patched lmcache_ascend.c_ops for Suite 2/3")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run_benchmark(args)
    print("M1_BENCH_DONE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
