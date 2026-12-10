#!/usr/bin/env python3
"""M1-Peer: Cross-process same-host (owner NPU -> reader NPU) Mooncake
Native 93-plane Multi-Buffer vs Device Stage Buffer + Merged Single-Buffer.

Tests the actual HIXL/RoCE cross-process transfer plane (distinct from LocalCopyEngine).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import socket
import time
from typing import Any

ALIGN = 2 * 1024 * 1024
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
KEEPALIVE: list[Any] = []


def pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    pos = p * (len(s) - 1)
    lo = int(pos)
    hi = min(len(s) - 1, lo + 1)
    return s[lo] + (pos - lo) * (s[hi] - s[lo])


def round_up(val: int, align: int = ALIGN) -> int:
    return ((val + align - 1) // align) * align


def alloc_aligned(torch: Any, device: str, sz: int) -> tuple[Any, int, int]:
    reg_len = round_up(sz)
    raw = torch.empty(reg_len + ALIGN, dtype=torch.uint8, device=device)
    raw.zero_()
    base = raw.data_ptr()
    aligned = round_up(base)
    view = raw[aligned - base : aligned - base + reg_len]
    KEEPALIVE.append(raw)
    return view, aligned, reg_len


def build_planes(region: Any, nb: int, sizes: list[int]) -> list[Any]:
    out = []
    cur = 0
    for sz in sizes:
        cur = round_up(cur, 256)
        out.append(region[cur : cur + nb * sz].view(nb, sz))
        cur += nb * sz
    return out


def connect(role: str, port: int) -> socket.socket:
    if role == "owner":
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", port))
        s.listen(1)
        s.settimeout(120)
        conn, _ = s.accept()
        s.close()
        return conn
    deadline = time.monotonic() + 120
    while True:
        try:
            return socket.create_connection(("127.0.0.1", port), timeout=5)
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.3)


def xchg(wire: Any, tag: str, payload: Any) -> Any:
    wire.write((json.dumps({"tag": tag, "v": payload}) + "\n").encode())
    wire.flush()
    line = wire.readline(1 << 20)
    msg = json.loads(line)
    assert msg["tag"] == tag, (tag, msg)
    return msg["v"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--role", choices=("owner", "reader"), required=True)
    ap.add_argument("--device", type=int, required=True)
    ap.add_argument("--self-ip", default="127.0.0.1")
    ap.add_argument("--master", default="127.0.0.1:33560")
    ap.add_argument("--metadata", default="http://127.0.0.1:33561/metadata")
    ap.add_argument("--peer-port", type=int, default=33575)
    ap.add_argument("--prefix", default="m1peer")
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    import torch_npu  # noqa: F401
    from mooncake.store import MooncakeDistributedStore, ReplicateConfig
    from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import global_te

    device = f"npu:{args.device}"
    torch.npu.set_device(args.device)
    te = global_te.get_transfer_engine(args.self_ip, device_name=None)
    segment = f"{args.self_ip}:{te.get_rpc_port()}"
    store = MooncakeDistributedStore()
    rc = int(store.setup(
        local_hostname=segment,
        metadata_server=args.metadata,
        global_segment_size=4 << 30,
        local_buffer_size=0,
        protocol="ascend",
        rdma_devices="",
        master_server_addr=args.master,
        engine=te.get_engine(),
    ))
    if rc != 0:
        raise RuntimeError(f"store.setup rc={rc}")

    nb = 64
    blk_bytes = sum(REAL_93_SIZES)
    reg_kv, ptr_kv, len_kv = alloc_aligned(torch, device, nb * (blk_bytes + 93 * 256))
    reg_stg, ptr_stg, len_stg = alloc_aligned(torch, device, 16 * blk_bytes)
    global_te.register_buffer([ptr_kv, ptr_stg], [len_kv, len_stg])

    planes = build_planes(reg_kv, nb, REAL_93_SIZES)
    if args.role == "owner":
        for pi, p in enumerate(planes):
            vals = torch.tensor([(pi * 29 + b * 13 + 5) & 0xFF for b in range(nb)], dtype=torch.uint8, device=device)
            p.copy_(vals.unsqueeze(1).expand_as(p))
        torch.npu.synchronize()

    config = ReplicateConfig()
    config.prefer_alloc_in_same_node = True
    config.preferred_segment = segment

    summary: dict[str, Any] = {"role": args.role, "device": device, "cases": []}
    with connect(args.role, args.peer_port) as conn:
        conn.settimeout(120)
        with conn.makefile("rwb") as wire:
            peer_seg = xchg(wire, "hello", segment)
            assert peer_seg != segment
            for n_blk in (1, 4, 16):
                bids = [(i * 3 + 2) % nb for i in range(n_blk)]
                bids_dev = torch.tensor(bids, dtype=torch.long, device=device)
                total_bytes = n_blk * blk_bytes
                multi_addrs = [[int(p.data_ptr()) + b * sz for p, sz in zip(planes, REAL_93_SIZES)] for b in bids]
                multi_sizes = [list(REAL_93_SIZES) for _ in bids]
                stg_perblk_addrs = [[ptr_stg + i * blk_bytes] for i in range(n_blk)]
                stg_perblk_sizes = [[blk_bytes] for _ in range(n_blk)]

                case_row: dict[str, Any] = {"blocks": n_blk, "total_bytes": total_bytes, "arms": {}}
                for arm in ("A_native_93xN", "B1_stage_perblk", "B1_stage_merged"):
                    lat_mc, lat_vec, lat_tot = [], [], []
                    for r in range(-2, args.iters):
                        tag = f"{args.prefix}/b{n_blk}/{arm}/r{r}"
                        keys = [f"{tag}/m"] if arm == "B1_stage_merged" else [f"{tag}/k{i}" for i in range(n_blk)]
                        if args.role == "owner":
                            torch.npu.synchronize()
                            t0 = time.perf_counter()
                            if arm == "A_native_93xN":
                                t_v = 0.0
                                t_m0 = t0
                                codes = list(store.batch_put_from_multi_buffers(keys, multi_addrs, multi_sizes, config))
                            else:
                                stg2d = reg_stg[:total_bytes].view(torch.int32).view(n_blk, blk_bytes // 4)
                                col = 0
                                for p, sz in zip(planes, REAL_93_SIZES):
                                    w = sz // 4
                                    stg2d[:, col : col + w].copy_(p.view(torch.int32).index_select(0, bids_dev))
                                    col += w
                                torch.npu.synchronize()
                                t_m0 = time.perf_counter()
                                t_v = (t_m0 - t0) * 1e3
                                if arm == "B1_stage_perblk":
                                    codes = list(store.batch_put_from_multi_buffers(keys, stg_perblk_addrs, stg_perblk_sizes, config))
                                else:
                                    codes = list(store.batch_put_from_multi_buffers(keys, [[ptr_stg]], [[total_bytes]], config))
                            t1 = time.perf_counter()
                            assert all(int(c) >= 0 for c in codes), codes
                            xchg(wire, f"put_done_{tag}", True)
                            xchg(wire, f"get_done_{tag}", True)
                            for k in keys:
                                try:
                                    store.remove(k)
                                except Exception:
                                    pass
                            if r >= 0:
                                lat_vec.append(t_v)
                                lat_mc.append((t1 - t_m0) * 1e3)
                                lat_tot.append((t1 - t0) * 1e3)
                        else:
                            xchg(wire, f"put_done_{tag}", True)
                            if r == 0:
                                for p in planes:
                                    p.fill_(0xA5)
                                reg_stg[:total_bytes].fill_(0x5A)
                                torch.npu.synchronize()
                            t0 = time.perf_counter()
                            if arm == "A_native_93xN":
                                codes = list(store.batch_get_into_multi_buffers(keys, multi_addrs, multi_sizes))
                                t_m1 = time.perf_counter()
                                t_v = 0.0
                                t1 = t_m1
                            else:
                                if arm == "B1_stage_perblk":
                                    codes = list(store.batch_get_into_multi_buffers(keys, stg_perblk_addrs, stg_perblk_sizes))
                                else:
                                    codes = list(store.batch_get_into_multi_buffers(keys, [[ptr_stg]], [[total_bytes]]))
                                t_m1 = time.perf_counter()
                                stg2d = reg_stg[:total_bytes].view(torch.int32).view(n_blk, blk_bytes // 4)
                                col = 0
                                for p, sz in zip(planes, REAL_93_SIZES):
                                    w = sz // 4
                                    p.view(torch.int32).index_put_((bids_dev,), stg2d[:, col : col + w].contiguous(), accumulate=False)
                                    col += w
                                torch.npu.synchronize()
                                t1 = time.perf_counter()
                                t_v = (t1 - t_m1) * 1e3
                            assert all(int(c) >= 0 for c in codes), codes
                            if r == 0:
                                for pi, p in enumerate(planes):
                                    obs = p.index_select(0, bids_dev)
                                    exp = torch.tensor([(pi * 29 + b * 13 + 5) & 0xFF for b in bids], dtype=torch.uint8, device=device).unsqueeze(1).expand_as(obs)
                                    assert torch.equal(obs, exp), f"peer byte mismatch arm={arm} b={n_blk} plane={pi}"
                            xchg(wire, f"get_done_{tag}", True)
                            if r >= 0:
                                lat_mc.append((t_m1 - t0) * 1e3)
                                lat_vec.append(t_v)
                                lat_tot.append((t1 - t0) * 1e3)
                    p50 = pct(lat_tot, 0.5)
                    case_row["arms"][arm] = {
                        "mc_p50_ms": round(pct(lat_mc, 0.5), 4),
                        "vec_p50_ms": round(pct(lat_vec, 0.5), 4),
                        "total_p50_ms": round(p50, 4),
                        "total_p90_ms": round(pct(lat_tot, 0.9), 4),
                        "eff_gbs": round((total_bytes / 1e9) / (p50 / 1e3), 2) if p50 > 0 else 0.0,
                        "byte_exact": True,
                    }
                summary["cases"].append(case_row)
                print(f"[M1-PEER {args.role}] b={n_blk}:", json.dumps(case_row["arms"]), flush=True)

    store.close()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"M1_PEER_{args.role.upper()}_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
