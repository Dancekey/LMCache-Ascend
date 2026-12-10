#!/usr/bin/env python3
"""Reference extraction of the 8 -> 16 -> 24 STORE AIV staircase prototype hook.

This file isolates ONLY the AIV staircase control logic that was verified in
single-node E4 end-to-end tests (1,500 STOREs, 100% stayed at 8 cores under
20 QPS 90%-prefix traffic, Mean -3.1% / P99 -8.4%).

Production note for upstreaming into LMCache/csrc/ascend/mp_mem_kernels.cpp:
  - Replace os.environ["KS_STORE_AIV_CAP"] mutation with an atomic C++ config
    and per-device pre-allocated aclrtEvent backlog ring (avoiding glibc
    setenv/getenv races, string parsing overhead, and LMCache #7128 event leaks).
  - Add hysteresis (e.g., up=[3, 9], down=[1, 5]) + consecutive-step debounce
    to avoid tier flapping at threshold boundaries.
"""

from __future__ import annotations

from collections import Counter
import functools
import os
import threading
from typing import Any


class StoreAivStaircaseHook:
    """Minimal thread-safe prototype wrapping LMCacheDrivenTransferModule.store."""

    def __init__(self, low_cap: int = 8, mid_cap: int = 16, high_cap: int = 24) -> None:
        self.low_cap = low_cap
        self.mid_cap = mid_cap
        self.high_cap = high_cap
        self._lock = threading.Lock()
        self.store_inflight = 0
        self.store_max_inflight = 0
        self.aiv_cap_hist: Counter[int] = Counter()

    def select_cap(self, inflight: int) -> int:
        if inflight <= 2:
            return self.low_cap
        if inflight <= 8:
            return self.mid_cap
        return self.high_cap

    def wrap_store(self, orig_store: Any) -> Any:
        """Preserve @request_handler attributes via functools.wraps."""

        @functools.wraps(orig_store)
        def _wrapped_store(module_self: Any, *args: Any, **kwargs: Any) -> Any:
            with self._lock:
                self.store_inflight += 1
                cur = self.store_inflight
                if cur > self.store_max_inflight:
                    self.store_max_inflight = cur
                cap = self.select_cap(cur)
                self.aiv_cap_hist[cap] += 1
            os.environ["KS_STORE_AIV_CAP"] = str(cap)
            try:
                return orig_store(module_self, *args, **kwargs)
            finally:
                with self._lock:
                    self.store_inflight = max(0, self.store_inflight - 1)

        return _wrapped_store

    def install(self, transfer_module_cls: type) -> None:
        if getattr(transfer_module_cls, "_aiv_staircase_hooked", False):
            return
        transfer_module_cls._aiv_staircase_hooked = True
        transfer_module_cls.store = self.wrap_store(transfer_module_cls.store)
