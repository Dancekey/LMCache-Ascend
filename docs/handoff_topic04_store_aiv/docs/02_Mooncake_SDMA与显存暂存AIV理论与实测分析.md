# Mooncake 原生 SDMA/Batch 多段搬运 vs 显存暂存区 + AIV 核：理论分析与实测设计

> 日期：2026-12-10
> 对应议题：议题 4（STORE 与 AIV）衍生问题 / 全局待办 `M1`
> 源码依据：`vllm-ascend@4ebb3090` (`mooncake_backend.py`)、`Mooncake@0d1a804` (`ascend_direct_transport/local_copy_engine.cpp`, `ascend_direct_transport.cpp`)

---

## 1. 核心问题定义

在昇腾平台（Atlas 900 A3）上：
- **LMCache MP** 采用“传块号列表（锁页 `0.09 ms`）→ 芯片内 AIV 向量核将零散分页 KV 收集进连续显存 `stage buffer`（约 `100 MiB`）→ 硬件 DMA 一次性整块大拷贝（`23–25 MiB/chunk`）”的两阶段路径；
- **Mooncake** 采用“主机 CPU 换算 `(显存地址, 长度)` 离散段表 → 直接调用 `batch_put_from_multi_buffers` / `batch_get_into_multi_buffers` 下发给 Transfer Engine（本机走 `LocalCopyEngine` 的 `aclrtMemcpyBatch` / 退化逐段 `aclrtMemcpyAsync` SDMA，跨进程/跨机走 `HIXL`/RoCE 多段传输）”的直传路径。

**核心追问**：
1. 在真实离散 KV 布局下，Mooncake 原生多段 SDMA/Batch 搬运相比“显存 `stage buffer` + AIV 合单/散写”是否天然更慢？
2. 如果确实更慢，能否**不照搬 LMCache 的 host 下发 `block_id` 协议**，而是在 Mooncake 现有 `(addrs[], sizes[])` 段表与对象键语义完全不变的前提下，仅把数据面改为“先用 AIV 核合单进一块连续显存 `stage buffer`（读路径则先整块拉进 `stage buffer` 再由 AIV 散写回原地址），再以 1 个连续大地址调 Mooncake 原生 `put`/`get`”？

---

## 2. 源码级链路拆解与理论瓶颈模型

### 2.1 真实 GLM-5.2 单块碎片化程度
实采 12 号机 PP1 真实布局（`real-93-m12.json`，单块 `5,818,112 B` ≈ `5.55 MiB`）：
- 包含 **93 个独立离散平面**：37 层 MLA `kv_c`（每段 `128 KiB`）、37 层 `k_pe`（每段 `16 KiB`）、9 层稀疏索引（`16 KiB` / `32 KiB` / `256 B`）；
- **平均单段仅 `62.5 KiB`**，最小段低至 **`256 B`**；
- 一次 16 块（`93.09 MB`）或 64 块（`372.36 MB` = 8K 完整 KV）批量传输，原生多段路径会产生 **`1,488` 到 `5,952` 个零散传输描述符**！

### 2.2 昇腾底层搬运引擎的小包断崖效应（12-09 CANN 9.2.2 实测锚点与固定开销拆解）
2026-12-09 12 号机实测单卡 UB/DMA 块大小带宽曲线（Die 2 -> node 5，100% 预锁页 `MAPPED-D2D`，非 pin_memory 问题），按 $T(B) = T_{\text{固定起手}} + B / \text{BW}_{\text{峰值}}$ 拆解如下：

| 单笔拷贝大小 | H2D 实测带宽 | H2D 总耗时 | 纯线上搬运（按 `108.2 GB/s`） | **H2D 每笔固定起手开销** | D2H 实测带宽 | **D2H 每笔固定起手开销** |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `64 KiB` | `4.53 GB/s` | `14.47 µs` | `0.61 µs` | **`13.86 µs`（占 95.8%）** | `3.61 GB/s` | **`17.33 µs`（占 95.5%）** |
| `256 KiB` | `11.68 GB/s` | `22.44 µs` | `2.42 µs` | `20.02 µs` | `12.51 GB/s` | `17.68 µs` |
| `1 MiB` | `38.32 GB/s` | `27.36 µs` | `9.69 µs` | `17.67 µs` | `36.22 GB/s` | `15.84 µs` |
| `4 MiB` | `73.92 GB/s` | `56.74 µs` | `38.76 µs` | `17.98 µs` | `60.99 GB/s` | `16.34 µs` |
| `16 MiB` | `97.74 GB/s` | `171.65 µs` | `155.03 µs` | `16.62 µs` | `74.14 GB/s` | `16.58 µs` |
| `64 MiB` | `105.19 GB/s` | `637.98 µs` | `620.12 µs` | `17.86 µs` | `78.27 GB/s` | `18.54 µs` |

可见小包带宽暴跌并非锁页问题，而是每笔传输存在恒定 `~16–18 µs` 的驱动入队/STARS 调度/唤醒固定起手开销；即便在 Mooncake 批量无逐段同步提交下，1,488 段离散搬运仍叠加硬件 DMA 描述符切换空隙（每多 1 段约 `+2–4 µs`）、C++ 逐 slice 跟踪和 HIXL/RoCE 小包 WQE 窗口未打满，导致原生 16 块 PUT 跌至 `10.6–11.7 GB/s`。

同时在 `Mooncake/mooncake-transfer-engine/src/transport/ascend_transport/ascend_direct_transport/local_copy_engine.cpp:179–194` 中可见：
- 若运行时支持 `aclrtMemcpyBatch`（单批上限 `4,096` 段），虽能减少主机下发 syscall，但硬件底层仍需按几百/几千个 `16–128 KiB` 离散源/目的地址逐段发起 DMA 事务，且 64 块（`5,952` 段）直接超过 `4,096` 上限被切成两批；
- 若遇到 `ACL_ERROR_RT_FEATURE_NOT_SUPPORT (207000)`，代码直接退化为 `CopyWithAsync` 循环逐段调用 `aclrtMemcpyAsync`，CPU 下发与段间启动空隙会进一步放大（我们在 04 方向已测过仅拆成 4 段 `512 KiB` 就反慢 `21.6%`）。

### 2.3 改造后的收益不等式（不改 `block_id` 协议）
设批量总字节为 $B$，离散段数为 $M$（如 $M = 93 \times N_{\text{blocks}}$）：
- **原生多段总耗时**：
  $$T_{\text{native}}(B, M) = T_{\text{cpu\_desc}}(M) + \frac{B}{\text{BW}_{\text{small}}(B/M)} + M \cdot t_{\text{gap}}$$
- **显存 Stage Buffer + AIV 方案总耗时**（保持原 `(addrs[], sizes[])` 与原 Mooncake 对象键）：
  $$T_{\text{stage+aiv}}(B, M) = T_{\text{copy\_table}}(M) + T_{\text{AIV\_gather/scatter}}(B, \text{cores}) + \frac{B}{\text{BW}_{\text{large}}(B)} + t_{\text{sync}}$$

其中：
1. 片内 HBM 带宽高达 ~`1.6 TB/s`，2026-12-09 实测真实 Ascend C AIV 收集核（41 层 `25.6 MiB`）仅需 **`0.033 ms`（24 核）~ `0.058 ms`（8 核）**；
2. 把 $M$ 个小段合成 1 个大段（或每块 1 个 `5.82 MB` 段）后，DMA/HIXL 传输带宽从 $\text{BW}_{\text{small}}$（`3–12 GB/s`）跃升至 $\text{BW}_{\text{large}}$（`40–80+ GB/s`）；
3. **收益成立的核心前提**：
   - 必须使用 **单 kernel（或极少 launch）的原生 Ascend C AIV Gather/Scatter 核**（若用 Python 循环 93 次 `index_select`，93 次 kernel launch 自身就可能吃掉数毫秒抵消收益）；
   - 必须核算 **对前台 AIV 向量算子（SwiGLU/Mul/Add）的并发争用**（8 核可将拖慢控制在 `+7.3%`、24 核约 `+13.5%`）以及 **双槽 `stage buffer` 显存占用（约 `50–100 MiB`，占 64 GiB HBM `<0.16%`）**；
   - **写入（Put）与读取（Get）权重不同**：写入可在后台异步流水执行，而读取路径的 `Get -> AIV Scatter` 处于首 token 关键路径上，必须双向分别实测。

---

## 3. 实测验证结果（2026-12-10 12 号机实机 `M1` 全套闭环，100% 逐字节校验通过）

> 原始实测核心摘要见本交接包 `../data/m1_mooncake_summary_20261210.json`。
> 运行环境：Mooncake `0.3.14.post1`（`ASCEND_BUFFER_POOL=0:0`、`ASCEND_LOCAL_COMM_RES=1.3`、`HCCL_INTRA_ROCE_ENABLE=1`、`ASCEND_AUTO_CONNECT=1`），`numactl --cpunodebind=N --membind=N` 强绑同 NUMA 节点（分别测奇数 `node 7` 与偶数 `node 4` 消除 `+40%` 奇偶差异）。

### 3.1 真实 GLM-5.2 93-plane 离散布局（纯 Mooncake 搬运段 vs PyTorch 93 次循环收集/散写）

| 路径与 NUMA（每块 `5.82 MB` = 93 离散平面，均 `byte_exact=True`） | 原生多段 `A`（PUT / GET） | 显存 Stage + 每块 1 连续段（保留原 key，纯 Mooncake 搬运段 PUT / GET） | 纯搬运段提速 | PyTorch 93 次循环 Gather / Scatter 开销 |
| --- | ---: | ---: | --- | ---: |
| 本机 `node 7` · 1 块 (`5.82 MB`, 93 段) | `1.137` / `0.593 ms` (`5.12 / 9.82 GB/s`) | **`0.465` / `0.230 ms`** | PUT **2.45×** / GET **2.58×** | `5.58 / 7.62 ms`（反慢） |
| 本机 `node 7` · 4 块 (`23.27 MB`, 372 段) | `2.530` / `1.268 ms` (`9.20 / 18.36 GB/s`) | **`0.855` / `0.477 ms`** | PUT **2.96×** / GET **2.66×** | `2.34 / 10.51 ms` |
| 本机 `node 7` · 16 块 (`93.09 MB`, 1,488 段) | `7.949` / `3.948 ms` (`11.71 / 23.58 GB/s`) | **`2.419` / `1.371 ms`**（合并单段 GET `1.070 ms`） | PUT **3.29×** / GET **2.88–3.69×** | `2.38 / 11.00 ms` |
| 本机 `node 4` · 16 块 (`93.09 MB`, 1,488 段) | `8.784` / `3.635 ms` (`10.60 / 25.61 GB/s`) | **`2.564` / `1.379 ms`**（合并单段 GET `1.064 ms`） | PUT **3.43×** / GET **2.64–3.42×** | `5.64 / 11.43 ms` |
| 跨进程 HIXL (`dev 14 → 15`) · 16 块 (`93.09 MB`) | PUT `9.192 ms` / Peer GET `5.317 ms` | PUT **`2.431 ms`** / Peer GET **`4.148 ms`** | PUT **3.78×** / Peer GET **1.28×** | `2.22 / 9.90 ms` |

**关键发现 1**：Mooncake 原生 93-plane 多段搬运确实存在严重的碎片化瓶颈——仅把每块 93 段合为 **1 个 `5.82 MB` 连续段（完全保留原逐块 object key、零协议改动）**，纯 Mooncake PUT 就直接提速 **`2.45×–3.78×`**、本机 GET 提速 **`2.58×–3.69×`**、跨进程 HIXL Peer GET 提速 **`1.28×–1.96×`**。但若用 Python 循环 93 次 PyTorch 算子做收集/散写，93 次小 kernel launch（`2.3–11.4 ms`）会吃光全部 GET 收益。

### 3.2 单融合 Ascend C AIV 核（41 层 MLA `multi_layer_block_kv_transfer`）+ 显存 Stage Buffer 端到端总账（计入 AIV + 搬运 + 同步）

| 传输面与规模（每 chunk 4 块 = `26.87 MB`，原生 `164` 段/chunk） | 方向 | 原生多段 `A` 总耗时（有效带宽） | **Stage + Ascend C AIV-8 总耗时（含 AIV）** | **Stage + Ascend C AIV-24 总耗时（含 AIV）** | **净提速（总耗时 / 带宽）** |
| --- | :---: | ---: | ---: | ---: | --- |
| **本机 `node 7`** · 1 chunk (`26.87 MB`, 164 段) | PUT | `1.422 ms` (`18.90 GB/s`) | `0.987 ms` (AIV `0.108 ms`, `27.23 GB/s`) | **`0.949 ms`** (AIV `0.079 ms`, **`28.31 GB/s`**) | **`-33.3%`** (`1.50×`) |
| **本机 `node 7`** · 1 chunk (`26.87 MB`, 164 段) | GET | `0.810 ms` (`33.16 GB/s`) | `0.512 ms` (AIV `0.092 ms`, `52.48 GB/s`) | **`0.502 ms`** (AIV `0.093 ms`, **`53.53 GB/s`**) | **`-38.0%`** (`1.61×`) |
| **本机 `node 7`** · 2 chunks (`53.74 MB`, 328 段) | PUT | `2.534 ms` (`21.21 GB/s`) | `1.740 ms` (AIV `0.155 ms`, `30.89 GB/s`) | **`1.672 ms`** (AIV `0.101 ms`, **`32.14 GB/s`**) | **`-34.0%`** (`1.52×`) |
| **本机 `node 7`** · 2 chunks (`53.74 MB`, 328 段) | GET | `1.108 ms` (`48.51 GB/s`) | `0.810 ms` (AIV `0.124 ms`, `66.36 GB/s`) | **`0.795 ms`** (AIV `0.118 ms`, **`67.57 GB/s`**) | **`-28.2%`** (`1.39×`) |
| **本机 `node 7`** · 4 chunks (`107.48 MB`, 656 段) | PUT | `4.231 ms` (`25.40 GB/s`) | `3.263 ms` (AIV `0.332 ms`, `32.94 GB/s`) | **`3.195 ms`** (AIV `0.254 ms`, **`33.64 GB/s`**) | **`-24.5%`** (`1.32×`) |
| **本机 `node 7`** · 4 chunks (`107.48 MB`, 656 段) | GET | `1.938 ms` (`55.47 GB/s`) | `1.402 ms` (AIV `0.189 ms`, `76.67 GB/s`) | **`1.391 ms`** (AIV `0.184 ms`, **`77.24 GB/s`**) | **`-28.2%`** (`1.39×`) |
| **本机 `node 4` (偶 NUMA)** · 4 chunks (`107.48 MB`) | PUT | `5.152 ms` (`20.86 GB/s`) | `3.377 ms` (`31.82 GB/s`) | **`3.285 ms`** (**`32.72 GB/s`**) | **`-36.2%`** (`1.57×`) |
| **本机 `node 4` (偶 NUMA)** · 4 chunks (`107.48 MB`) | GET | `2.413 ms` (`44.54 GB/s`) | `1.412 ms` (`76.13 GB/s`) | **`1.390 ms`** (**`77.31 GB/s`**) | **`-42.4%`** (`1.74×`) |
| **跨进程 HIXL (`dev 14 → 15`)** · 1 chunk (`26.87 MB`) | PUT / GET | `1.206` / `1.689 ms` (`22.3 / 15.9 GB/s`) | `1.059` / `1.471 ms` (`25.4 / 18.3 GB/s`) | **`0.981` / `1.468 ms`** (**`27.4 / 18.3 GB/s`**) | PUT **`-18.7%`** / GET **`-13.1%`** (P90 `-39.7% / -23.2%`) |
| **跨进程 HIXL (`dev 14 → 15`)** · 2 chunks (`53.74 MB`) | PUT / GET | `2.323` / `2.766 ms` (`23.1 / 19.4 GB/s`) | `1.716` / `2.609 ms` (`31.3 / 20.6 GB/s`) | **`1.673` / `2.589 ms`** (**`32.1 / 20.8 GB/s`**) | PUT **`-28.0%`** / GET **`-6.4%`** |
| **跨进程 HIXL (`dev 14 → 15`)** · 4 chunks (`107.48 MB`) | PUT / GET | `3.670` / `5.276 ms` (`29.3 / 20.4 GB/s`) | `3.211` / `4.920 ms` (`33.5 / 21.9 GB/s`) | **`3.083` / `4.895 ms`** (**`34.9 / 22.0 GB/s`**) | PUT **`-16.0%`** / GET **`-7.2%`** (PUT P90 `-37.6%`) |

### 3.3 叠加前台 AIV 向量链（SwiGLU + Mul + Add）并发争用实测（4 chunks = `107.48 MB` 持续后台 PUT）

| 后台 PUT 方案 | `node 4` 前台 AIV P50（相对空载 `0.3056 ms`） | `node 7` 前台 AIV P50（相对空载 `0.3214 ms`） | 同时间窗后台完成 PUT 笔数 |
| --- | ---: | ---: | ---: |
| 原生多段 `A`（`41×16=656` 段） | `0.3145 ms` (`+2.92%`) | `0.3391 ms` (`+5.52%`) | `27–28` 笔 |
| **Stage + Ascend C AIV-8** | **`0.3040 ms` (`-0.54%`)** | **`0.3156 ms` (`-1.79%`)** | **`44–45` 笔（`+61%`）** |
| **Stage + Ascend C AIV-24** | **`0.3037 ms` (`-0.61%`)** | **`0.3168 ms` (`-1.42%`)** | **`45–47` 笔（`+68%`）** |

### 3.4 最终架构结论（直接答复领导）

1. **实锤确认**：Mooncake 原生多段 SDMA/Batch 搬运在真实离散 KV 布局下确实显著慢于“显存 `Stage Buffer` + 融合 Ascend C AIV 核”（41 层 MLA `164–656` 段下原生本机慢 **`24.5%–42.4%`**、跨进程 HIXL 慢 **`6.4%–28.0%`**，且 93 平面平均仅 `62.5 KiB` 的真 GLM-5.2 布局纯搬运段差距高达 **`2.45×–3.78×`**）。
2. **完全无需重做 `block_id` 协议**：保留 Mooncake 原有的对象键、块号与 `(addrs[], sizes[])` 地址列表接口，只需在 `AscendStoreConnector` 内部挂载约 `50–100 MiB`（`<0.16%` 64 GiB HBM）的连续显存暂存区 + **单个融合 Ascend C AIV Gather/Scatter 核**（切忌用 Python 循环逐层调 PyTorch 算子！），将每个块的 93 个离散平面收拢成 **1 个连续 `5.82 MB` 段**喂给原生 `batch_put`/`batch_get`，即可在**双向（PUT 与 GET）及跨进程 HIXL 下全面提速，且将后台 PUT 吞吐提升 `+61%–68%`、前台 AIV 向量算子几乎零抖动**。

---

## 4. 业界现状与 `vllm-ascend` 工程落地改动评估（Mooncake 核心 0 改动）

### 4.1 社区与本仓现状对比
- **LMCache-Ascend**：已在 `csrc/kernels/kernels/multi_layer/multi_layer_block_mem_kernels.cpp` 完整实现“显存 Stage Buffer + 单融合 Ascend C AIV 核”。
- **vLLM-Ascend P2P 连接器（`kv_p2p/`）**：`mooncake_connector.py:1380`、`mooncake_hybrid_connector.py:1021`、`mooncake_layerwise_connector.py:1910` 已使用 `torch_npu.npu_gather_pa_kv_cache` / `npu_scatter_pa_kv_cache` 做显存暂存重排，但仍写在 Python 逐层 `for` 循环中（未融合为单核），且 **KV 共享池连接器 `kv_pool/ascend_store/` 尚未接入任何显存暂存合单**。

### 4.2 改动范围与工作量（全在 `vllm-ascend` 侧，MVP 约 3–5 人日，生产化约 1–2 周）
1. **通用异构变长多平面单融合 Ascend C AIV 核（~250–350 行 C++，可复用 `lmcache-ascend` 模板）**：接收设备侧 `(src_ptrs[], dst_offsets[], sizes[])` 扁平段表，1 次 kernel launch 支持 GLM-5.2 93-plane 混合宽度（`128K/16K/32K/256B`）双向 Gather/Scatter，并透传 `aiv_cap`（如 8/24 核）上限参数。
2. **显存暂存区与注册管理（`kv_pool/ascend_store/pool_worker.py`，~100–150 行）**：初始化时申请 `50–100 MiB`（2 MiB 对齐、双槽乒乓）连续显存 `stage_buffer` 并一次性注册到 `global_te.register_buffer()`，预分配复用小段表缓冲。
3. **传输拦截胶水与默认关开关（`kv_pool/ascend_store/kv_transfer.py` + `backend/mooncake_backend.py`，~100–150 行）**：新增默认关闭环境变量 `VLLM_ASCEND_MOONCAKE_STAGE_AIV`（统一注册到 `vllm_ascend/envs.py`）；PUT 前 Gather 到 `stage_buffer` 再调原生 `batch_put_from_multi_buffers`，GET 后拉到 `stage_buffer` 再 Scatter 回原离散地址；Mooncake C++ 核心、`mooncake_master` 及对象键协议 **0 改动**。

