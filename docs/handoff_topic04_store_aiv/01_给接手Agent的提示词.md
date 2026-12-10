# 给接手 AI Agent 的提示词模板（议题 4：LMCache AIV/SDMA + Mooncake 数据面优化）

> 使用方法：根据接手同事当前要推进的主线，直接复制下面对应的 **Prompt 1（总接手）**、**Prompt 2（主线一：LMCache）** 或 **Prompt 3（主线二：Mooncake，推荐优先）** 粘贴给新的 AI Agent（Codex / Claude Code / Antigravity 等），并按括号提示补充你本地的工作目录路径即可。

---

## Prompt 1：双主线总入口（首次接手快速对齐全貌）

```text
请接手【昇腾 NPU KV Cache 卸载优化（LMCache AIV/SDMA 与 Mooncake 数据面）】项目。

【先读材料（都在本交接目录内）】
1. 交接总览：00_交接说明.md
2. 完整实测结论：docs/01_STORE与AIV_最终结论.md 与 docs/02_Mooncake_SDMA与显存暂存AIV理论与实测分析.md
3. 已有原型代码与基准：
   - 公开参考分支：https://github.com/Dancekey/LMCache-Ascend/tree/handoff/topic04-store-aiv-20261210
   - 补丁：patches/01_lmcache_ascend_store_aiv8_fixed.patch、patches/02_lmcache_ascend_store_aiv_dynamic_cap.patch
   - 基准脚本与结果：code_and_benchmarks/ 与 data/

【项目已收敛为两条独立主线，请勿混淆也勿过度设计】
- 主线一（LMCache 方向）：检查上游 LMCache/LMCache@dev 主干现有机制能否直接满足业务需求。
  - 已知上游现状（2026-12-10 联网核实）：
    1) 上游已在 lmcache/v1/multiprocess/object_group_transfer/{direct_copy,gpu_dma}.py 建成完整的 Direct Copy (DMA) vs Staged Kernel 决策机制（PR #5308 / #5506 / #6299 / #7271），结构上拒绝 format 16/17 且设有 32 KiB 块地板；
    2) PR #6548 已将 Ascend MP 原生核迁入 LMCache 主仓 csrc/ascend/（含去 OpCommand 与释放 GIL）；Ascend 暂未实现 execute_direct_copy_transfer，默认 100% 走 AIV+暂存区；
    3) 对 GLM-5.2（format 17）场景，我们已实测证伪 SDMA 直拷（真实布局 0 B 覆盖，人工连续拆 4 段反慢 21.6%），因此主干默认行为已满足需求；唯一可选优化是 csrc/ascend/mp_mem_kernels.cpp 里的后台 STORE AIV 8->16->24 动态调核（端到端收益 3%–8% 尾延迟，优先级低于主线二）。
- 主线二（Mooncake 方向，高优先级）：解决 Mooncake 原生多段 SDMA/HIXL 小包慢的问题。
  - 已实测闭环：昇腾单笔传输有 ~16–18 µs 固定起手开销，Mooncake 传输 GLM-5.2 93-plane（均 62.5 KiB、最小 256 B）时原生 16 块 PUT 仅 10.6–11.7 GB/s；借鉴 LMCache 思路做“双槽显存 stage_buffer + 单融合 Ascend C AIV Gather/Scatter 核”（不改 key 与对象字节序）后，总账降耗时 24.5%–42.4%（本机）/ 6.4%–28.0%（跨进程 HIXL），前台 AIV 几乎零抖动且后台吞吐 +61%–68%。
  - 必须先对照社区最新进展避免重复造轮子：
    - Mooncake RFC #5440 + PR #5439（RealClient 双半区 GPU Staging + 单融合 Gather/Scatter 核，NVLink 7x–9x 提速，同款架构、Ascend 侧空白）；
    - Mooncake PR #5040（ROCm HipTransport ≤1 MiB 批拷贝核，17x–63x）；
    - Mooncake PR #6176（Ascend A3/A5 CPU 热路径 + aclrtHostRegisterV2 锁页 + 相邻连续段合并，与非连续 93-plane Stage+AIV 互补）。

【硬性纪律】
1. 不重复做已证伪项（LMCache GLM-5.2 SDMA 直拷、Mooncake Python 循环 93 次调 PyTorch 收集/散写）。
2. 如在 NPU 机器上运行测试，结束后必须立即停止全部自启服务（vLLM / LMCache / Mooncake Master / 客户端），并用 npu-smi info 与 free -h 核验 NPU 与内存完全释放。
3. 所有代码改动保持默认关闭（Default-OFF），提交遵循 Conventional Commits + Signed-off-by，且绝不向公开仓库写入内网 IP、账号、凭证或私有路径。

请先阅读上述文档与代码，联网核对一遍当前上游 PR（LMCache #6548/#7278、Mooncake #5440/#5439/#6176）的最新合并状态，然后向我汇报：当前应优先推进主线一还是主线二，以及最小可行落地方案（控制在最小改动集内）。
```

---

## Prompt 2：主线一专用（LMCache 主干对齐与可选轻量 AIV 调核）

```text
请帮我推进【主线一：LMCache 昇腾 STORE/AIV 与主干对齐】。

【本地环境与参考材料】
- 交接目录：<填写本交接包解压后的路径>
- 目标代码仓：<填写本地 LMCache 主仓路径（注意 #6548 后 MP 核已在 LMCache/csrc/ascend/）>
- 参考文档：00_交接说明.md、docs/01_STORE与AIV_最终结论.md、docs/03_STORE搬运阶段与48核机制说明.md
- 已有原型：patches/02_lmcache_ascend_store_aiv_dynamic_cap.patch、code_and_benchmarks/bench_aiv_staircase_fmt17.py、code_and_benchmarks/store_aiv_staircase_hook_ref.py

【核心目标（保持极简、以跟紧上游主干为第一原则）】
1. 联网检查 LMCache/LMCache@dev 最新状态，核对以下几点是否已满足我们当前模型（<填写你的目标模型与 KV 布局，如 GLM-5.2 format 17 或单平面连续 MLA>）的需求：
   - lmcache/v1/multiprocess/object_group_transfer/{direct_copy,gpu_dma}.py 的格式与块大小门限（32 KiB 地板）；
   - csrc/ascend/mp_mem_kernels.cpp（#6548 迁入主仓后的现状，是否已有人实现 execute_direct_copy_transfer 或 AIV 限核）；
   - #7130（NPU 事件泄漏修复）和 #7278（Store/Retrieve 双流双亲和池）的进展。
2. 决策输出：
   - 情况 A（单平面大页 ≥ 1–2 MiB 模型，如 1024-token MLA）：评估如何顺着上游 direct_copy.py 的接口在 csrc/ascend/ 补充基于 aclrtMemcpyBatchAsync 的 execute_direct_copy_transfer，并把 _DIRECT_COPY_MIN_BLOCK_BYTES 下沉为平台可配值（昇腾需基于 16–18 µs 起手开销设为 ≥ 1–2 MiB，不可沿用 CUDA 的 32 KiB）。
   - 情况 B（当前多平面 format 17 / 小块模型）：不要做 SDMA 直拷；评估是否需要在 csrc/ascend/mp_mem_kernels.cpp 补一个极简、默认关、零字符串开销的后台 STORE AIV 8->16->24 动态阶梯控制器（替代原型里的 std::getenv，加滞回防抖与每卡预分配事件池防止 #7128 泄漏，RETRIEVE 始终保持满核）。

【输出要求】
先不要大改代码：请先给出主干差距核对表（≤ 1 页）和最小改动方案，经我确认后再动手写代码与 CPU 单测。
```

---

## Prompt 3：主线二专用（Mooncake 昇腾 SDMA 慢点分析与 Device Stage + 单融合 AIV 核优化）

```text
请帮我推进【主线二：Mooncake 昇腾数据面优化（解决多段小包 SDMA/HIXL 掉速）】。

【本地环境与参考材料】
- 交接目录：<填写本交接包解压后的路径>
- 目标代码仓：<填写本地 Mooncake 仓路径 和/或 vllm-ascend 仓路径>
- 核心理论与实测依据：docs/02_Mooncake_SDMA与显存暂存AIV理论与实测分析.md、data/m1_mooncake_summary_20261210.json
- 已有基准脚本：code_and_benchmarks/m1_mooncake_sdma_vs_stage_aiv.py、m1_mooncake_peer_sdma_vs_stage.py、run_m1_template.sh

【已验证事实（可直接复用，无需重证）】
1. 根因：昇腾每笔 DMA 传输有 ~16–18 µs 固定起手开销。Mooncake 原生 batch_put_from_multi_buffers / batch_get_into_multi_buffers 传输 GLM-5.2 93-plane 离散布局（128K/16K/32K/256B，均 62.5 KiB）时，16 块产生 1,488 段，原生 PUT 仅 10.6–11.7 GB/s。
2. 借鉴 LMCache 思路（不改对象键、不改线协议）：用“50–100 MiB 双槽显存 stage_buffer + 单个融合 Ascend C AIV Gather/Scatter 核”把每块 93 段收拢为 1 个连续段再发给原生 Mooncake，双向均大幅提速（本机 -24.5% ~ -42.4%，跨进程 HIXL -6.4% ~ -28.0%，叠加前台 AIV 争用后台吞吐 +61%–68% 且前台几乎零抖动），且 Staged 与原生客户端 100% 逐字节互通。
3. 严禁踩坑：切忌用 Python 循环逐层调 PyTorch/ACLNN 算子（93 次 kernel launch 会吃光 GET 收益）。

【请按以下顺序推进】
第 1 步（联网对齐上游最新状态，防止撞车）：
- 检查 kvcache-ai/Mooncake 的以下 PR/RFC 最新进展：
  - RFC #5440 & PR #5439（RealClient 双半区 GPU Staging + 单融合 Gather/Scatter 核，NVLink 已实测 7x–9x 提速）
  - PR #6176（Ascend A3/A5 CPU 热路径、aclrtHostRegisterV2 锁页与相邻连续段合并）
  - PR #5040（HipTransport 小包批拷贝核）
- 检查 vllm-project/vllm-ascend 是否有针对 kv_pool/ascend_store/ 的新 staging PR。

第 2 步（明确落地位置并给出最小设计方案）：
对比以下两条落地路径，帮我做取舍并给出最小改动设计：
- 路线 A（Mooncake 侧，推荐向上游贡献）：直接对齐 #5440/#5439，在 mooncake-store RealClient 新增 Ascend 版 DeviceStaging（双半区 2 MiB 对齐显存暂存区 + 单个支持变长混合宽度的 Ascend C AIV Gather/Scatter 核，默认关闭环境变量控制，支持 ascend 协议，vLLM/SGLang 通用）。
- 路线 B（vllm-ascend 侧，快速业务验证）：在 vllm-ascend 的 kv_pool/ascend_store/（pool_worker.py + mooncake_backend.py + csrc/kernels/）实现默认关开关 VLLM_ASCEND_MOONCAKE_STAGE_AIV（注册在 vllm_ascend/envs.py）+ 双槽 stage_buffer 一次性注册（注意修复 GlobalTE.register_buffer 在 MultiConnector 下的布尔短路）+ 单融合 Ascend C AIV 核。

第 3 步（验证与交付标准）：
- 任何实现都必须满足：① Default-OFF 零回归；② Staged PUT <-> Native GET 双向逐字节一致；③ 支持 128K/16K/32K/256B 及非 32B 对齐混合宽度；④ GET 部分 key 失败时不污染失败块 KV；⑤ 配套 CPU/Mock 单测与 NPU 真机验收脚本（测试后必须自动停服并核验 npu-smi 归零）。

请先完成第 1 步与第 2 步的简洁对比方案，等我选定路线 A 或路线 B 后再开始编码。
```
