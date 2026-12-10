#!/usr/bin/env bash
# Parameterized launcher template for M1 Mooncake Native vs Stage+AIV benchmark on Ascend NPU.
# Always tears down the private mooncake_master and verifies NPU/memory release on EXIT.
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST_IP="${HOST_IP:?Set HOST_IP to the host RoCE/management IP (e.g. 10.0.0.1)}"
IFNAME="${IFNAME:-eth0}"
MOONCAKE_MASTER_BIN="${MOONCAKE_MASTER_BIN:-$(command -v mooncake_master || true)}"
AIV_COPS_DIR="${AIV_COPS_DIR:-}"
OUT_DIR="${OUT_DIR:-./m1_results}"
NUMA_ODD="${NUMA_ODD:-7}"
NUMA_EVEN="${NUMA_EVEN:-4}"
RPC_PORT="${RPC_PORT:-33560}"
HTTP_PORT="${HTTP_PORT:-33561}"
METRICS_PORT="${METRICS_PORT:-33562}"

test -x "${MOONCAKE_MASTER_BIN}" || { echo "Error: set MOONCAKE_MASTER_BIN to mooncake_master binary" >&2; exit 2; }
mkdir -p "${OUT_DIR}"

export HCCL_IF_IP="${HOST_IP}"
export HCCL_SOCKET_IFNAME="${IFNAME}" GLOO_SOCKET_IFNAME="${IFNAME}" TP_SOCKET_IFNAME="${IFNAME}"
export ASCEND_BUFFER_POOL=0:0
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_AUTO_CONNECT=1
export GLOG_v=0

MASTER_PID=""
cleanup() {
  if [ -n "${MASTER_PID}" ]; then
    kill -TERM "${MASTER_PID}" 2>/dev/null || true
    sleep 1
    kill -KILL "${MASTER_PID}" 2>/dev/null || true
  fi
  echo "=== Cleanup verification ==="
  npu-smi info 2>/dev/null | grep -E "No running processes|NPU" || true
  free -h || true
}
trap cleanup EXIT

"${MOONCAKE_MASTER_BIN}" \
  --rpc_address="${HOST_IP}" --rpc_port="${RPC_PORT}" \
  --enable_http_metadata_server=true \
  --http_metadata_server_host="${HOST_IP}" --http_metadata_server_port="${HTTP_PORT}" \
  --enable_metric_reporting=false --metrics_port="${METRICS_PORT}" \
  --enable_ha=false --enable_offload=false \
  --logtostderr=true > "${OUT_DIR}/master.log" 2>&1 &
MASTER_PID=$!

sleep 2

numactl --cpunodebind="${NUMA_ODD}" --membind="${NUMA_ODD}" \
  python3 -B "${SCRIPT_DIR}/m1_mooncake_sdma_vs_stage_aiv.py" \
  --self-ip "${HOST_IP}" \
  --master "${HOST_IP}:${RPC_PORT}" \
  --metadata "http://${HOST_IP}:${HTTP_PORT}/metadata" \
  --device 0 --numa-tag "node${NUMA_ODD}" --global-segment-gb 8 --iters 10 \
  --aiv-cops-dir "${AIV_COPS_DIR}" \
  --out "${OUT_DIR}/m1_local_node${NUMA_ODD}.json"

numactl --cpunodebind="${NUMA_EVEN}" --membind="${NUMA_EVEN}" \
  python3 -B "${SCRIPT_DIR}/m1_mooncake_sdma_vs_stage_aiv.py" \
  --self-ip "${HOST_IP}" \
  --master "${HOST_IP}:${RPC_PORT}" \
  --metadata "http://${HOST_IP}:${HTTP_PORT}/metadata" \
  --device 0 --numa-tag "node${NUMA_EVEN}" --global-segment-gb 4 --iters 10 \
  --aiv-cops-dir "${AIV_COPS_DIR}" \
  --out "${OUT_DIR}/m1_local_node${NUMA_EVEN}.json"

echo "M1_TEMPLATE_RUN_OK"
