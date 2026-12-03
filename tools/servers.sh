#!/bin/bash
# Start / stop pi0.5-LIBERO policy servers.  Usage:
#   tools/servers.sh start <per_gpu> [gpus]     e.g. tools/servers.sh start 4 "0 1"
#   tools/servers.sh stop
#   tools/servers.sh status
# Ports: 8200 + 10*gpu + k.  Only processes started by this script (tagged CVXVLA_SERVER) are touched.
source "$(dirname "$0")/env.sh"
cmd=$1
case $cmd in
start)
  per_gpu=${2:-4}; gpus=${3:-"0 1"}
  frac=$(python3 -c "print(round(0.92/$per_gpu, 3))")
  mkdir -p $PROJ/logs/servers
  for g in $gpus; do
    for k in $(seq 0 $((per_gpu - 1))); do
      port=$((8200 + 10 * g + k))
      CVXVLA_SERVER=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
      XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4" CUDA_VISIBLE_DEVICES=$g XLA_PYTHON_CLIENT_MEM_FRACTION=$frac \
        setsid nohup $PROJ/envs/openpi/bin/python $PROJ/openpi/scripts/serve_policy.py --port $port --env LIBERO \
        > $PROJ/logs/servers/server_$port.log 2>&1 < /dev/null &
      echo "started server on gpu $g port $port"
    done
  done ;;
stop)
  for pid in $(pgrep -f "serve_policy.py --port 82|batched_server.py --port 83"); do
    if tr '\0' '\n' < /proc/$pid/environ 2>/dev/null | grep -q '^CVXVLA_SERVER=1$'; then kill $pid; echo "killed $pid"; fi
  done ;;
batched)
  # one batched server per GPU: ports 8300 + gpu
  max_batch=${2:-16}; gpus=${3:-"0 1"}
  mkdir -p $PROJ/logs/servers
  for g in $gpus; do
    port=$((8300 + g))
    CVXVLA_SERVER=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=$g \
      XLA_PYTHON_CLIENT_MEM_FRACTION=0.8 setsid nohup $PROJ/envs/openpi/bin/python $PROJ/code/tools/batched_server.py \
      --port $port --max_batch $max_batch > $PROJ/logs/servers/batched_$port.log 2>&1 < /dev/null &
    echo "started batched server on gpu $g port $port"
  done ;;
status)
  for f in $PROJ/logs/servers/*.log; do
    printf "%s: " $(basename $f); grep -q "listening" $f && echo ready || echo "not ready"
  done ;;
esac
