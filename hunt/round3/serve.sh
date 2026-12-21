#!/bin/zsh
# usage: serve.sh <port> <logfile> <vllm serve args...>
# Starts vllm serve in the background with the round-3 env, waits for /health.
port=$1; log=$2; shift 2
V=/Users/zwx/LearnSpace/vllm-metal/.venv-vllm-metal
export DEVELOPER_DIR=/Applications/Xcode-26.3.app/Contents/Developer
export PYTORCH_ENABLE_MPS_FALLBACK=0
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-lo0}
export PYTHONPATH=${WT:-/Users/zwx/orca/workspaces/vllm-metal/vllm-metal-round3}
nohup $V/bin/vllm serve "$@" --port $port > $log 2>&1 &
echo $! > $log.pid
for i in {1..600}; do
  curl -sf localhost:$port/health >/dev/null && { echo "up after ${i}s pid $(cat $log.pid)"; exit 0; }
  kill -0 $(cat $log.pid) 2>/dev/null || { echo "server died"; tail -30 $log; exit 1; }
  sleep 1
done
echo timeout; exit 1
