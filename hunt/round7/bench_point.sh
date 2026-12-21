#!/bin/bash
# usage: bench_point.sh <label> <envfile> <conc> <requests> [extra serve args...]
# env: MEMFRAC (default auto), MODEL (default Qwen3.5-0.8B HF bf16), PORT (8371), SPLIT (chat)
set -u
LABEL=$1; ENVF=$2; CONC=$3; NREQ=$4; shift 4
source $ENVF; cd /tmp/r7
PORT=${PORT:-8371}; SPLIT=${SPLIT:-chat}
MODEL=${MODEL:-$HOME/.cache/hunt-models/Qwen3.5-0.8B}
OUT=/tmp/r7/bench/results; mkdir -p $OUT
LOG=$OUT/${LABEL}.server.log
VLLM_METAL_USE_PAGED_ATTENTION=1 VLLM_METAL_MEMORY_FRACTION=${MEMFRAC:-auto} \
  vllm serve $MODEL --port $PORT --host 127.0.0.1 --enable-prefix-caching \
  --max-model-len ${MAXLEN:-4096} "$@" > $LOG 2>&1 &
SP=$!
# swap guard: stop this point if swap grows by more than SWAP_GUARD_MB (default 1500)
SW0=$(sysctl -n vm.swapusage | awk '{gsub("M","",$6); print int($6)}')
( while kill -0 $SP 2>/dev/null; do
    SW=$(sysctl -n vm.swapusage | awk '{gsub("M","",$6); print int($6)}')
    if [ $((SW - SW0)) -gt ${SWAP_GUARD_MB:-1500} ]; then echo "SWAP_GUARD tripped: +$((SW - SW0)) MB" >> $LOG; pkill -TERM -P $SP; kill -TERM $SP; pkill -f "benchmark.py --port $PORT"; break; fi
    sleep 2; done ) &
for i in $(seq 1 400); do
  kill -0 $SP 2>/dev/null || { echo "server died"; tail -30 $LOG; exit 1; }
  curl -s localhost:$PORT/v1/models >/dev/null 2>&1 && break; sleep 1; done
python /tmp/r7/dl/SiliconBench/scripts/benchmark.py --port $PORT --framework vllm_metal \
  --concurrency $CONC --requests $NREQ --warmup 3 --split $SPLIT \
  --prompts /tmp/r7/bench/${SPLIT}_prompts.json --output $OUT/${LABEL}.json > $OUT/${LABEL}.client.log 2>&1
python - $OUT/${LABEL}.json <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
for c in d['concurrency_results']:
    print(f"  c={c['concurrency']:>2} out_tps={c['output_throughput_tps']:.1f} itl_avg={c['itl_avg_ms']:.1f}ms ttft_p50={c['ttft_p50_ms']:.0f}ms ok={c['successful']}")
PY
grep -E "SWAP_GUARD|Hybrid shared cache|kv_budget=" $LOG | sed -E 's/.*\] //' | cut -c1-160
pkill -TERM -P $SP 2>/dev/null; kill -TERM $SP 2>/dev/null; wait $SP 2>/dev/null
for i in $(seq 1 30); do lsof -nP -iTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1 || break; sleep 1; done
