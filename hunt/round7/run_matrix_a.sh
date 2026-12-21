#!/bin/bash
# #1520 matrix: configs x reps, one server per concurrency level (as the 12/07 run), configs interleaved per rep.
# config: label:envfile:memfrac
CONFIGS=${CONFIGS:-"a0821_f05:/tmp/r7/env0821.sh:0.5 c576_auto:/tmp/r7/env034.sh:auto main_auto:/tmp/r7/env035.sh:auto c576_f05:/tmp/r7/env034.sh:0.5 main_f05:/tmp/r7/env035.sh:0.5"}
REPS=${REPS:-3}; SPLIT=${SPLIT:-chat}; LEVELS=${LEVELS:-"1 8 16"}; NREQ=${NREQ:-100}
for r in $(seq 1 $REPS); do
  for cfg in $CONFIGS; do
    IFS=: read lab envf frac <<< "$cfg"
    for c in $LEVELS; do
      until [ "$(sysctl -n vm.loadavg | awk '{print int($2)}')" -lt ${LOADMAX:-8} ]; do sleep 20; done
      echo "$(date +%T) rep$r $lab c=$c load_before=$(sysctl -n vm.loadavg | awk '{print $2}')"
      SPLIT=$SPLIT MEMFRAC=auto /tmp/r7/hunt/bench_point.sh ${SPLIT}_${lab}_r${r}_c${c} $envf $c $NREQ --gpu-memory-utilization $frac 2>&1 | grep -E "c=|died|SWAP|Hybrid|kv_budget"
      echo "  load_after=$(sysctl -n vm.loadavg | awk '{print $2}')"
      sleep ${COOLDOWN:-10}
    done
  done
done
echo DONE
