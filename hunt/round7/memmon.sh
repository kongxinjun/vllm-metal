#!/bin/bash
# memmon.sh <outfile>: 1 Hz wired/compressed/free GB + swap used
while true; do
  vm_stat | awk -v t=$(date +%s) '/page size/{ps=$8} /Pages wired/{w=$4} /Pages free/{f=$3} /occupied by compressor/{c=$5} END{printf "%s wired=%.1f free=%.1f compr=%.1f", t, w*ps/1e9, f*ps/1e9, c*ps/1e9}'
  sysctl -n vm.swapusage | awk '{printf " swap_used=%s\n",$6}'
  sleep 1
done >> $1
