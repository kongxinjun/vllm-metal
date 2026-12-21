import json, glob, statistics as st, re, sys, collections
rows = collections.defaultdict(list)
for f in glob.glob('/tmp/r7/bench/results/chat_*_r*_c*.json'):
    m = re.search(r'chat_(.+)_r(\d+)_c(\d+)\.json', f)
    d = json.load(open(f))
    for c in d['concurrency_results']:
        if c['successful'] == 0: continue
        rows[(m.group(1), int(m.group(3)))].append((c['output_throughput_tps'], c['itl_avg_ms'], c['ttft_p50_ms']))
print("| 配置 | 并发 | 次数 | 输出 tok/s 均值 ± 标准差 | 变异系数 | ITL 均值 ms | TTFT p50 ms |")
print("|---|---|---|---|---|---|---|")
for (cfg, c) in sorted(rows, key=lambda k: (k[1], k[0])):
    v = rows[(cfg, c)]; t = [x[0] for x in v]
    sd = st.stdev(t) if len(t) > 1 else 0
    print(f"| {cfg} | {c} | {len(t)} | {st.mean(t):.1f} ± {sd:.1f} | {100*sd/st.mean(t):.1f}% | {st.mean(x[1] for x in v):.1f} | {st.mean(x[2] for x in v):.0f} |")
