import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
d = [abs(x - y) for x, y in zip(a["tf"], b["tf"])]
fd = next((i for i, (x, y) in enumerate(zip(a["greedy"], b["greedy"])) if x != y), None)
print(f"mean|dlp|={sum(d)/len(d):.4f} max={max(d):.3f} n={len(d)} greedy_same={a['greedy']==b['greedy']} first_div={fd}")
