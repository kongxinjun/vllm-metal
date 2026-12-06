"""Collect greedy completions (token ids + top-5 logprobs) from a running server
and diff two collections, ignoring divergences at near-ties.

  python greedy_diff.py collect --port 8321 --model M --out a.json [--concurrency 8]
  python greedy_diff.py diff a.json b.json [--tie 0.15]

Prompts: shared long prefixes with different suffixes (prefix-cache hits),
plus a few long standalone prompts (chunked prefill / preemption pressure).
"""

import argparse
import concurrent.futures as cf
import json
import random
import urllib.request

WORDS = (
    "river mountain quantum ledger violet harbor engine silver protocol garden "
    "matrix lantern copper signal orbit canyon falcon meadow cipher tundra "
    "beacon thunder crystal shadow prairie vertex marble ember glacier"
).split()


def make_prompts(seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    prefixes = [
        " ".join(rng.choice(WORDS) for _ in range(n)) for n in (300, 700, 1500)
    ]
    prompts = []
    for p in prefixes:
        for q in ("Summarize the list above in one sentence.",
                  "Count how many times 'river' appears above.",
                  "Write a short poem using the last five words above."):
            prompts.append(p + "\n\n" + q)
    for n in (40, 900, 2500):
        prompts.append(
            "Continue this sequence: " + " ".join(rng.choice(WORDS) for _ in range(n))
        )
    return prompts


def complete(port: int, model: str, prompt: str, max_tokens: int) -> dict:
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "logprobs": 5,
        "return_tokens_as_token_ids": True,
    }
    req = urllib.request.Request(
        f"http://localhost:{port}/v1/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.load(r)
    lp = out["choices"][0]["logprobs"]
    return {
        "text": out["choices"][0]["text"],
        "tokens": lp["tokens"],
        "top": lp["top_logprobs"],
    }


def collect(args) -> None:
    prompts = make_prompts(args.seed)
    if args.concurrency == 1:
        res = [complete(args.port, args.model, p, args.max_tokens) for p in prompts]
    else:
        with cf.ThreadPoolExecutor(args.concurrency) as ex:
            res = list(
                ex.map(lambda p: complete(args.port, args.model, p, args.max_tokens), prompts)
            )
    json.dump(res, open(args.out, "w"))
    print(f"wrote {len(res)} results to {args.out}")


def diff(args) -> None:
    a, b = json.load(open(args.a)), json.load(open(args.b))
    bad = 0
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        n = next(
            (k for k, (s, t) in enumerate(zip(x["tokens"], y["tokens"])) if s != t),
            None,
        )
        if n is None:
            print(f"[{i}] EXACT ({len(x['tokens'])} tokens)")
            continue
        top = sorted(x["top"][n].values(), reverse=True)
        gap = top[0] - top[1] if len(top) > 1 else float("inf")
        # Same-position logprob of the chosen token in both runs.
        dlp = abs(x["top"][n].get(x["tokens"][n], 0) - y["top"][n].get(x["tokens"][n], 0))
        mutual = x["tokens"][n] in y["top"][n] and y["tokens"][n] in x["top"][n]
        verdict = "TIE" if gap < args.tie and mutual else "FAIL"
        bad += verdict == "FAIL"
        print(
            f"[{i}] {verdict} first diff at {n}: {x['tokens'][n]!r} vs {y['tokens'][n]!r}"
            f" top1-top2 gap={gap:.3f} |dlogprob|={dlp:.3f} mutual_top5={mutual}"
        )
    print("FAILS:", bad)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--port", type=int, required=True)
    c.add_argument("--model", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--max-tokens", type=int, default=48)
    c.add_argument("--concurrency", type=int, default=1)
    c.add_argument("--seed", type=int, default=0)
    d = sub.add_parser("diff")
    d.add_argument("a")
    d.add_argument("b")
    d.add_argument("--tie", type=float, default=0.15)
    args = ap.parse_args()
    collect(args) if args.cmd == "collect" else diff(args)


if __name__ == "__main__":
    main()
