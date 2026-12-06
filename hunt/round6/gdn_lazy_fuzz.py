# SPDX-License-Identifier: Apache-2.0
"""Stateful fuzz of the lazy GDN kernels and their deferred state updates.

Drives ``GDNLazyKernels`` (conv1d+SiLU decode/prefill, gated-delta recurrent
decode/prefill incl. the packed Dk=128 prefill) over a multi-step schedule on
one ``PagedStateCache``: requests join and leave, slot order changes between
steps, decode and ragged prefill steps alternate, and between steps the
cache's flush paths run (``apply_pending_states`` on a subset, ``zero_slots``
for a fresh request, ``copy_slots`` as align-mode checkpoints do). A float64
reference keeps every slot's conv window and recurrent state.

After every step the outputs are compared; at the end all pending updates
are flushed and every pool slot is compared (untouched slots must keep their
sentinel).

    python hunt/round6/gdn_lazy_fuzz.py --cases 200
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vllm_metal.attention.caches.state_cache import PagedStateCache  # noqa: E402
from vllm_metal.attention.impls.gdn_lazy import (  # noqa: E402
    GDNLazyKernels,
    GDNRecurrentDecodeRequest,
    GDNRecurrentPrefillRequest,
)

DT = {"f32": mx.float32, "bf16": mx.bfloat16, "f16": mx.float16}
TOL = {"f32": 3e-3, "bf16": 8e-2, "f16": 3e-2}


class Pools(list):
    def gather_rows(self, layer, ids):
        return self[layer][ids]


def silu(x):
    return x / (1 + np.exp(-x))


def run_case(rng: random.Random, kernels: GDNLazyKernels) -> str | None:
    name = rng.choice(list(DT))
    dt = DT[name]
    hk = rng.choice([1, 2, 4])
    hv = hk * rng.choice([1, 2, 3])
    dk = rng.choice([32, 64, 128, 128])
    dv = rng.choice([32, 64, 128])
    ksz = 4
    conv_dim = 2 * hk * dk + hv * dv
    slots_total = 8
    g = np.random.default_rng(rng.randrange(1 << 30))
    cast = lambda a: mx.array(np.asarray(a, np.float32)).astype(dt)  # noqa: E731
    back = lambda a: np.array(a.astype(mx.float32)).astype(np.float64)  # noqa: E731

    conv0 = g.standard_normal((slots_total, ksz - 1, conv_dim)) * 0.5
    rec0 = g.standard_normal((slots_total, hv, dv, dk)) * 0.1
    conv_pool, rec_pool = cast(conv0), cast(rec0)
    ref_conv, ref_rec = back(conv_pool), back(rec_pool)
    cache = PagedStateCache([Pools([conv_pool]), Pools([rec_pool])])
    weight = cast(g.standard_normal((conv_dim, ksz, 1)) * 0.5)
    w = back(weight)[:, :, 0]
    inner = SimpleNamespace(conv_kernel_size=ksz, conv1d=SimpleNamespace(weight=weight))
    touched: set[int] = set()

    active: list[int] = []
    for step in range(rng.randint(3, 10)):
        # Requests leave / join; a joining request gets a zeroed slot.
        if active and rng.random() < 0.3:
            active.remove(rng.choice(active))
        free = [s for s in range(slots_total) if s not in active]
        if free and (not active or rng.random() < 0.4):
            s = rng.choice(free)
            cache.zero_slots([s], [0])
            ref_conv[s] = 0
            ref_rec[s] = 0
            active.append(s)
            touched.add(s)
        order = active[:] if rng.random() < 0.6 else rng.sample(active, len(active))
        decode = rng.random() < 0.6
        lens = [1] * len(order) if decode else [rng.choice([1, 2, 5, 17, 64]) for _ in order]
        if not decode and sum(lens) == len(order):
            lens[0] = 3
        T = sum(lens)
        cu = [0] + [int(c) for c in np.cumsum(lens)]
        x = cast(g.standard_normal((1, T, conv_dim)))
        xv = back(x)[0]
        if decode:
            out = kernels.try_conv_decode(x, inner, cache, 0, order)
        else:
            out = kernels.try_conv_prefill(x, inner, cache, 0, order, cu)
        if out is None:
            return f"conv {'decode' if decode else 'prefill'} declined"
        got = back(out)[0]
        for r, s in enumerate(order):
            seq = np.concatenate([ref_conv[s], xv[cu[r]:cu[r + 1]]])
            for t in range(lens[r]):
                exp = silu((seq[t:t + ksz] * w.T).sum(0))
                err = np.abs(got[cu[r] + t] - exp).max()
                if err > TOL[name] * (1 + np.abs(exp).max()):
                    return (f"{name} hk={hk} hv={hv} dk={dk} dv={dv} step {step} conv "
                            f"{'decode' if decode else 'prefill'} slot {s} t={t} err {err:.3g}")
            ref_conv[s] = seq[-(ksz - 1):]
        # Recurrent step on fresh q/k/v/g/beta.
        q = g.standard_normal((T, hk, dk)) / np.sqrt(dk)
        k = g.standard_normal((T, hk, dk))
        k /= np.linalg.norm(k, axis=-1, keepdims=True)
        v = g.standard_normal((T, hv, dv))
        gg = np.exp(-np.abs(g.standard_normal((T, hv))) * 0.3)
        beta = 1 / (1 + np.exp(-g.standard_normal((T, hv))))
        qm, km, vm, bm = cast(q[None]), cast(k[None]), cast(v[None]), cast(beta[None])
        gm = mx.array(gg[None].astype(np.float32))
        q, k, v, beta = back(qm)[0], back(km)[0], back(vm)[0], back(bm)[0]
        common = dict(q=qm, k=km, v=vm, g=gm, beta=bm, state_cache=cache, cache_idx=0,
                      slot_ids=order, output_dtype=dt)
        if decode:
            y = kernels.try_recurrent_decode(GDNRecurrentDecodeRequest(**common))
        else:
            y = kernels.try_recurrent_prefill(GDNRecurrentPrefillRequest(
                **common, cu_seqlens=cu, defer_state_scatter=rng.random() < 0.5))
        if y is None:
            return f"recurrent {'decode' if decode else 'prefill'} declined dk={dk}"
        yv = back(y).reshape(T, hv, dv)
        for r, s in enumerate(order):
            for h in range(hv):
                S = ref_rec[s, h]
                kh = h // (hv // hk)
                for t in range(cu[r], cu[r + 1]):
                    S = S * gg[t, h]
                    delta = (v[t, h] - S @ k[t, kh]) * beta[t, h]
                    S = S + np.outer(delta, k[t, kh])
                    exp = S @ q[t, kh]
                    err = np.abs(yv[t, h] - exp).max()
                    if err > TOL[name] * (1 + np.abs(exp).max()):
                        return (f"{name} hk={hk} hv={hv} dk={dk} dv={dv} step {step} recurrent "
                                f"{'decode' if decode else 'prefill'} slot {s} head {h} t={t - cu[r]} "
                                f"err {err:.3g}")
                ref_rec[s, h] = S
        # Between steps: flush paths the runtime takes.
        roll = rng.random()
        if roll < 0.2:
            cache.apply_pending_states(rng.sample(range(slots_total), 2))
        elif roll < 0.3 and active:
            src, dst = rng.choice(active), rng.choice([s for s in range(slots_total)])
            if src != dst and dst not in active:
                cache.copy_slots([src], [dst], [0])
                ref_conv[dst], ref_rec[dst] = ref_conv[src].copy(), ref_rec[src].copy()
                touched.add(dst)
        mx.eval(*cache.updated_state_arrays())
    cache.apply_pending_states()
    pc, pr = back(cache.conv_states[0]), back(cache.recurrent_states[0])
    for s in range(slots_total):
        ec = np.abs(pc[s] - ref_conv[s]).max()
        er = np.abs(pr[s] - ref_rec[s]).max()
        if ec > TOL[name] * (1 + np.abs(ref_conv[s]).max()) or er > TOL[name] * (1 + np.abs(ref_rec[s]).max()):
            return (f"{name} hk={hk} hv={hv} dk={dk} dv={dv} final pool slot {s} "
                    f"(touched={s in touched}) conv err {ec:.3g} rec err {er:.3g}")
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    kernels = GDNLazyKernels(enabled=True)
    fails = 0
    for i in range(args.cases):
        err = run_case(random.Random(args.seed * 1000003 + i), kernels)
        if err:
            fails += 1
            print(f"[{i}] FAIL {err}", flush=True)
    print(f"gdn lazy: {args.cases} cases, {fails} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
