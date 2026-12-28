"""P0-1: vLLM 0.36.0 contract drift & MRv2 kernel override audit (#1727)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hunt.round10.common_r10 import (
    R10_TMP_ROOT,
    check_swap_guard,
    get_swap_used_gb,
    run_py_snippet,
    write_jsonl,
)

OUT_JSONL = R10_TMP_ROOT / "logs" / "p0_1_v036_contract_diff.jsonl"


def _record(name: str, res: dict[str, Any], extra: dict[str, Any] | None = None) -> None:
    rec = {
        "case": name,
        "rc": res["returncode"],
        "timed_out": res["timed_out"],
        "elapsed_s": res["elapsed_s"],
        "stdout_tail": res["stdout"][-2000:],
        "stderr_tail": res["stderr"][-2000:],
    }
    if extra:
        rec.update(extra)
    write_jsonl(OUT_JSONL, rec)
    print(f"[P0-1] {name}: rc={res['returncode']} elapsed={res['elapsed_s']}s")


def run_surface_diff() -> dict[str, Any]:
    code = """
import json
from pathlib import Path
from hunt.round10.surface_diff_v036 import enumerate_current_surface, load_v035_baseline, diff_surfaces
out_dir = Path('/tmp/r10/surface')
out_dir.mkdir(parents=True, exist_ok=True)
cur = enumerate_current_surface()
(out_dir / 'surface_v036.json').write_text(json.dumps(cur, indent=2))
old = load_v035_baseline()
if old is not None:
    d = diff_surfaces(old, cur)
    (out_dir / 'surface_diff_035_to_036.json').write_text(json.dumps(d, indent=2))
    print(json.dumps(d, indent=2))
else:
    print(json.dumps({"error": "no_v035_baseline"}))
"""
    res = run_py_snippet(code, timeout=120)
    _record("surface_diff_035_to_036", res)
    diff_path = R10_TMP_ROOT / "surface" / "surface_diff_035_to_036.json"
    if diff_path.exists():
        return json.loads(diff_path.read_text())
    return {}


def run_new_sampling_and_pooling_param_probes(diff: dict[str, Any]) -> None:
    added_sp = diff.get("sampling_params", {}).get("added", [])
    added_pp = diff.get("pooling_params", {}).get("added", [])
    added_ea = diff.get("engine_args", {}).get("added", [])
    print(f"[P0-1] Added SamplingParams: {added_sp}")
    print(f"[P0-1] Added PoolingParams: {added_pp}")
    print(f"[P0-1] Added EngineArgs: {added_ea}")

    code = f"""
import json, inspect
from vllm import SamplingParams, PoolingParams
from vllm_metal.platform import MetalPlatform
import vllm_metal.envs as envs

added_sp = {added_sp!r}
added_pp = {added_pp!r}
added_ea = {added_ea!r}

sp_defaults = {{}}
sp = SamplingParams()
for name in added_sp:
    sp_defaults[name] = repr(getattr(sp, name, '<MISSING>'))

pp_defaults = {{}}
pp = PoolingParams()
for name in added_pp:
    pp_defaults[name] = repr(getattr(pp, name, '<MISSING>'))

# Inspect validate_request and platform.py references to new params
src_platform = inspect.getsource(MetalPlatform)
referenced_sp = [n for n in added_sp if n in src_platform]
referenced_pp = [n for n in added_pp if n in src_platform]
referenced_ea = [n for n in added_ea if n in src_platform]

print(json.dumps({{
    "sp_defaults": sp_defaults,
    "pp_defaults": pp_defaults,
    "referenced_in_platform": {{
        "sampling_params": referenced_sp,
        "pooling_params": referenced_pp,
        "engine_args": referenced_ea,
    }},
}}, indent=2))
"""
    res = run_py_snippet(code, timeout=120)
    _record("v036_new_param_introspection", res)


def run_mrv2_triton_override_audit() -> None:
    """Check all MRv2 GPU worker Triton kernels vs MPS overrides in bindings.py."""
    code = """
import json, inspect
from pathlib import Path
from vllm_metal.pytorch_backend import bindings

surface = json.loads(Path('/tmp/r10/surface/surface_v036.json').read_text())
kernels = surface.get('mrv2_triton_kernels', [])
bindings_src = inspect.getsource(bindings)
unregistered = []
for k in kernels:
    short = k.split('.')[-1]
    if short not in bindings_src:
        unregistered.append(k)
print(json.dumps({
    "total_mrv2_triton_kernels": len(kernels),
    "not_mentioned_in_bindings": unregistered,
}, indent=2))
"""
    res = run_py_snippet(code, timeout=120)
    _record("mrv2_triton_override_audit", res)


def main() -> None:
    baseline = get_swap_used_gb()
    diff = run_surface_diff()
    check_swap_guard(baseline)
    run_new_sampling_and_pooling_param_probes(diff)
    check_swap_guard(baseline)
    run_mrv2_triton_override_audit()
    check_swap_guard(baseline)


if __name__ == "__main__":
    main()
