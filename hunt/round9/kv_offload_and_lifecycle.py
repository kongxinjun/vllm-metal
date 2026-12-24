"""Face 3: KV Offload isolation (#1655/#1635) & MetalConfig singleton/lifecycle state machine (#1656)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    VENV_PYTHON,
    check_swap_guard,
    get_swap_used_gb,
    make_tiny_qwen3,
    run_isolated_subprocess,
    write_jsonl,
)

RESULTS_PATH = Path("/tmp/r9/face3_results.jsonl")
TINY_MODEL = Path("/tmp/r9/tiny_qwen3_padded")


def _run_py(code: str, *, env: dict[str, str] | None = None, timeout: int = 180) -> dict[str, Any]:
    e = {"VLLM_ENABLE_V1_MULTIPROCESSING": "0"}
    if env:
        e.update(env)
    return run_isolated_subprocess([VENV_PYTHON, "-c", code], env=e, timeout=timeout)


def _record(name: str, res: dict[str, Any], extra: dict[str, Any] | None = None) -> None:
    rec = {
        "face": 3,
        "case": name,
        "returncode": res["returncode"],
        "timed_out": res["timed_out"],
        "elapsed_s": res["elapsed_s"],
        "stdout_tail": res["stdout"][-1500:],
        "stderr_tail": res["stderr"][-1500:],
    }
    if extra:
        rec.update(extra)
    write_jsonl(RESULTS_PATH, rec)
    status = "OK" if res["returncode"] == 0 and not res["timed_out"] else f"FAIL(rc={res['returncode']},to={res['timed_out']})"
    print(f"[Face3] {name}: {status} ({res['elapsed_s']}s)")
    if status != "OK":
        print("  STDOUT:", res["stdout"][-400:].replace("\n", " | "))
        print("  STDERR:", res["stderr"][-400:].replace("\n", " | "))


def run_kv_offload_namespace_probes() -> None:
    """Probe _weights_namespace (#1655) and fs_tier isolation edge cases."""
    code = """
import json, os, shutil, tempfile, time
from pathlib import Path
from vllm_metal.v1.kv_offload.fs_tier import _weights_namespace, layout_signature
from vllm_metal.config import MetalConfig, set_config, reset_config

results = {}
with tempfile.TemporaryDirectory(prefix="r9_kvo_") as td:
    root = Path(td)

    # 1. Symlink directory pointing to same safetensors
    d1 = root / "m1"
    d1.mkdir()
    (d1 / "model.safetensors").write_bytes(b"A" * 64)
    d1_sym = root / "m1_symlink"
    os.symlink(d1, d1_sym)
    ns1 = _weights_namespace(None, str(d1))
    ns_sym = _weights_namespace(None, str(d1_sym))
    results["symlink_same_ns"] = {"ns1": ns1, "ns_sym": ns_sym, "same": ns1 == ns_sym}

    # 2. Same path, weights overwritten in place with same size
    time.sleep(0.02)
    (d1 / "model.safetensors").write_bytes(b"B" * 64)
    ns1_mod = _weights_namespace(None, str(d1))
    results["in_place_overwrite_diff_ns"] = {"changed": ns1 != ns1_mod}

    # 3. Empty directory / non-safetensors (.bin only) / shards in subdirectory!
    d_empty1 = root / "empty1"
    d_empty1.mkdir()
    (d_empty1 / "pytorch_model.bin").write_bytes(b"X" * 64)
    d_empty2 = root / "empty2"
    d_empty2.mkdir()
    (d_empty2 / "pytorch_model.bin").write_bytes(b"Y" * 128)
    ns_e1 = _weights_namespace(None, str(d_empty1))
    ns_e2 = _weights_namespace(None, str(d_empty2))
    results["no_safetensors_collision"] = {
        "ns1": ns_e1,
        "ns2": ns_e2,
        "COLLIDED": ns_e1 == ns_e2,
    }

    # 4. Broken symlink inside checkpoint dir matching *.safetensors
    d_broken = root / "broken"
    d_broken.mkdir()
    os.symlink(root / "nonexistent.safetensors", d_broken / "dangling.safetensors")
    try:
        ns_b = _weights_namespace(None, str(d_broken))
        results["broken_symlink"] = {"status": "ok", "ns": ns_b}
    except Exception as e:
        results["broken_symlink"] = {"status": "error", "type": type(e).__name__, "msg": str(e)[:200]}

    # 5. Subdirectory shards referenced by model.safetensors.index.json
    d_sub1 = root / "sub1"
    (d_sub1 / "shards").mkdir(parents=True)
    (d_sub1 / "shards" / "s1.safetensors").write_bytes(b"1" * 64)
    d_sub2 = root / "sub2"
    (d_sub2 / "shards").mkdir(parents=True)
    (d_sub2 / "shards" / "s1.safetensors").write_bytes(b"2" * 128)
    ns_sub1 = _weights_namespace(None, str(d_sub1))
    ns_sub2 = _weights_namespace(None, str(d_sub2))
    results["subdir_shards_collision"] = {"COLLIDED": ns_sub1 == ns_sub2}

    # 6. checkpoint_dir=None with gguf_weights_path=None
    try:
        _weights_namespace(None, None)
        results["both_none"] = {"status": "ok"}
    except Exception as e:
        results["both_none"] = {"status": "error", "type": type(e).__name__}

    # 7. Check layout_signature with TurboQuant on/off
    reset_config()
    sig_off = layout_signature()
    set_config(MetalConfig(mlx_device="gpu", turboquant=True, k_quant="q4_0", v_quant="q3_0"))
    sig_on = layout_signature()
    reset_config()
    results["layout_sig"] = {"off": sig_off, "on": sig_on}

print("KVO_NS_RESULTS:" + json.dumps(results))
"""
    _record("kv_offload_namespace_probes", _run_py(code))


def run_kv_offload_e2e_isolation() -> None:
    """Real E2E KV offload test: corrupt block file, different weights, different kv_cache_dtype/dtype."""
    code = f"""
import json, os, shutil, tempfile, glob
from pathlib import Path
from vllm import LLM, SamplingParams

results = {{}}
with tempfile.TemporaryDirectory(prefix="r9_kvo_e2e_") as td:
    store_root = os.path.join(td, "kv_store")
    prompt = "The quick brown fox jumps over the lazy dog. " * 12

    kv_cfg = {{
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {{
            "spec_name": "MetalOffloadingSpec",
            "spec_module_path": "vllm_metal.v1.kv_offload.spec",
            "num_cpu_blocks": 64,
            "tiers": [
                {{
                    "tier_type": "vllm_metal.v1.kv_offload.fs_tier.MetalFileSystemTierManager",
                    "root_dir": store_root,
                    "max_size_gib": 0.5,
                }}
            ],
        }},
    }}

    # Run 1: populate disk KV store
    try:
        llm1 = LLM(
            model="{TINY_MODEL}",
            max_model_len=256,
            kv_cache_memory_bytes=64 * 1024 * 1024,
            enforce_eager=True,
            enable_prefix_caching=True,
            kv_transfer_config=kv_cfg,
        )
        out1 = llm1.generate([prompt], SamplingParams(temperature=0.0, max_tokens=8))[0]
        toks1 = list(out1.outputs[0].token_ids)
        del llm1
        bin_files = list(Path(store_root).rglob("*.bin"))
        results["run1_populate"] = {{"status": "ok", "tokens": toks1, "num_bin_files": len(bin_files)}}
    except Exception as e:
        results["run1_populate"] = {{"status": "error", "type": type(e).__name__, "msg": str(e)[:400]}}
        print("KVO_E2E_RESULTS:" + json.dumps(results))
        raise SystemExit(0)

    # Run 2: corrupt one .bin file (truncate to half size) and restart!
    if bin_files:
        target = bin_files[0]
        orig_sz = target.stat().st_size
        target.write_bytes(target.read_bytes()[: max(1, orig_sz // 2)])
        try:
            llm2 = LLM(
                model="{TINY_MODEL}",
                max_model_len=256,
                kv_cache_memory_bytes=64 * 1024 * 1024,
                enforce_eager=True,
                enable_prefix_caching=True,
                kv_transfer_config=kv_cfg,
            )
            out2 = llm2.generate([prompt], SamplingParams(temperature=0.0, max_tokens=8))[0]
            toks2 = list(out2.outputs[0].token_ids)
            del llm2
            results["run2_truncated_bin"] = {{"status": "ok", "tokens": toks2, "matches_run1": toks2 == toks1}}
        except Exception as e:
            results["run2_truncated_bin"] = {{"status": "error", "type": type(e).__name__, "msg": str(e)[:400]}}

    # Run 3: corrupt one .bin file with random garbage of SAME size (no checksum?)
    bin_files2 = list(Path(store_root).rglob("*.bin"))
    if bin_files2:
        target = bin_files2[0]
        orig_sz = target.stat().st_size
        target.write_bytes(b"\\x7f\\xff" * (orig_sz // 2))  # NaN-like bf16/fp16 pattern
        try:
            llm3 = LLM(
                model="{TINY_MODEL}",
                max_model_len=256,
                kv_cache_memory_bytes=64 * 1024 * 1024,
                enforce_eager=True,
                enable_prefix_caching=True,
                kv_transfer_config=kv_cfg,
            )
            out3 = llm3.generate([prompt], SamplingParams(temperature=0.0, max_tokens=8))[0]
            toks3 = list(out3.outputs[0].token_ids)
            del llm3
            results["run3_same_size_corrupt"] = {{"status": "ok", "tokens": toks3, "matches_run1": toks3 == toks1}}
        except Exception as e:
            results["run3_same_size_corrupt"] = {{"status": "error", "type": type(e).__name__, "msg": str(e)[:400]}}

print("KVO_E2E_RESULTS:" + json.dumps(results))
"""
    _record("kv_offload_e2e_isolation", _run_py(code, timeout=240))


def run_singleton_sticky_state_audit() -> None:
    """Audit MetalConfig and module-level caches for sticky state (#1656 sibling variants)."""
    code = """
import json, os
from vllm_metal import config as mc
from vllm_metal import envs

results = {}

# 1. Does changing VLLM_METAL_MULTIMODAL_MODE or VLLM_MLX_DEVICE after first get_config() take effect?
mc.reset_config()
os.environ["VLLM_METAL_MULTIMODAL_MODE"] = "auto"
c1 = mc.get_config()
os.environ["VLLM_METAL_MULTIMODAL_MODE"] = "text-only"
c2 = mc.get_config()
results["env_change_after_get_config"] = {
    "c1_mm": c1.multimodal_mode,
    "c2_mm": c2.multimodal_mode,
    "sticky": c2.multimodal_mode == "auto",
}

# 2. Two sequential check_and_update_config calls: first with turboquant=True, second with turboquant=False
# and vice versa: failed turboquant config should NOT pollute singleton
mc.reset_config()
try:
    c_base = mc.get_config()
    c_tq = c_base.with_turboquant({"turboquant": True, "k_quant": "q4_0", "v_quant": "q3_0"})
    mc.set_config(c_tq)
    c_off = mc.get_config().with_turboquant({})
    results["tq_reset_via_with_turboquant"] = {
        "tq_on": c_tq.turboquant,
        "tq_off": c_off.turboquant,
        "k_quant_off": c_off.k_quant,
        "v_quant_off": c_off.v_quant,
    }
except Exception as e:
    results["tq_reset_via_with_turboquant"] = {"error": str(e)}

# 3. Check if invalid turboquant type (e.g. "true" string or 1 int) is rejected
for bad in [{"turboquant": "true"}, {"turboquant": 1}, {"k_quant": "q4_0"}, {"turboquant": True, "k_quant": "bogus"}]:
    try:
        mc.get_config().with_turboquant(bad)
        results[f"bad_tq_{bad}"] = "ACCEPTED"
    except Exception as e:
        results[f"bad_tq_{bad}"] = f"REJECTED:{type(e).__name__}"

# 4. Check moe_expert_cache_bytes edge cases: NaN, inf, -0.0, huge float
for val in [float("nan"), float("inf"), float("-inf"), -1.0, 0, True]:
    try:
        b = mc.moe_expert_cache_bytes({"moe_expert_offload": {"cache_gb": val}})
        results[f"moe_cache_{val}"] = f"ACCEPTED:{b}"
    except Exception as e:
        results[f"moe_cache_{val}"] = f"REJECTED:{type(e).__name__}:{str(e)[:80]}"

print("SINGLETON_AUDIT:" + json.dumps(results))
"""
    _record("singleton_sticky_state_audit", _run_py(code))


def main() -> None:
    baseline_swap = get_swap_used_gb()
    make_tiny_qwen3(TINY_MODEL, vocab_size=151936)
    run_kv_offload_namespace_probes()
    check_swap_guard(baseline_swap)
    run_kv_offload_e2e_isolation()
    check_swap_guard(baseline_swap)
    run_singleton_sticky_state_audit()
    check_swap_guard(baseline_swap)
    print(f"Face 3 complete. Results written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
