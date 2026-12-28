"""P1-2: KV Offload v0.36.0 partial-load (#1727) & longrope_short namespace (#1710)."""

from __future__ import annotations

from typing import Any

from hunt.round10.common_r10 import (
    R10_TMP_ROOT,
    check_swap_guard,
    get_swap_used_gb,
    run_py_snippet,
    write_jsonl,
)

OUT_JSONL = R10_TMP_ROOT / "logs" / "p1_2_kv_offload_v036.jsonl"


def _record(name: str, res: dict[str, Any]) -> None:
    write_jsonl(
        OUT_JSONL,
        {
            "case": name,
            "rc": res["returncode"],
            "timed_out": res["timed_out"],
            "elapsed_s": res["elapsed_s"],
            "stdout_tail": res["stdout"][-2500:],
            "stderr_tail": res["stderr"][-2500:],
        },
    )
    print(f"[P1-2] {name}: rc={res['returncode']} elapsed={res['elapsed_s']}s")


def run_kv_offload_v036_probes() -> None:
    """Test 0.36.0 requested_keys/successful_keys partial-load & longrope_short namespace isolation."""
    code = """
import json, tempfile
from pathlib import Path
from hunt.round10.common_r10 import make_tiny_longrope_phi3
from vllm import LLM, SamplingParams

results = {}
with tempfile.TemporaryDirectory(prefix="r10_kv_") as tmp:
    ckpt = make_tiny_longrope_phi3(Path(tmp) / "phi3_lr", original_max_position_embeddings=512, max_position_embeddings=2048)
    disk_dir = Path(tmp) / "disk_kv"
    disk_dir.mkdir()
    extra = {
        "offloading_backend": "metal",
        "secondary_tiers": [
            {"tier_type": "disk", "root_dir": str(disk_dir), "max_size_gib": 0.25}
        ],
    }
    kv_cfg = {"kv_connector": "OffloadingConnector", "kv_role": "kv_both", "kv_connector_extra_config": extra}
    prompt = "The quick brown fox jumps over the lazy dog. " * 6
    sp = SamplingParams(temperature=0.0, max_tokens=8)

    # Short max_model_len (<=512) writes into longrope-short namespace
    llm1 = LLM(model=str(ckpt), max_model_len=256, kv_transfer_config=kv_cfg, gpu_memory_utilization=0.25)
    o1 = llm1.generate([prompt], sp)[0].outputs[0].token_ids
    del llm1

    # Long max_model_len (>512) must NOT reuse longrope-short namespace
    llm2 = LLM(model=str(ckpt), max_model_len=1024, kv_transfer_config=kv_cfg, gpu_memory_utilization=0.25)
    o2 = llm2.generate([prompt], sp)[0].outputs[0].token_ids
    del llm2

    subdirs = [str(p.relative_to(disk_dir)) for p in disk_dir.rglob("*") if p.is_dir()]
    results["longrope_namespace_split"] = {
        "has_longrope_short_dir": any("longrope-short" in d for d in subdirs),
        "subdirs_sample": subdirs[:10],
        "short_tokens": o1,
        "long_tokens": o2,
    }
print(json.dumps(results, indent=2))
"""
    res = run_py_snippet(code, env={"VLLM_METAL_BACKEND": "mlx"}, timeout=240)
    _record("kv_offload_longrope_namespace_e2e", res)


def main() -> None:
    baseline = get_swap_used_gb()
    run_kv_offload_v036_probes()
    check_swap_guard(baseline)


if __name__ == "__main__":
    main()
