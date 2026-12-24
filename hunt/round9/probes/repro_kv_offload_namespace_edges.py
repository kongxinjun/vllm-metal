"""Minimal reproducer: KV offload _weights_namespace (#1655) crashes on a
dangling *.safetensors symlink and collides to a constant hash when a
checkpoint directory has no top-level *.safetensors files.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import make_tiny_qwen3


def main() -> None:
    from vllm import LLM
    from vllm_metal.v1.kv_offload.fs_tier import _weights_namespace

    report: dict[str, object] = {}

    # 1. Empty glob collision (non-safetensors or subdirectory shards)
    with tempfile.TemporaryDirectory(prefix="r9_repro_ns_") as td:
        root = Path(td)
        d1 = root / "model_a"
        d2 = root / "model_b"
        d1.mkdir()
        d2.mkdir()
        (d1 / "pytorch_model.bin").write_bytes(b"weights_v1" * 10)
        (d2 / "pytorch_model.bin").write_bytes(b"weights_v2" * 20)
        ns1 = _weights_namespace(None, str(d1))
        ns2 = _weights_namespace(None, str(d2))
        report["empty_glob_collision"] = {
            "ns_a": ns1,
            "ns_b": ns2,
            "collided": ns1 == ns2,
        }

    # 2. E2E startup crash when an unrelated dangling *.safetensors symlink exists
    tiny_dir = Path("/tmp/r9/repro_kvo_tiny")
    make_tiny_qwen3(tiny_dir, vocab_size=151936)
    with tempfile.TemporaryDirectory(prefix="r9_repro_dang_") as td:
        mdl = Path(td) / "model"
        shutil.copytree(tiny_dir, mdl)
        os.symlink(Path(td) / "deleted_shard.safetensors", mdl / "stale.safetensors")
        store = Path(td) / "store"
        kv_cfg = {
            "kv_connector": "OffloadingConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "offload_prompt_only": True,
                "secondary_tiers": [
                    {"type": "fs", "root_dir": str(store), "max_size_gib": 0.5}
                ],
            },
        }
        try:
            llm = LLM(
                model=str(mdl),
                max_model_len=128,
                num_gpu_blocks_override=32,
                enable_prefix_caching=True,
                enforce_eager=True,
                kv_offloading_size=0.1,
                kv_transfer_config=kv_cfg,
            )
            del llm
            report["dangling_symlink_e2e"] = {"status": "ok"}
        except Exception as e:
            report["dangling_symlink_e2e"] = {
                "status": "crash",
                "type": type(e).__name__,
                "msg": str(e),
            }

    print("REPRO_KVO_NAMESPACE:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
