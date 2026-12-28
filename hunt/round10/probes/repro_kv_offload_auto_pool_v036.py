"""Standalone minimal reproducer for vLLM 0.36.0 KV offloading _metal_auto_pool crash.

Reproduces on clean origin/main (26633d0f) with vLLM 0.36.0:
When KV offloading is enabled via ``kv_transfer_config`` without
``--kv-offloading-size`` or ``cpu_bytes_to_use``, ``configure_kv_offloading``
populates Metal's documented automatic host pool and sets
``kv_connector_extra_config["_metal_auto_pool"] = True``.
In vLLM 0.36.0, ``OffloadingConnector.__init__`` calls
``validate_extra_config(offloading_config)``, which rejects ``_metal_auto_pool``
because ``MetalTieringOffloadingSpec`` does not include ``AUTO_POOL_KEY`` in
``extra_config_keys``.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
os.environ.setdefault("VLLM_METAL_BACKEND", "mlx")


def main() -> None:
    from hunt.round10.common_r10 import make_tiny_qwen3
    from vllm import LLM

    with tempfile.TemporaryDirectory(prefix="repro_auto_pool_") as tmp:
        tmp_path = Path(tmp)
        model_dir = make_tiny_qwen3(tmp_path / "tiny_qwen3")
        disk_dir = tmp_path / "disk_kv"
        disk_dir.mkdir()
        kv_cfg = {
            "kv_connector": "OffloadingConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "secondary_tiers": [
                    {"type": "fs", "root_dir": str(disk_dir), "max_size_gib": 0.25}
                ],
            },
        }
        print("Starting LLM with disk-tier KV offloading and automatic host pool...")
        LLM(
            model=str(model_dir),
            max_model_len=128,
            kv_transfer_config=kv_cfg,
            gpu_memory_utilization=0.25,
        )
        print("UNEXPECTED: LLM started without error")


if __name__ == "__main__":
    main()
