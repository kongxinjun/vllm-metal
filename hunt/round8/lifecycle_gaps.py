"""Lifecycle gap probes for Round 8.

1. KV offload fs_tier: delete or chmod 0500 the disk cache directory mid-run.
2. LoRA dynamic load/unload interleaved with speculative decoding (ngram) & xgrammar.
3. VLM concurrent mixed image + text-only batch + mid-stream client abort.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from hunt.round8.common import write_jsonl


def test_kv_offload_dir_faults(model: str, out_path: Path) -> None:
    """Test KV offload behavior when the disk tier directory is deleted or made read-only mid-run."""
    from vllm import LLM, SamplingParams

    kv_dir = Path("/tmp/r8/kv_offload_fault")
    shutil.rmtree(kv_dir, ignore_errors=True)
    kv_dir.mkdir(parents=True, exist_ok=True)

    kv_cfg = {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "spec_name": "MetalOffloadingSpec",
            "spec_module_path": "vllm_metal.v1.kv_offload.spec",
            "num_cpu_blocks": 32,
            "disk_cache_dir": str(kv_dir),
            "disk_cache_size_gb": 0.1,
        },
    }
    try:
        llm = LLM(
            model=model,
            gpu_memory_utilization=0.3,
            max_model_len=256,
            max_num_seqs=4,
            enforce_eager=True,
            enable_prefix_caching=True,
            kv_transfer_config=kv_cfg,
        )
    except Exception as e:
        rec = {"suite": "kv_offload_fault", "case": "init", "status": "rejected", "error": f"{type(e).__name__}: {e}"}
        write_jsonl(out_path, rec)
        print("[kv_offload]", rec)
        return

    sp = SamplingParams(temperature=0.0, max_tokens=8)
    prompt1 = "The quick brown fox jumps over the lazy dog. " * 6
    prompt2 = "Apple Silicon unified memory architecture test. " * 6
    prompt3 = "Another distinct long prompt to trigger offload writes. " * 6

    try:
        base1 = list(llm.generate([prompt1], sp, use_tqdm=False)[0].outputs[0].token_ids)
        write_jsonl(out_path, {"suite": "kv_offload_fault", "case": "baseline", "status": "passed", "tokens": base1})
        print("[kv_offload] baseline: passed")

        # Fault 1: chmod read-only mid-run
        os.chmod(kv_dir, stat.S_IRUSR | stat.S_IXUSR)
        try:
            out2 = list(llm.generate([prompt2], sp, use_tqdm=False)[0].outputs[0].token_ids)
            write_jsonl(out_path, {"suite": "kv_offload_fault", "case": "chmod_ro_midrun", "status": "passed", "tokens": out2})
            print("[kv_offload] chmod_ro_midrun: passed")
        except Exception as e:
            write_jsonl(out_path, {"suite": "kv_offload_fault", "case": "chmod_ro_midrun", "status": "crashed", "error": f"{type(e).__name__}: {e}"})
            print("[kv_offload] chmod_ro_midrun: CRASHED", e)
            return
        finally:
            if kv_dir.exists():
                os.chmod(kv_dir, 0o700)

        # Fault 2: delete directory completely mid-run
        shutil.rmtree(kv_dir, ignore_errors=True)
        try:
            out3 = list(llm.generate([prompt3], sp, use_tqdm=False)[0].outputs[0].token_ids)
            out1_again = list(llm.generate([prompt1], sp, use_tqdm=False)[0].outputs[0].token_ids)
            ok = out1_again == base1
            st = "passed" if ok else "failed"
            write_jsonl(out_path, {"suite": "kv_offload_fault", "case": "rmtree_midrun", "status": st, "match_base": ok})
            print(f"[kv_offload] rmtree_midrun: {st} (match_base={ok})")
        except Exception as e:
            write_jsonl(out_path, {"suite": "kv_offload_fault", "case": "rmtree_midrun", "status": "crashed", "error": f"{type(e).__name__}: {e}"})
            print("[kv_offload] rmtree_midrun: CRASHED", e)
    finally:
        if kv_dir.exists():
            os.chmod(kv_dir, 0o700)
            shutil.rmtree(kv_dir, ignore_errors=True)
        del llm


def test_lora_spec_xgrammar(model: str, lora_path: str, out_path: Path) -> None:
    """Test LoRA + ngram spec decode + xgrammar structured output together."""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from vllm.sampling_params import StructuredOutputsParams

    try:
        llm = LLM(
            model=model,
            gpu_memory_utilization=0.3,
            max_model_len=256,
            max_num_seqs=6,
            enforce_eager=True,
            enable_lora=True,
            max_lora_rank=8,
            max_loras=2,
            speculative_config={
                "method": "ngram",
                "num_speculative_tokens": 3,
                "prompt_lookup_max": 3,
            },
        )
    except Exception as e:
        rec = {"suite": "lora_spec_so", "case": "init", "status": "rejected", "error": f"{type(e).__name__}: {e}"}
        write_jsonl(out_path, rec)
        print("[lora_spec_so] init:", rec)
        return

    lora1 = LoRARequest("l1", 1, lora_path)
    prompts = ["Pick color:", "The capital of France is", "ID:", "Hello world"]
    sps = [
        SamplingParams(temperature=0.0, max_tokens=8, structured_outputs=StructuredOutputsParams(choice=["red", "blue"])),
        SamplingParams(temperature=0.0, max_tokens=10),
        SamplingParams(temperature=0.0, max_tokens=10, structured_outputs=StructuredOutputsParams(regex=r"[A-Z]{2}-[0-9]{2}")),
        SamplingParams(temperature=0.7, top_p=0.9, seed=1, max_tokens=10),
    ]
    try:
        outs_base = llm.generate(prompts, sps, use_tqdm=False)
        outs_lora = llm.generate(prompts, sps, lora_request=lora1, use_tqdm=False)
        ok = outs_lora[0].outputs[0].text in {"red", "blue"}
        rec = {
            "suite": "lora_spec_so",
            "case": "mixed_lora_spec_xgrammar",
            "status": "passed" if ok else "failed",
            "base_texts": [o.outputs[0].text for o in outs_base],
            "lora_texts": [o.outputs[0].text for o in outs_lora],
        }
    except Exception as e:
        rec = {"suite": "lora_spec_so", "case": "mixed_lora_spec_xgrammar", "status": "crashed", "error": f"{type(e).__name__}: {e}"}
    write_jsonl(out_path, rec)
    print("[lora_spec_so]", rec["status"], rec.get("error", ""))
    del llm


async def _vlm_concurrent_wave(port: int, model: str) -> dict[str, Any]:
    import httpx
    from PIL import Image

    img = Image.new("RGB", (64, 64), (100, 150, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    img_part = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}

    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    async with httpx.AsyncClient(timeout=45.0) as client:
        async def one(i: int, with_img: bool, abort: bool) -> str:
            content = [img_part, {"type": "text", "text": f"Describe #{i}."}] if with_img else f"Count to 20 (#{i})."
            body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": 24, "temperature": 0.0, "stream": True}
            async with client.stream("POST", url, json=body) as r:
                if r.status_code != 200:
                    return f"http_{r.status_code}"
                n = 0
                async for _ in r.aiter_lines():
                    n += 1
                    if abort and n >= 2:
                        return "aborted"
                return "ok"

        results = []
        for rd in range(3):
            tasks = [
                asyncio.create_task(one(rd * 4 + j, with_img=(j % 2 == 0), abort=(j == 0 or j == 1)))
                for j in range(4)
            ]
            results.extend(await asyncio.gather(*tasks, return_exceptions=True))
            h = await client.get(f"http://127.0.0.1:{port}/health")
            if h.status_code != 200:
                return {"status": "crashed", "round": rd, "health": h.status_code}
        # Canary
        rc = await client.post(url, json={"model": model, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 6, "temperature": 0.0})
        return {"status": "passed" if rc.status_code == 200 else "crashed", "results": [str(x) for x in results]}


def test_vlm_concurrent_abort(vlm_model: str, out_path: Path, port: int = 8390) -> None:
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", vlm_model, "--host", "127.0.0.1", "--port", str(port),
        "--max-model-len", "1024", "--max-num-seqs", "4",
        "--gpu-memory-utilization", "0.35", "--enable-prefix-caching", "--enforce-eager",
    ]
    log = Path(f"/tmp/r8/logs/vlm_conc_{port}.log")
    with log.open("w") as lf:
        srv = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        for _ in range(90):
            if srv.poll() is not None:
                write_jsonl(out_path, {"suite": "vlm_conc", "case": "startup", "status": "crashed", "rc": srv.poll()})
                return
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200:
                    break
            except Exception:
                time.sleep(1)
        res = asyncio.run(_vlm_concurrent_wave(port, vlm_model))
        write_jsonl(out_path, {"suite": "vlm_conc", "case": "mixed_img_text_abort", **res})
        print("[vlm_conc]", res)
    finally:
        try:
            os.killpg(srv.pid, signal.SIGTERM)
            srv.wait(timeout=10)
        except Exception:
            try:
                os.killpg(srv.pid, signal.SIGKILL)
            except Exception:
                pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_jsonl")
    parser.add_argument("--model", default="/tmp/r8/models/tiny_qwen3_padded")
    parser.add_argument("--lora", default="/tmp/r8/models/tiny_qwen3_lora")
    parser.add_argument("--vlm", default="/Users/zwx/.cache/hunt-models/Qwen3.5-0.8B-4bit")
    args = parser.parse_args()
    out = Path(args.out_jsonl)
    test_kv_offload_dir_faults(args.model, out)
    test_lora_spec_xgrammar(args.model, args.lora, out)
    test_vlm_concurrent_abort(args.vlm, out)


if __name__ == "__main__":
    main()
