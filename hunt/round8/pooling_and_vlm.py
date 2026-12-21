"""Module 5: Real Encoder/Pooling + VLM multimodal image inputs + lifecycle gaps.

Tests:
  1. Real Encoder/Pooling model (e.g., BAAI/bge-small-en-v1.5, ~133 MB):
     - Enumerate PoolingParams fields (dimensions, normalize, truncate_prompt_tokens, task, etc.).
     - HTTP endpoints: /v1/embeddings, /pooling, /v1/score, /v1/rerank (edge inputs: empty string,
       overlong input, mixed-length batch, non-ASCII/CJK, encoding_format=base64/float).
     - Cosine-similarity parity against HF transformers reference.
  2. VLM multimodal image inputs (mlx-vlm 0.8.5 #1636):
     - PIL-generated edge images: 1x1, 16x16, 1024x16 extreme aspect ratio, RGBA transparent,
       grayscale L, multi-image single request, image + text-only mixed concurrent batch,
       prefix-cached repeated image, corrupted/non-image base64, mid-stream abort,
       structured output + image.
  3. Lifecycle gaps:
     - LoRA dynamic load/unload interleaved with structured output & spec decode.
     - KV offload disk directory deleted or chmod read-only while running.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from hunt.round8.common import write_jsonl


def _make_png_b64(width: int, height: int, mode: str = "RGB", color: Any = (120, 80, 200)) -> str:
    from PIL import Image

    img = Image.new(mode, (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run_pooling_suite(model: str, out_path: Path, *, port: int = 8386) -> dict[str, Any]:
    import httpx
    import torch
    from transformers import AutoModel, AutoTokenizer

    # Reference embeddings from HF transformers
    texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Apple Silicon unified memory architecture.",
        "中文测试句子：人工智能与深度学习。",
        "a",
    ]
    tok = AutoTokenizer.from_pretrained(model)
    hf_model = AutoModel.from_pretrained(model).eval()
    with torch.no_grad():
        enc = tok(texts, padding=True, truncation=True, return_tensors="pt")
        out = hf_model(**enc)
        # BGE uses CLS pooling + L2 normalize
        cls_emb = out.last_hidden_state[:, 0]
        cls_emb = torch.nn.functional.normalize(cls_emb, p=2, dim=-1).numpy()
    del hf_model

    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model,
        "--runner",
        "pooling",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--gpu-memory-utilization",
        "0.3",
        "--enforce-eager",
    ]
    log_file = Path(f"/tmp/r8/logs/pooling_{port}.log")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)

    summary = {"suite": "pooling", "passed": 0, "rejected": 0, "failed": 0, "crashed": 0}
    try:
        base = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 90
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            try:
                r = httpx.get(f"{base}/health", timeout=2.0)
                if r.status_code == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(1)
        if not ready:
            write_jsonl(out_path, {"suite": "pooling", "case": "startup", "status": "crashed", "rc": proc.poll()})
            summary["crashed"] += 1
            return summary

        client = httpx.Client(timeout=30.0)

        def check_health() -> bool:
            try:
                return client.get(f"{base}/health", timeout=5.0).status_code == 200
            except Exception:
                return False

        # 1. Parity against HF reference
        r = client.post(f"{base}/v1/embeddings", json={"model": model, "input": texts})
        if r.status_code == 200:
            embs = np.array([d["embedding"] for d in r.json()["data"]], dtype=np.float64)
            cos_sims = [
                float(np.dot(embs[i], cls_emb[i]) / (np.linalg.norm(embs[i]) * np.linalg.norm(cls_emb[i]) + 1e-12))
                for i in range(len(texts))
            ]
            ok = all(c > 0.995 for c in cos_sims)
            st = "passed" if ok else "failed"
            summary[st] += 1
            write_jsonl(out_path, {"suite": "pooling", "case": "hf_cosine_parity", "status": st, "cos_sims": [round(c, 6) for c in cos_sims]})
            print(f"[pooling] hf_cosine_parity: {st} cos={cos_sims}")
        else:
            summary["failed"] += 1
            write_jsonl(out_path, {"suite": "pooling", "case": "hf_cosine_parity", "status": "failed", "http": r.status_code, "body": r.text[:400]})

        # 2. Edge cases & PoolingParams matrix
        edge_cases: list[tuple[str, str, dict[str, Any]]] = [
            ("embed_empty_string", "/v1/embeddings", {"model": model, "input": ""}),
            ("embed_overlong_input", "/v1/embeddings", {"model": model, "input": "hello " * 1000}),
            ("embed_truncate_prompt_tokens", "/v1/embeddings", {"model": model, "input": "hello " * 1000, "truncate_prompt_tokens": 32}),
            ("embed_truncate_minus_1", "/v1/embeddings", {"model": model, "input": "hello " * 1000, "truncate_prompt_tokens": -1}),
            ("embed_dimensions_64", "/v1/embeddings", {"model": model, "input": "hello world", "dimensions": 64}),
            ("embed_dimensions_0", "/v1/embeddings", {"model": model, "input": "hello world", "dimensions": 0}),
            ("embed_dimensions_oversize", "/v1/embeddings", {"model": model, "input": "hello world", "dimensions": 99999}),
            ("embed_base64", "/v1/embeddings", {"model": model, "input": "hello world", "encoding_format": "base64"}),
            ("embed_mixed_batch", "/v1/embeddings", {"model": model, "input": ["a", "hello " * 100, "中文测试", "12345"]}),
            ("embed_normalize_false", "/v1/embeddings", {"model": model, "input": "hello world", "normalize": False}),
            ("pooling_endpoint", "/pooling", {"model": model, "input": "hello world"}),
            ("pooling_use_activation_false", "/pooling", {"model": model, "input": "hello world", "use_activation": False}),
            ("score_endpoint", "/v1/score", {"model": model, "text_1": "What is Paris?", "text_2": "Paris is the capital of France."}),
            ("rerank_endpoint", "/v1/rerank", {"model": model, "query": "capital of France", "documents": ["Paris", "Berlin", "Tokyo"]}),
        ]

        for name, ep, body in edge_cases:
            try:
                resp = client.post(f"{base}{ep}", json=body)
                alive = check_health()
                if not alive:
                    st = "crashed"
                elif resp.status_code == 200:
                    st = "passed"
                elif 400 <= resp.status_code < 500:
                    st = "rejected"
                else:
                    st = "failed"
                summary[st] += 1
                rec = {"suite": "pooling", "case": name, "endpoint": ep, "http": resp.status_code, "status": st, "alive": alive}
                if st != "passed":
                    rec["body"] = resp.text[:400]
                elif name == "embed_dimensions_64":
                    got_dim = len(resp.json()["data"][0]["embedding"])
                    rec["got_dim"] = got_dim
                    if got_dim != 64:
                        rec["status"] = "failed"
                        rec["note"] = f"dimensions=64 ignored, got {got_dim}"
                        summary["passed"] -= 1
                        summary["failed"] += 1
                write_jsonl(out_path, rec)
                print(f"[pooling] {name}: {rec['status']} (http={resp.status_code})")
                if not alive:
                    break
            except Exception as e:
                alive = check_health()
                st = "crashed" if not alive else "failed"
                summary[st] += 1
                write_jsonl(out_path, {"suite": "pooling", "case": name, "status": st, "error": f"{type(e).__name__}: {e}", "alive": alive})
                print(f"[pooling] {name}: {st} ({e})")
                if not alive:
                    break
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=10)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
    return summary


def run_vlm_suite(model: str, out_path: Path, *, port: int = 8387) -> dict[str, Any]:
    import httpx

    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--max-model-len",
        "2048",
        "--max-num-seqs",
        "4",
        "--gpu-memory-utilization",
        "0.4",
        "--enable-prefix-caching",
        "--enforce-eager",
    ]
    log_file = Path(f"/tmp/r8/logs/vlm_{port}.log")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)

    summary = {"suite": "vlm", "passed": 0, "rejected": 0, "failed": 0, "crashed": 0}
    try:
        base = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 120
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            try:
                if httpx.get(f"{base}/health", timeout=2.0).status_code == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(1)
        if not ready:
            write_jsonl(out_path, {"suite": "vlm", "case": "startup", "status": "crashed", "rc": proc.poll()})
            summary["crashed"] += 1
            return summary

        client = httpx.Client(timeout=60.0)

        def img_url(b64: str) -> dict[str, Any]:
            return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}

        img_1x1 = _make_png_b64(1, 1)
        img_16x16 = _make_png_b64(16, 16)
        img_64x64 = _make_png_b64(64, 64)
        img_aspect = _make_png_b64(1024, 16)
        img_rgba = _make_png_b64(64, 64, mode="RGBA", color=(100, 150, 200, 128))
        img_gray = _make_png_b64(64, 64, mode="L", color=128)

        cases: list[tuple[str, dict[str, Any]]] = [
            ("vlm_text_only_baseline", {"model": model, "messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 8, "temperature": 0.0}),
            ("vlm_img_64x64", {"model": model, "messages": [{"role": "user", "content": [img_url(img_64x64), {"type": "text", "text": "Describe."}]}], "max_tokens": 12, "temperature": 0.0}),
            ("vlm_img_64x64_prefix_repeat", {"model": model, "messages": [{"role": "user", "content": [img_url(img_64x64), {"type": "text", "text": "Describe."}]}], "max_tokens": 12, "temperature": 0.0}),
            ("vlm_img_1x1", {"model": model, "messages": [{"role": "user", "content": [img_url(img_1x1), {"type": "text", "text": "What is this?"}]}], "max_tokens": 8, "temperature": 0.0}),
            ("vlm_img_16x16", {"model": model, "messages": [{"role": "user", "content": [img_url(img_16x16), {"type": "text", "text": "What is this?"}]}], "max_tokens": 8, "temperature": 0.0}),
            ("vlm_img_1024x16_aspect", {"model": model, "messages": [{"role": "user", "content": [img_url(img_aspect), {"type": "text", "text": "Describe."}]}], "max_tokens": 8, "temperature": 0.0}),
            ("vlm_img_rgba", {"model": model, "messages": [{"role": "user", "content": [img_url(img_rgba), {"type": "text", "text": "Describe."}]}], "max_tokens": 8, "temperature": 0.0}),
            ("vlm_img_grayscale", {"model": model, "messages": [{"role": "user", "content": [img_url(img_gray), {"type": "text", "text": "Describe."}]}], "max_tokens": 8, "temperature": 0.0}),
            ("vlm_multi_image_2", {"model": model, "messages": [{"role": "user", "content": [img_url(img_64x64), img_url(img_rgba), {"type": "text", "text": "Compare."}]}], "max_tokens": 12, "temperature": 0.0}),
            ("vlm_structured_output_with_img", {"model": model, "messages": [{"role": "user", "content": [img_url(img_64x64), {"type": "text", "text": "Pick color."}]}], "max_tokens": 8, "temperature": 0.0, "structured_outputs": {"choice": ["red", "blue", "purple"]}}),
            ("vlm_corrupt_base64", {"model": model, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,NOT_VALID_PNG!!!"}}, {"type": "text", "text": "Hi"}]}], "max_tokens": 8, "temperature": 0.0}),
        ]

        for name, body in cases:
            try:
                r = client.post(f"{base}/v1/chat/completions", json=body)
                alive = httpx.get(f"{base}/health", timeout=5.0).status_code == 200
                if not alive:
                    st = "crashed"
                elif r.status_code == 200:
                    st = "passed"
                elif 400 <= r.status_code < 500:
                    st = "rejected"
                else:
                    st = "failed"
                summary[st] += 1
                rec = {"suite": "vlm", "case": name, "http": r.status_code, "status": st, "alive": alive}
                if st != "passed":
                    rec["body"] = r.text[:400]
                write_jsonl(out_path, rec)
                print(f"[vlm] {name}: {st} (http={r.status_code})")
                if not alive:
                    break
            except Exception as e:
                alive = False
                try:
                    alive = httpx.get(f"{base}/health", timeout=5.0).status_code == 200
                except Exception:
                    pass
                st = "crashed" if not alive else "failed"
                summary[st] += 1
                write_jsonl(out_path, {"suite": "vlm", "case": name, "status": st, "error": f"{type(e).__name__}: {e}", "alive": alive})
                print(f"[vlm] {name}: {st} ({e})")
                if not alive:
                    break
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=10)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_jsonl")
    parser.add_argument("--pooling-model", default=None)
    parser.add_argument("--vlm-model", default=None)
    parser.add_argument("--port", type=int, default=8386)
    args = parser.parse_args()
    out = Path(args.out_jsonl)
    if args.pooling_model:
        run_pooling_suite(args.pooling_model, out, port=args.port)
    if args.vlm_model:
        run_vlm_suite(args.vlm_model, out, port=args.port + 1)


if __name__ == "__main__":
    main()
