"""Decode ITL vs number of KV blocks (in-process). usage: blocks_scaling.py <model> <num_blocks> [conc]"""
import sys, time, os
import vllm_metal; print("vllm_metal from", vllm_metal.__file__, flush=True)
from vllm import LLM, SamplingParams
def main():
    model, nb = sys.argv[1], int(sys.argv[2]); conc = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    kw = dict(num_gpu_blocks_override=nb) if nb > 0 else {}
    llm = LLM(model=model, max_model_len=4096, enable_prefix_caching=True, gpu_memory_utilization=float(os.environ.get("GMU", "0.3")), **kw)
    prompts = [{"prompt_token_ids": [(i * 7919 + j * 31) % 50000 + 100 for j in range(300)]} for i in range(conc)]
    def run(n):
        t = time.perf_counter(); llm.generate(prompts, SamplingParams(max_tokens=n, ignore_eos=True, temperature=0), use_tqdm=False); return time.perf_counter() - t
    run(8); run(1)
    t1 = min(run(1) for _ in range(3)); tn = min(run(257) for _ in range(3))
    print(f"RESULT blocks={nb} conc={conc} itl_ms={(tn - t1) / 256 * 1e3:.2f} ttft_ms={t1*1e3:.1f}", flush=True)

if __name__ == "__main__":
    main()
