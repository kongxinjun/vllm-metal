"""Is --quantization <online method> applied on MLX? Compare prompt logprobs with no quantization."""
import json, sys, os
def main():
    q = sys.argv[1]
    from vllm import LLM, SamplingParams
    kw = {} if q == "none" else {"quantization": q}
    try:
        llm = LLM(model="Qwen/Qwen3-0.6B", max_model_len=512, gpu_memory_utilization=0.1, **kw)
    except Exception as e:
        root = e
        while root.__cause__ is not None: root = root.__cause__
        print("RESULT", json.dumps({"q": q, "startup": f"{type(root).__name__}: {str(root)[:200]}"}), flush=True); return
    o = llm.generate(["The history of the printing press begins in the fifteenth century, when Johannes Gutenberg combined movable type"],
                     SamplingParams(max_tokens=8, temperature=0, prompt_logprobs=0), use_tqdm=False)[0]
    lps = [round(next(iter(d.values())).logprob, 5) for d in o.prompt_logprobs[1:]]
    print("RESULT", json.dumps({"q": q, "lps": lps, "greedy": list(o.outputs[0].token_ids)}), flush=True)
if __name__ == "__main__":
    main(); os._exit(0)
