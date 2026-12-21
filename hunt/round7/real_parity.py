"""Teacher-forced prompt logprobs + greedy: mlx_lm vs vllm-metal on a real checkpoint.
  real_parity.py ref|vllm <model_dir> <out.json>"""
import json, sys, os
TEXT = ("The history of the printing press begins in the fifteenth century, when Johannes Gutenberg "
        "combined movable metal type, oil-based ink and a wooden screw press. Within fifty years, presses "
        "operated in more than two hundred European cities, and the price of books fell sharply. Scholars "
        "argue about how quickly literacy rose as a result, but the spread of pamphlets during the "
        "Reformation shows that printed text could reach ordinary readers within weeks. ") * 3
def main():
    stage, model, out = sys.argv[1:4]
    from transformers import AutoTokenizer
    ids = AutoTokenizer.from_pretrained(model).encode(TEXT)[:400]
    if stage == "ref":
        import mlx.core as mx
        from mlx_lm import load, generate
        from mlx_lm.sample_utils import make_sampler
        m, tok = load(model)
        if os.environ.get("R7_F32"):
            m.set_dtype(mx.float32)
        logits = m(mx.array([ids])).astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        tf = [lp[0, i, ids[i + 1]].item() for i in range(len(ids) - 1)]
        from mlx_lm.generate import generate_step
        g = []
        for t, _ in generate_step(mx.array(ids), m, max_tokens=20, sampler=make_sampler(0.0)):
            g.append(int(t))
        r = {"tf": tf, "greedy": g}
    else:
        from vllm import LLM, SamplingParams
        llm = LLM(model=model, max_model_len=1024, gpu_memory_utilization=0.3, enable_prefix_caching=False, **({"dtype": "float32"} if os.environ.get("R7_F32") else {}))
        o = llm.generate([{"prompt_token_ids": ids}], SamplingParams(max_tokens=20, temperature=0, prompt_logprobs=0), use_tqdm=False)[0]
        r = {"tf": [d[ids[i + 1]].logprob for i, d in enumerate(o.prompt_logprobs[1:])], "greedy": list(o.outputs[0].token_ids)}
    json.dump(r, open(out, "w"))
    print("DONE", len(r["tf"]))
if __name__ == "__main__":
    main(); os._exit(0)
