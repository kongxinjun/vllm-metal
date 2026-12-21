import sys, os, json
def main():
    from vllm import LLM, SamplingParams
    llm = LLM(model="/tmp/r7/models/tiny_qwen3", max_model_len=256, gpu_memory_utilization=0.1, seed=int(sys.argv[1]))
    outs = []
    for p in ["Hello world", "The sky is", "Once upon"]:
        o = llm.generate([p], SamplingParams(max_tokens=12, temperature=1.0), use_tqdm=False)[0]
        outs.append(list(o.outputs[0].token_ids))
    batch = llm.generate(["a", "b", "c", "d"], SamplingParams(max_tokens=8, temperature=1.0, top_p=0.9), use_tqdm=False)
    outs.append([list(x.outputs[0].token_ids) for x in batch])
    print("RESULT", json.dumps(outs), flush=True)
    del llm
if __name__ == "__main__":
    main()
