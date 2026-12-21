"""Random tiny dense Qwen3 and Qwen3-MoE checkpoints with the real Qwen3 tokenizer."""
import shutil, sys
from pathlib import Path
import torch
from transformers import AutoConfig, AutoModelForCausalLM
from huggingface_hub import snapshot_download
src = Path(snapshot_download("Qwen/Qwen3-0.6B", local_files_only=True))
out = Path(sys.argv[1])
common = dict(hidden_size=256, intermediate_size=512, num_hidden_layers=4, num_attention_heads=4,
              num_key_value_heads=2, head_dim=64, max_position_embeddings=4096, tie_word_embeddings=True)
for name, mt, extra in [("tiny_qwen3", "qwen3", {}),
                        ("tiny_qwen3moe", "qwen3_moe", dict(num_experts=8, num_experts_per_tok=2, moe_intermediate_size=128, decoder_sparse_step=1, norm_topk_prob=True))]:
    cfg = AutoConfig.from_pretrained(src)
    d = cfg.to_dict(); d.update(common); d.update(extra); d["model_type"] = mt; d.pop("layer_types", None); d.pop("max_window_layers", None)
    d["architectures"] = ["Qwen3ForCausalLM" if mt == "qwen3" else "Qwen3MoeForCausalLM"]
    cfg = AutoConfig.for_model(**{k: v for k, v in d.items() if k not in ("transformers_version",)})
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16)
    dst = out / name; m.save_pretrained(dst)
    for f in ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "generation_config.json"]:
        if (src / f).exists(): shutil.copy(src / f, dst / f)
    print(name, sum(p.numel() for p in m.parameters()) / 1e6)
