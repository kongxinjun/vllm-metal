"""Random tiny Qwen3.5 (GDN hybrid) checkpoint with the real tokenizer, for block-count scaling tests."""
import json, shutil, sys
from pathlib import Path
import torch
from transformers import AutoConfig, AutoModelForImageTextToText
src = Path.home()/".cache/hunt-models/Qwen3.5-0.8B"; dst = Path(sys.argv[1])
cfg = json.load(open(src/"config.json"))
tc = cfg["text_config"]
nl = int(sys.argv[2]) if len(sys.argv) > 2 else 8
tc.update(hidden_size=256, intermediate_size=512, num_hidden_layers=nl,
          layer_types=[("full_attention" if (i+1) % 4 == 0 else "linear_attention") for i in range(nl)],
          num_attention_heads=4, num_key_value_heads=2, head_dim=64,
          linear_num_key_heads=4, linear_num_value_heads=4, linear_key_head_dim=64, linear_value_head_dim=64)
tc.pop("mtp_num_hidden_layers", None)
vc = cfg["vision_config"]; vc.update(depth=1, hidden_size=64, intermediate_size=128, num_heads=2, out_hidden_size=256)
dst.mkdir(parents=True, exist_ok=True)
json.dump(cfg, open(dst/"config.json", "w"), indent=1)
conf = AutoConfig.from_pretrained(dst)
torch.manual_seed(0)
m = AutoModelForImageTextToText.from_config(conf, torch_dtype=torch.bfloat16)
m.save_pretrained(dst)
for f in ["tokenizer.json","tokenizer_config.json","vocab.json","merges.txt","chat_template.jinja","preprocessor_config.json","video_preprocessor_config.json"]:
    shutil.copy(src/f, dst/f)
print("ok", sum(p.numel() for p in m.parameters())/1e6, "M params")
