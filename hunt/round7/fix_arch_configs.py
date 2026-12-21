"""Add the flat config keys mlx-lm's ModelArgs still requires (transformers 5 nests them)."""
import json, sys
from pathlib import Path
for name in sys.argv[1:]:
    p = Path("/tmp/r7/models/arch") / name / "config.json"
    c = json.load(open(p))
    rp = c.get("rope_parameters") or {}
    if isinstance(rp, dict) and "rope_theta" not in c:
        c["rope_theta"] = rp.get("rope_theta", 10000.0)
    c.setdefault("rope_scaling", None)
    if "partial_rotary_factor" not in c and "partial_rotary_factor" in rp:
        c["partial_rotary_factor"] = rp["partial_rotary_factor"]
    for k in ("num_experts", "num_local_experts"):
        if k not in c:
            c[k] = c.get("num_local_experts") or c.get("num_experts") or 4
    if c.get("model_type") == "apertus":
        c.setdefault("mlp_bias", False); c.setdefault("post_norm", False); c.setdefault("qk_norm", True)
    json.dump(c, open(p, "w"), indent=1)
    print("fixed", name)
