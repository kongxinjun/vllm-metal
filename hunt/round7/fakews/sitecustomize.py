# Emulate a smaller Metal recommended working set (R7_FAKE_WS bytes) so the KV pool
# and MLX wired limit sit where a 128 GB machine puts them, at a fraction of the RAM.
import os
_ws = os.environ.get("R7_FAKE_WS")
if _ws:
    import mlx.core as mx
    _orig = mx.device_info
    def device_info():
        d = dict(_orig()); d["max_recommended_working_set_size"] = int(float(_ws)); return d
    mx.device_info = device_info
    try:
        mx.metal.device_info = device_info
    except Exception:
        pass
