#%% E76: the states that the later-token readers are trained and checked on, from the _out shards of the FineWeb cache (acts/fwcache/cache). python e76_data.py
# Keeps cache sources 3, 24, 36, 40-47 (source u is the active block entering visit u) for all 16 positions of all 1,024 documents of each of the 20 shards -> runs/e76/data/shard_XXX.safetensors
# (sources [16384, 11, d] bf16, ids [1024, 128], pos [1024, 16]). Shards 0-18 are the training set, 19 the held-out set.
from safetensors import safe_open
from safetensors.torch import save_file

from mechtools import *

VISITS = [3, 24, 36, 40, 41, 42, 43, 44, 45, 46, 47]
os.makedirs("runs/e76/data", exist_ok=True)
for s in range(20):
    with safe_open(f"acts/fwcache/cache/shard_{s:03d}_out.safetensors", "pt") as f:
        src = f.get_slice("sources")
        X = t.cat([src[:, :, 3:4], src[:, :, 24:25], src[:, :, 36:37], src[:, :, 40:48]], 2).flatten(0, 1)
        save_file({"sources": X.contiguous(), "ids": f.get_tensor("ids"), "pos": f.get_tensor("pos")}, f"runs/e76/data/shard_{s:03d}.safetensors", metadata={"visits": json.dumps(VISITS)})
    print(f"shard {s}: {tuple(X.shape)}", flush=True)
