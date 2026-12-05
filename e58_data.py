#%% E58: training data for the later-token reader. Downloads _out shards of the FineWeb cache (eekay/looplens-acts, cache/) one at a time, keeps the sources of
# the read visits and the token ids, and deletes the download. python e58_data.py <first shard> <n shards> [out dir]
# Cache source u is the active block entering visit u (source 0 the raw token embedding); 18 and 30 are not used, so the exceptions there do not arise.
import sys

from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file

from mechtools import *

SOURCES = [0, 24, 36, 40, 41, 42, 43, 44, 45, 46, 47]
OUT = sys.argv[3] if len(sys.argv) > 3 else "runs/e58/data"
os.makedirs(OUT, exist_ok=True)

for s in range(int(sys.argv[1]), int(sys.argv[1]) + int(sys.argv[2])):
    if os.path.exists(f"{OUT}/shard_{s:03d}.safetensors"): continue
    path = hf_hub_download("eekay/looplens-acts", f"cache/shard_{s:03d}_out.safetensors", repo_type="dataset", local_dir="runs/e58/dl")
    with safe_open(path, "pt") as f:
        x = f.get_tensor("sources")[:, :, SOURCES].contiguous()  # [1024 docs, 16 positions, 11, d]
        keep = {"sources": x, "pos": f.get_tensor("pos"), "ids": f.get_tensor("ids")}
    save_file(keep, f"{OUT}/shard_{s:03d}.safetensors", metadata={"sources": json.dumps(SOURCES)})
    os.remove(path)
    print(f"shard {s}: {tuple(x.shape)} saved, download deleted", flush=True)
