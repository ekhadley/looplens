#%% E54: the state entering visit 44 at v5's read position (key cstates of eekay/looplens-acts e31/, E31's current rule) for gate44w-c's training sets, sliced out of the
# Hub files so that the gate can be retrained on Tav. Each full file is downloaded to runs/e54/hub_tmp, sliced and deleted.
#   python e54_slice.py   -> runs/e54/v44_<set>.safetensors (key x [n, 2304] bf16, metadata ids)
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file

from mechtools import *

SETS = ["train", "aritht", "aritht2", "v2a", "v2b", "v2c", "v2h", "e31tr"]
os.makedirs("runs/e54", exist_ok=True)
for s in SETS:
    out = f"runs/e54/v44_{s}.safetensors"
    if os.path.exists(out): continue
    path = hf_hub_download("eekay/looplens-acts", f"e31/{s}_states.safetensors", repo_type="dataset", local_dir="runs/e54/hub_tmp")
    with safe_open(path, "pt") as f:
        meta = f.metadata()
        x = f.get_slice("cstates")[:, 44].contiguous()
    save_file({"x": x}, out, metadata={"ids": meta["ids"]})
    os.remove(path)
    print(f"{green}{s}: {tuple(x.shape)} -> {out}{endc}", flush=True)
