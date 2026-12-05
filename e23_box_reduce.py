#%% E23 part 3, on the box after `python box_sup.py states <set> 16`: keep only the last-token states (all 48 visits) of runs/sup/<set>_states.safetensors, for the copy to Tav.
# Every prompt in arith2r and arith2s is plain text, so the other two positions add nothing the lenses read here.
#   python e23_box_reduce.py <set>
import json
import sys

from safetensors import safe_open
from safetensors.torch import save_file

name = sys.argv[1]
with safe_open(f"runs/sup/{name}_states.safetensors", "pt") as f:
    meta, states = f.metadata(), f.get_tensor("states")
save_file({"states": states.contiguous()}, f"runs/sup/{name}_last.safetensors", metadata=meta)
print(f"{name}_last:", tuple(states.shape), len(json.loads(meta["ids"])), "ids")
