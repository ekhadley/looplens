#%% E31: the new two-step arithmetic lenses and their gates to the private repo eekay/looplens-sup, one folder per lens:
#   <name>/all_visits.safetensors (A, B, b, alpha at all 48 visits, fp32, as box_sup.py train writes them) and all_visits.json (config and training log),
#   <name>/lens.safetensors (visits 42-47 in fp16 as v<visit>.A/.B/.b/.alpha, and gate.W, gate.c of the gate retrained at the same read rule; metadata gate_groups),
#   <name>/gate.json (the gate's config and groups).
#   python e31_export.py <box run> <hub name> <gate>    e.g. e31w-s sup-logit-a2wsptr119318-r256o gate44w-s
import sys

from huggingface_hub import HfApi
from safetensors import safe_open
from safetensors.torch import save_file

from mechtools import *

run, name, gate = sys.argv[1:4]
VISITS = list(range(42, 48))
out = {}
with safe_open(f"runs/sup/{run}.safetensors", "pt") as f:
    P = {k: f.get_tensor(k) for k in ("A", "B", "b", "alpha")}
for v in VISITS:
    out |= {f"v{v}.A": P["A"][v].half().contiguous(), f"v{v}.B": P["B"][v].half().contiguous(), f"v{v}.b": P["b"][v].half().contiguous(), f"v{v}.alpha": P["alpha"][v].reshape(1).half()}
with safe_open(f"runs/sup/{gate}.safetensors", "pt") as f:
    out |= {"gate.W": f.get_tensor("W").contiguous(), "gate.c": f.get_tensor("c").contiguous()}
    gmeta = f.metadata()
os.makedirs(f"runs/e31/{name}", exist_ok=True)
save_file(out, f"runs/e31/{name}/lens.safetensors", metadata={"visits": json.dumps(VISITS), "gate": gate, "gate_groups": gmeta["groups"], "box_run": run})
json.dump({"cfg": json.loads(gmeta["cfg"]), "groups": json.loads(gmeta["groups"])}, open(f"runs/e31/{name}/gate.json", "w"))
api = HfApi()
api.create_repo("eekay/looplens-sup", private=True, exist_ok=True)
for local_path, remote in [(f"runs/sup/{run}.safetensors", "all_visits.safetensors"), (f"runs/sup/{run}.json", "all_visits.json"), (f"runs/e31/{name}/lens.safetensors", "lens.safetensors"), (f"runs/e31/{name}/gate.json", "gate.json")]:
    api.upload_file(path_or_fileobj=local_path, path_in_repo=f"{name}/{remote}", repo_id="eekay/looplens-sup")
    print(f"{green}uploaded {local_path} ({os.path.getsize(local_path) / 1e6:.0f} MB) to eekay/looplens-sup/{name}/{remote}{endc}", flush=True)
