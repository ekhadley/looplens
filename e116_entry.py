#%% E116: the weights of looped-lens-challenge/submission_<name>, an entry with two lineups chosen per prompt: a two-step fact sentence is read with
# submission_e112j's ten lines (its readers rsa and rsb are fa and fb here), any other prompt with submission_e115k's (its rsa and rsb are na and nb). rsw and gen are in both.
#   python e116_entry.py <name>    -> runs/e116/<name>/lens.safetensors, eekay/looplens-sup e116/<name>/lens.safetensors, entries/submission_<name>/
#   e116r takes plain text that opens with "Fact:" for such a sentence, e116g that or what a linear detector on the state entering visit 44 marks,
#   e116d what the detector marks and nothing else
#   (gate.W, gate.c: e116_box_gate.py's file in runs/e115_dl/e115/box, with GATE_SHIFT added to the margin).
# main.py of the folder is written by hand (submission_e115k's with ROUTES); lenses.py and questions.py are submission_e115k's, with lenses.gate for e116g and e116d.
import ast
import glob
import shutil
import sys

import huggingface_hub
from safetensors.torch import load_file, save_file

from mechtools import *

name = sys.argv[1]
GATE_SHIFT = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0  # added to the detector's margin for a two-step fact sentence
GATED = ("e116g", "e116d")  # the entries that hold the detector
REPO, PATH, DST = "eekay/looplens-sup", f"e116/{name}/lens.safetensors", f"looped-lens-challenge/submission_{name}"
api = huggingface_hub.HfApi(token=os.environ["HF_TOKEN"])
assert api.model_info(REPO).private, REPO
fetch = lambda p: load_file(huggingface_hub.hf_hub_download(REPO, p, token=os.environ["HF_TOKEN"]))
rename = lambda w, names: {".".join([names.get(k.split(".")[0], k.split(".")[0])] + k.split(".")[1:]): v for k, v in w.items()}
j, k = rename(fetch("e112/e112j/lens.safetensors"), {"rsa": "fa", "rsb": "fb"}), rename(fetch("e115/e115k/lens.safetensors"), {"rsa": "na", "rsb": "nb"})
assert all((j[key] == k[key]).all() for key in j.keys() & k.keys()), "a reader the two entries share differs"
w = j | k
if name in GATED:
    g = load_file("runs/e115_dl/e115/box/e116_gate.safetensors")
    w |= {"gate.W": g["W"], "gate.c": g["c"] + t.tensor([0.0, GATE_SHIFT])}
main = open(f"{DST}/main.py").read()
routes = ast.literal_eval(main.split("ROUTES = ")[1].split("\nRESTART")[0])
need = {f"{r}.v{v}.{x}" for lines in routes.values() for r, v in lines for x in (("A", "B", "b", "alpha") if r == "gen" else ("X", "Y", "z"))}
assert need | ({"gate.W", "gate.c"} if name in GATED else set()) == set(w), (need - set(w), set(w) - need)
os.makedirs(f"runs/e116/{name}", exist_ok=True)
save_file(w, f"runs/e116/{name}/lens.safetensors")
api.upload_file(path_or_fileobj=f"runs/e116/{name}/lens.safetensors", path_in_repo=PATH, repo_id=REPO, repo_type="model", commit_message=name)
print(f"{green}uploaded {REPO}/{PATH}: {len(w)} tensors; shared by both routes: {sorted({key.rsplit('.', 1)[0] for key in j.keys() & k.keys()})}{endc}")

assert PATH in main
secrets = [l.split("=", 1)[1].strip().strip('"') for l in open(os.path.expanduser("~/.env")) if "=" in l and not l.startswith("#")]
for f in glob.glob(f"{DST}/**", recursive=True):
    if os.path.isfile(f):
        body = open(f, errors="ignore").read()
        assert not any(s and len(s) >= 8 and s in body for s in secrets), f"a value from ~/.env is in {f}"
        assert not re.search(r"hf_[A-Za-z0-9]{20,}", body), f
shutil.copytree(DST, f"entries/submission_{name}", ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True)
print(f"{green}{DST} (and entries/): no value from ~/.env in it{endc}")
