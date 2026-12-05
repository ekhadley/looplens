#%% E105: the weights of looped-lens-challenge/submission_e105fill, submission_e104afwp with one lineup for every prompt: its six restart lines and gen 44, and three more
# restart lines in the slots that gen 12, 24 and 36 held (rsq 27: v11m's pass-2 reader rsg-e87p2; rsd 28 and rsm 41: E102's arm D readers e102d-p and e102d-n).
#   python e105_entry.py    -> runs/e105/e105fill/lens.safetensors, eekay/looplens-sup e105/e105fill/lens.safetensors, entries/submission_e105fill/
# main.py, lenses.py and questions.py of the folder are written by hand (lenses.py and questions.py are submission_e104afwp's).
import glob
import shutil

import huggingface_hub
from safetensors.torch import load_file, save_file

from mechtools import *

REPO, PATH, DST = "eekay/looplens-sup", "e105/e105fill/lens.safetensors", "looped-lens-challenge/submission_e105fill"
NEW = {"rsq": ("runs/e87/rsg-e87p2-r16.safetensors", [26, 27, 28, 29], 27), "rsd": ("runs/e96/box/box_e102d-p/e102d-p-r16.safetensors", [26, 27, 28, 29], 28),
       "rsm": ("runs/e96/box/box_e102d-n/e102d-n-r16.safetensors", [37, 38, 39, 40, 41], 41)}  # reader -> its box file, the visits the file holds in order, the visit read

api = huggingface_hub.HfApi(token=os.environ["HF_TOKEN"])
assert api.model_info(REPO).private, REPO
old = load_file("runs/e104/e104afwp/lens.safetensors")
w = {k: v for k, v in old.items() if not k.startswith(("gen.v12.", "gen.v24.", "gen.v36."))}
v11m = load_file(huggingface_hub.hf_hub_download(REPO, "e87/v11m/lens.safetensors", token=os.environ["HF_TOKEN"]))
for name, (f, visits, v) in NEW.items():
    r = load_file(f)
    assert len(r["X"]) == len(visits), (f, r["X"].shape)
    if name == "rsq":  # the file has no list of its visits: its first and last maps are v11m's rsp at 26 and 29
        assert all((r[k][i].half() == v11m[f"rsp.v{u}.{k}"]).all() for k in ("X", "Y", "z") for i, u in ((0, 26), (3, 29)))
    else:
        assert json.load(open(f.replace(".safetensors", ".json")))["visits"] == visits
    for k in ("X", "Y", "z"):
        w[f"{name}.v{v}.{k}"] = r[k][visits.index(v)].half().contiguous()
        assert w[f"{name}.v{v}.{k}"].shape == old[f"rsp.v26.{k}"].shape
assert len(w) == 4 + 9 * 3, sorted(w)
os.makedirs("runs/e105/e105fill", exist_ok=True)
save_file(w, "runs/e105/e105fill/lens.safetensors")
api.upload_file(path_or_fileobj="runs/e105/e105fill/lens.safetensors", path_in_repo=PATH, repo_id=REPO, repo_type="model", commit_message="e105 e105fill")
print(f"{green}uploaded {REPO}/{PATH}: {sorted({k.rsplit('.', 1)[0] for k in w})}{endc}")

assert PATH in open(f"{DST}/main.py").read()
secrets = [l.split("=", 1)[1].strip().strip('"') for l in open(os.path.expanduser("~/.env")) if "=" in l and not l.startswith("#")]
for f in glob.glob(f"{DST}/**", recursive=True):
    if os.path.isfile(f):
        body = open(f, errors="ignore").read()
        assert not any(s and len(s) >= 8 and s in body for s in secrets), f"a value from ~/.env is in {f}"
        assert not re.search(r"hf_[A-Za-z0-9]{20,}", body), f
shutil.copytree(DST, f"entries/submission_e105fill", ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True)
print(f"{green}{DST} (and entries/): no value from ~/.env in it{endc}")
