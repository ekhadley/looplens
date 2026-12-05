#%% E115: the weights of looped-lens-challenge/submission_<name>: submission_e112k's lineup (the board entry's six restart lines and gen 44) with the three other lines
# read by E112's final recipe trained at other edit visits (run a at 34 and 36, b at 33 and 35, c at 43 and 45, d at 42 and 46; runs/e115_dl/e115/box).
#   python e115_entry.py <name> <visit> <visit> <visit>    -> runs/e115/<name>/lens.safetensors, eekay/looplens-sup e115/<name>/lens.safetensors, entries/submission_<name>/
#   e115k is 34, 35, 36; e115c has lines after visit 41, which run only the model's last layers on the edited state.
# main.py of the folder is written by hand (submission_e112k's with these lines); lenses.py and questions.py are submission_e112k's.
import glob
import shutil
import sys

import huggingface_hub
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from mechtools import *

name = sys.argv[1]
FILES = {f"rs{x}": (f"runs/e115_dl/e115/box/e115-{x}-r16.safetensors", visits) for x, visits in [("a", [34, 36]), ("b", [33, 35]), ("c", [43, 45]), ("d", [42, 46])]}  # run -> its box file, the visits the file holds
NEW = {v: next(r for r, (_, visits) in FILES.items() if v in visits) for v in map(int, sys.argv[2:])}  # visit -> the run read there
REPO, PATH, DST = "eekay/looplens-sup", f"e115/{name}/lens.safetensors", f"looped-lens-challenge/submission_{name}"
line = lambda k: (k.split(".")[0], int(k.split(".")[1][1:]))  # a key's (reader, visit)

api = huggingface_hub.HfApi(token=os.environ["HF_TOKEN"])
assert api.model_info(REPO).private, REPO
old = load_file(huggingface_hub.hf_hub_download(REPO, "e112/e112k/lens.safetensors", token=os.environ["HF_TOKEN"]))
w = {k: v for k, v in old.items() if line(k)[0] not in ("rsa", "rsb")}
for reader, (f, visits) in FILES.items():
    if reader not in NEW.values(): continue
    assert json.loads(safe_open(f, "pt").metadata()["visits"]) == visits, f
    r = load_file(f)
    for v in [v for v, n in NEW.items() if n == reader]:
        for k in ("X", "Y", "z"):
            w[f"{reader}.v{v}.{k}"] = r[k][visits.index(v)].half().contiguous()
            assert w[f"{reader}.v{v}.{k}"].shape == old[f"rsp.v26.{k}"].shape
assert len(w) == 4 + 9 * 3 and len({line(k)[1] for k in w}) == 10, sorted(w)
os.makedirs(f"runs/e115/{name}", exist_ok=True)
save_file(w, f"runs/e115/{name}/lens.safetensors")
api.upload_file(path_or_fileobj=f"runs/e115/{name}/lens.safetensors", path_in_repo=PATH, repo_id=REPO, repo_type="model", commit_message=name)
print(f"{green}uploaded {REPO}/{PATH}: {sorted({line(k) for k in w}, key=lambda x: x[1])}{endc}")

main = open(f"{DST}/main.py").read()
assert PATH in main and "LINES = " + str(sorted({line(k) for k in w}, key=lambda x: x[1])).replace("'", '"') in main
secrets = [l.split("=", 1)[1].strip().strip('"') for l in open(os.path.expanduser("~/.env")) if "=" in l and not l.startswith("#")]
for f in glob.glob(f"{DST}/**", recursive=True):
    if os.path.isfile(f):
        body = open(f, errors="ignore").read()
        assert not any(s and len(s) >= 8 and s in body for s in secrets), f"a value from ~/.env is in {f}"
        assert not re.search(r"hf_[A-Za-z0-9]{20,}", body), f
shutil.copytree(DST, f"entries/submission_{name}", ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True)
print(f"{green}{DST} (and entries/): no value from ~/.env in it{endc}")
