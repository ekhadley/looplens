#%% E110, E112: the weights of looped-lens-challenge/submission_<name>, one lineup for every prompt: submission_e105fill's ten lines (the board entry's six restart lines, three more, gen 44)
# with the lines at NEW's visits replaced by the reader trained from scratch on every kind (the final file of e110_tr.py or e112_tr.py; run a is rsa, run b is rsb).
#   python e110_entry.py <name>    -> runs/<exp>/<name>/lens.safetensors, eekay/looplens-sup <exp>/<name>/lens.safetensors, entries/submission_<name>/
#   <name> is <exp><layout>: exp e110 or e112 (whose final reader); layout j, the final reader on all but 37 and 38, which stay rsw, or k, the final reader at 27, 28 and 41,
#   the slots that are not the board entry's.
# main.py of the folder is written by hand (submission_e105fill's with these lines); lenses.py and questions.py are submission_e105fill's.
import glob
import shutil
import sys

import huggingface_hub
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from mechtools import *

name = sys.argv[1]
LAYOUT = {"j": {26: "rsa", 27: "rsb", 28: "rsa", 29: "rsb", 39: "rsa", 40: "rsb", 41: "rsa"}, "k": {27: "rsb", 28: "rsa", 41: "rsa"}}
EXP, NEW = name[:4], LAYOUT[name[4]]  # the experiment whose final reader it is, and visit -> that reader's run read there
BOX = {"e110": "runs/e110_dl/e110/box/e110f", "e112": "runs/e112_dl/e112/box/e112f"}[EXP]
FILES = {"rsa": (f"{BOX}-a-r16.safetensors", [26, 28, 37, 39, 41]), "rsb": (f"{BOX}-b-r16.safetensors", [27, 29, 38, 40])}  # run -> its box file, the visits the file holds
REPO, PATH, DST = "eekay/looplens-sup", f"{EXP}/{name}/lens.safetensors", f"looped-lens-challenge/submission_{name}"
line = lambda k: (k.split(".")[0], int(k.split(".")[1][1:]))  # a key's (reader, visit)

api = huggingface_hub.HfApi(token=os.environ["HF_TOKEN"])
assert api.model_info(REPO).private, REPO
old = load_file("runs/e105/e105fill/lens.safetensors")
w = {k: v for k, v in old.items() if line(k)[1] not in NEW}
for reader, (f, visits) in FILES.items():
    assert json.loads(safe_open(f, "pt").metadata()["visits"]) == visits, f
    r = load_file(f)
    for v in [v for v, n in NEW.items() if n == reader]:
        for k in ("X", "Y", "z"):
            w[f"{reader}.v{v}.{k}"] = r[k][visits.index(v)].half().contiguous()
            assert w[f"{reader}.v{v}.{k}"].shape == old[f"rsp.v26.{k}"].shape
assert len(w) == 4 + 9 * 3 and len({line(k)[1] for k in w}) == 10, sorted(w)
os.makedirs(f"runs/{EXP}/{name}", exist_ok=True)
save_file(w, f"runs/{EXP}/{name}/lens.safetensors")
api.upload_file(path_or_fileobj=f"runs/{EXP}/{name}/lens.safetensors", path_in_repo=PATH, repo_id=REPO, repo_type="model", commit_message=name)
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
