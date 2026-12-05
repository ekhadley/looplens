#%% E104: an entry without the sum route, made from an E102 entry: its weights file without the gate, a2, rsg and the gen visits no route reads, on the Hub under e104/<name>/.
#   python e104_entry.py <E102 entry, e.g. e102ce> <name> ["<what the restart readers were trained on further>"]
# looped-lens-challenge/submission_e104afwp (made from submission_e102afwp by hand) holds the two-route main.py and lenses.py. For another name its folder is copied and the
# weights path and the readers' description are replaced. -> runs/e104/<name>/lens.safetensors, eekay/looplens-sup e104/<name>/lens.safetensors, looped-lens-challenge/submission_<name>/, entries/submission_<name>/
import glob
import re
import shutil
import sys

import huggingface_hub
from safetensors.torch import load_file, save_file

from mechtools import *

SRC, NAME = sys.argv[1], sys.argv[2]
REPO, PATH, BASE, DST = "eekay/looplens-sup", f"e104/{NAME}/lens.safetensors", "looped-lens-challenge/submission_e104afwp", f"looped-lens-challenge/submission_{NAME}"
KEEP = [f"{lens}.v{v}." for lens, visits in {"gen": (12, 24, 36, 44), "rsp": (26, 29), "rsw": (37, 38), "rsn": (39, 40)}.items() for v in visits]

api = huggingface_hub.HfApi(token=os.environ["HF_TOKEN"])
assert api.model_info(REPO).private, REPO
w = {k: v for k, v in load_file(f"runs/e102/{SRC}/lens.safetensors").items() if any(k.startswith(p) for p in KEEP)}
assert len(w) == 4 * 4 + 6 * 3, sorted(w)
os.makedirs(f"runs/e104/{NAME}", exist_ok=True)
save_file(w, f"runs/e104/{NAME}/lens.safetensors")
api.upload_file(path_or_fileobj=f"runs/e104/{NAME}/lens.safetensors", path_in_repo=PATH, repo_id=REPO, repo_type="model", commit_message=f"e104 {NAME}")
print(f"{green}uploaded {REPO}/{PATH}: {len(w)} tensors from runs/e102/{SRC}{endc}")

if DST != BASE:
    shutil.copytree(BASE, DST, ignore=shutil.ignore_patterns("__pycache__"))
    src = open(f"{DST}/main.py").read()
    line = next(l for l in src.split("\n") if l.startswith("    Each restart reader was then trained further: "))
    for a, b in [('"e104/e104afwp/lens.safetensors"', f'"{PATH}"'), (line, "    Each restart reader was then trained further: " + sys.argv[3])]:
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    open(f"{DST}/main.py", "w").write(src)
assert PATH in open(f"{DST}/main.py").read()
secrets = [l.split("=", 1)[1].strip().strip('"') for l in open(os.path.expanduser("~/.env")) if "=" in l and not l.startswith("#")]
for f in glob.glob(f"{DST}/**", recursive=True):
    if os.path.isfile(f):
        body = open(f, errors="ignore").read()
        assert not any(s and len(s) >= 8 and s in body for s in secrets), f"a value from ~/.env is in {f}"
        assert not re.search(r"hf_[A-Za-z0-9]{20,}", body), f
shutil.copytree(DST, f"entries/submission_{NAME}", ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True)
print(f"{green}{DST} (and entries/): no value from ~/.env in it{endc}")
