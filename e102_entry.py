#%% E102: a submission folder made from looped-lens-challenge/submission_v11m with its chat-route and plain-route restart readers replaced; the weights go to eekay/looplens-sup under e102/<name>/.
#   python e102_entry.py <name> "<what the readers were trained on>" <rsp reader> <rsg reader> <rsn reader>     a reader is a box file stem, runs/e96/box/*/<reader>.safetensors with its .json
# A box reader file holds X [n, hidden, 16], Y [n, 16, hidden], z [n, hidden] for the visits in its .json. The new folder reads rsp 26, 29, rsw 37, 38 and rsn 39, 40 on the chat and plain routes.
# rsw is a new name, so that the sum route keeps v11m's rsg at 37 to 40 (e96_lineup.py, which scored these lineups, leaves the sum route as it is). Every other key is v11m's.
# Checks: the replaced keys differ from v11m's and have its shapes, the Hub repo is private, and no value from ~/.env is in the folder. -> looped-lens-challenge/submission_<name>/, entries/submission_<name>/
import glob
import shutil
import sys

import huggingface_hub
from safetensors.torch import load_file, save_file

from mechtools import *

NAME, DESC, READERS = sys.argv[1], sys.argv[2], dict(zip(("rsp", "rsw", "rsn"), sys.argv[3:6]))
SLOTS = {"rsp": [26, 29], "rsw": [37, 38], "rsn": [39, 40]}
OLD = {"rsp": "rsp", "rsw": "rsg", "rsn": "rsn"}  # the v11m key each new slot takes the place of, for the shape check
REPO, PATH = "eekay/looplens-sup", f"e102/{NAME}/lens.safetensors"
SRC, DST = "looped-lens-challenge/submission_v11m", f"looped-lens-challenge/submission_{NAME}"
assert not os.path.exists(DST), DST

api = huggingface_hub.HfApi(token=os.environ["HF_TOKEN"])
assert api.model_info(REPO).private, REPO
w = load_file(huggingface_hub.hf_hub_download(REPO, "e87/v11m/lens.safetensors", token=os.environ["HF_TOKEN"]))
for slot, reader in READERS.items():
    f = glob.glob(f"runs/e96/box/*/{reader}.safetensors")
    assert len(f) == 1, (reader, f)
    r, visits = load_file(f[0]), json.load(open(f[0].replace(".safetensors", ".json")))["visits"]
    for v in SLOTS[slot]:
        for k in ("X", "Y", "z"):
            new, old = r[k][visits.index(v)].half(), w[f"{OLD[slot]}.v{v}.{k}"]
            assert new.shape == old.shape and old.dtype == t.float16, (slot, v, k, new.shape, old.shape, old.dtype)
            assert k == "z" or (new.float() - old.float()).abs().max() > 0, f"{slot}.v{v}.{k} is v11m's"
            w[f"{slot}.v{v}.{k}"] = new.contiguous()
    print(f"{slot} {SLOTS[slot]}: {reader} ({f[0]}, visits {visits})")
os.makedirs(f"runs/e102/{NAME}", exist_ok=True)
save_file(w, f"runs/e102/{NAME}/lens.safetensors")
api.upload_file(path_or_fileobj=f"runs/e102/{NAME}/lens.safetensors", path_in_repo=PATH, repo_id=REPO, repo_type="model", commit_message=f"e102 {NAME}")
print(f"{green}uploaded {REPO}/{PATH}: {len(w)} tensors{endc}")

shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns("__pycache__"))
src = open(f"{DST}/main.py").read()
edits = [
    ('WEIGHTS = ("eekay/looplens-sup", "e87/v11m/lens.safetensors")  # keys <lens>.v<visit>.A, .B, .b, .alpha for gen and a2, <lens>.v<visit>.X, .Y, .z for rsg, rsn and rsp, and gate.W, gate.c',
     f'WEIGHTS = ("eekay/looplens-sup", "{PATH}")  # keys <lens>.v<visit>.A, .B, .b, .alpha for gen and a2, <lens>.v<visit>.X, .Y, .z for rsg, rsn, rsp and rsw, and gate.W, gate.c', 1),
    ('("rsg", 37), ("rsg", 38), ("rsn", 39)', '("rsw", 37), ("rsw", 38), ("rsn", 39)', 2),
    ('RESTART_LENSES = ("rsg", "rsn", "rsp")', 'RESTART_LENSES = ("rsg", "rsn", "rsp", "rsw")', 1),
    ("    rsp   the same as rsn, trained to edit the state on the second of the three passes through the looped layers (visits 26 and 29),\n          so the whole third pass and the last layers run on from the edited state\n",
     "    rsp   the same as rsn, trained to edit the state on the second of the three passes through the looped layers (visits 26 and 29),\n          so the whole third pass and the last layers run on from the edited state\n"
     f"    rsw   a restart reader of rsg's form at visits 37 and 38 on the chat and plain routes (the sum route reads rsg there). rsw, rsn and rsp are\n          warm-started from rsg, rsn and rsp and retrained with {DESC} (E96, E102)\n", 1),
    ("Five readers, each trained to name a different thing:", "Six readers, each trained to name a different thing:", 1),
]
for a, b, n in edits:
    assert src.count(a) == n, (a[:60], src.count(a))
    src = src.replace(a, b)
open(f"{DST}/main.py", "w").write(src)
secrets = [l.split("=", 1)[1].strip().strip('"') for l in open(os.path.expanduser("~/.env")) if "=" in l and not l.startswith("#")]
for f in glob.glob(f"{DST}/**", recursive=True):
    if os.path.isfile(f):
        body = open(f, errors="ignore").read()
        assert not any(s and len(s) >= 8 and s in body for s in secrets), f"a value from ~/.env is in {f}"
        assert not re.search(r"hf_[A-Za-z0-9]{20,}", body), f
shutil.copytree(DST, f"entries/submission_{NAME}", ignore=shutil.ignore_patterns("__pycache__"))
print(f"{green}{DST} (and entries/): no value from ~/.env in it{endc}")
