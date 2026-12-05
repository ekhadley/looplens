#%% E43: untrained baselines for the harness (E40): the logit lens and the J-lens (jlens-final-fw160, mean estimator) at the starter's ten visits, each at two positions.
# looped-lens-challenge/submission_base reads all four in one NDIF pass per question and writes readouts_<variant>.jsonl:
#   logit-last, jlens-last   at the prompt's last token, as the starter reads (for a chat prompt that is <|message_model|>)
#   logit-app, jlens-app     at v5's position (for a chat prompt the appended <|content_text|>; the same token as -last for plain text)
#   python e43_baselines.py export          J at the starter's visits to the Hub (eekay/looplens-jlens jlens-final-fw160/starter.safetensors, keys v<visit>.J, fp16)
#   python e43_baselines.py split <set>     runs/<set>_base (harness.py make and run, on submission_base) -> runs/<set>_base_<variant>, one harness run per variant, ready for harness.py judge
#   python e43_baselines.py table <v5 run> <set> ...   pass counts per family: v5's harness run against the four baselines, from each run's table.jsonl
import shutil
import sys
from collections import defaultdict

from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file

from mechtools import *
from utils import STARTER_VISITS

STAGE = sys.argv[1]
VARIANTS = ["logit-last", "jlens-last", "logit-app", "jlens-app"]

if STAGE == "export":
    with safe_open(hf_hub_download("eekay/looplens-jlens", "jlens-final-fw160/jlens.safetensors"), "pt") as f:
        assert not set(STARTER_VISITS) & {18, 30}, "the states entering 18 and 30 are source 6"
        W = {f"v{v}.J": f.get_slice("J_mean")[v].half().contiguous() for v in STARTER_VISITS}  # source v is the state entering visit v
    save_file(W, "weights/jlens-starter.safetensors", metadata={"from": "jlens-final-fw160/jlens.safetensors J_mean, the state entering each visit, fp16"})
    HfApi().upload_file(path_or_fileobj="weights/jlens-starter.safetensors", path_in_repo="jlens-final-fw160/starter.safetensors", repo_id="eekay/looplens-jlens")
    print(f"{green}uploaded weights/jlens-starter.safetensors ({os.path.getsize('weights/jlens-starter.safetensors') / 1e6:.1f} MB), visits {STARTER_VISITS}{endc}")

if STAGE == "split":
    d = f"runs/{sys.argv[2]}_base"
    for v in VARIANTS:
        os.makedirs(f"{d}_{v}/out")
        for f in ("rows.jsonl", "questions.jsonl", "entry.json"): shutil.copy2(f"{d}/{f}", f"{d}_{v}/{f}")
        shutil.copytree(f"{d}/entry", f"{d}_{v}/entry")
        shutil.copy2(f"{d}/out/readouts_{v}.jsonl", f"{d}_{v}/out/readouts.jsonl")
    print(f"{green}{d}: {len(VARIANTS)} variants split{endc}")

if STAGE == "table":
    v5, sets = sys.argv[2], sys.argv[3:]
    for s, run in zip(sets, v5.split(",")):
        cell = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        for name, r in [("v5", run)] + [(v, f"{s}_base_{v}") for v in VARIANTS]:
            for x in map(json.loads, open(f"runs/{r}/table.jsonl")):
                cell[x["family"]][name][0] += bool(x["pass"])
                cell[x["family"]][name][1] += 1
        print(f"{cyan}{s}{endc}  " + "  ".join(f"{n:>10s}" for n in ["n", "v5"] + VARIANTS))
        for fam, c in cell.items():
            assert len({n for _, n in c.values()}) == 1, fam
            print(f"{fam:8s}  {c['v5'][1]:10d}  " + "  ".join(f"{c[n][0]:10d}" for n in ["v5"] + VARIANTS))
