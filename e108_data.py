#%% E108, Tav side: the row files of the recipe arms and the entry's restart lines in the box trainer's format.
#   python e108_data.py -> data/e108c300_tr.jsonl (data/e107_tr.jsonl with at most 300 training rows per kind), data/e108all_tr.jsonl (every training row of data/e102_tr.jsonl of at most
#   240 tokens, with e107's held-out rows), their _targets.json, and runs/e108/entry.safetensors (submission_e105fill's nine restart lines as one reader at visits 26-29 and 37-41).
import random
from collections import Counter, defaultdict

from safetensors.torch import load_file, save_file

from mechtools import *

from utils import tok, write_questions

LONG = 240
e107 = [json.loads(l) for l in open("data/e107_tr.jsonl")]
targets = json.load(open("data/e102_targets.json")) | json.load(open("data/e107_targets.json"))
sel = [q for q in e107 if q["split"] == "sel"]
random.seed(0)
per = defaultdict(list)
for q in e107:
    if q["split"] != "sel": per[q["e55kind"]].append(q)
all_tr = [q for q in map(json.loads, open("data/e102_tr.jsonl")) if q["split"] != "sel" and len(tok(q["model_input"], add_special_tokens=False)["input_ids"]) <= LONG]
for name, tr in (("e108c300", [q for qs in per.values() for q in (qs if len(qs) <= 300 else random.sample(qs, 300))]), ("e108all", all_tr)):
    out = tr + sel
    assert len({q["id"] for q in out}) == len(out)
    write_questions(f"data/{name}_tr.jsonl", out)
    json.dump({q["id"]: targets[q["id"]] for q in out}, open(f"data/{name}_targets.json", "w"))
    c = Counter(q["e55kind"] for q in tr)
    print(f"{green}data/{name}_tr.jsonl: {len(tr)} training rows, {len(sel)} held out{endc}\n" + ", ".join(f"{k} {n}" for k, n in sorted(c.items())))

w = load_file("runs/e105/e105fill/lens.safetensors")
LINES = [("rsp", 26), ("rsq", 27), ("rsd", 28), ("rsp", 29), ("rsw", 37), ("rsw", 38), ("rsn", 39), ("rsn", 40), ("rsm", 41)]
os.makedirs("runs/e108", exist_ok=True)
save_file({k: t.stack([w[f"{r}.v{v}.{k}"].float() for r, v in LINES]) for k in ("X", "Y", "z")}, "runs/e108/entry.safetensors", metadata={"visits": json.dumps([v for _, v in LINES])})
print(f"{green}runs/e108/entry.safetensors: {LINES}{endc}")
