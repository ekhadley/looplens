#%% E85 inputs: data/e85/questions.jsonl (the rows of the five v10 harness runs, with their set) and data/e85/mean.safetensors (E82's fixed vectors, as scratch/synth_meanvec_ndif.py computes them).
import os, sys, json, random
import torch
from safetensors.torch import save_file
sys.path.insert(0, "looped-lens-challenge/submission_v10")
import lenses

rows = [q | {"set": s} for s in ("abc", "broad", "cand", "cand2", "shift") for q in map(json.loads, open(f"runs/s4_v9_{s}/rows.jsonl"))]
assert len({q["id"] for q in rows}) == len(rows)
with open("data/e85/questions.jsonl", "w") as f: f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in rows)
W = lenses.fetch("eekay/looplens-sup", "v9/lens.safetensors", token=os.environ["HF_TOKEN"])
crows = [json.loads(l) for l in open("data/clean.jsonl")]
random.Random(0).shuffle(crows)
fams = {"multihop": [], "typo": [], "readout": []}
for r in crows:
    if r["family"] in fams and len(fams[r["family"]]) < 150: fams[r["family"]].append(r["id"])
used = {i for ids in fams.values() for i in ids}
H = torch.stack([torch.load(f"acts/local/{i}.pt")[:, -1].float() for ids in fams.values() for i in ids])
M = {f"v{v}": torch.stack([lenses.restart(h, {x: W[f"rsg.v{v}.{x}"] for x in ("X", "Y", "z")}).float() - h for h in H[:, v]]).mean(0) for v in (37, 38, 39, 40)}
save_file(M, "data/e85/mean.safetensors")
print(len(rows), "questions;", sum(q["id"] in used for q in rows), "of them are among the 450 the vector was averaged over; norms", {k: round(v.norm().item()) for k, v in M.items()})
