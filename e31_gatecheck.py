#%% E31, box side: how often a gate (box_sup.py gate format) takes the new two-step items of data/e31tr.jsonl for two-step arithmetic, per render, range and shape, at both read rules.
# Reads only the gate's visit from runs/e31/train/runs/sup/e31tr{,sp}_states.safetensors.
#   python e31_gatecheck.py <gate file>
import json
import sys
from collections import defaultdict

import torch as t
from safetensors import safe_open

with safe_open(sys.argv[1], "pt") as f:
    W, c, names, cfg = f.get_tensor("W").float(), f.get_tensor("c").float(), json.loads(f.metadata()["groups"]), json.loads(f.metadata()["cfg"])
rows = [json.loads(l) for l in open("data/e31tr.jsonl")]
for tag in ["", "sp"]:
    with safe_open(f"runs/e31/train/runs/sup/e31tr{tag}_states.safetensors", "pt") as f:
        assert json.loads(f.metadata()["ids"]) == [q["id"] for q in rows]
        x = f.get_slice("cstates")[:, cfg["visit"]].float()
    fire = (((x * x.pow(2).mean(-1, keepdim=True).rsqrt()) @ W.T + c).argmax(-1) == names.index("arith2")).tolist()
    for key in ["render", "range", "kind"]:
        by = defaultdict(list)
        for q, y in zip(rows, fire):
            if q["source"] == "e31" or key == "range": by[q["fmt"] if key == "render" else q["range"] if key == "range" else q["groups"]["kind"]].append(y)
        print(f"{sys.argv[1]} rule {'space' if tag else 'current'} by {key}: " + ", ".join(f"{k!r} {sum(v)}/{len(v)}" for k, v in sorted(by.items(), key=lambda kv: sum(kv[1]) / len(kv[1]))[:14]), flush=True)
