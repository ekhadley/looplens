# Overlap of each eval family with the training sets of v10's parts: exact prompt, same kind, same task_type, gold seen as a training gold of the same task_type.
import json
from collections import defaultdict

TRAIN = ["v2a", "v2b", "v2c", "v2h", "e55tr", "train", "aritht", "e62tr"]
prompts, kinds, tts, gold_tt, golds = set(), set(), set(), set(), set()
for f in TRAIN:
    for l in open(f"data/{f}.jsonl"):
        r = json.loads(l)
        prompts.add(r["prompt"].strip().lower()); kinds.add((r.get("groups") or {}).get("kind")); tts.add(r.get("task_type"))
        gold_tt.add((r.get("task_type"), str(r["intermediate"]).lower())); golds.add(str(r["intermediate"]).lower())
print(f"training: {len(prompts)} prompts, {len(kinds)} kinds, {len(tts)} task types, {len(golds)} golds")
print(f"{'set':8s} {'family':22s} {'n':>4s} {'prompt':>6s} {'kind':>5s} {'ttype':>5s} {'gold+tt':>7s} {'gold':>5s}")
for s in ["clean", "broad", "cand", "cand2", "shift", "e62_chain", "um", "umgen", "chatwrap"]:
    fam = defaultdict(list)
    for l in open(f"data/{s}.jsonl"):
        r = json.loads(l); fam[r["family"] + (":" + r["source"] if s == "clean" else "")].append(r)
    for f, rs in sorted(fam.items()):
        n = len(rs)
        c = [sum(r["prompt"].strip().lower() in prompts for r in rs), sum((r.get("groups") or {}).get("kind") in kinds for r in rs), sum(r.get("task_type") in tts for r in rs),
             sum((r.get("task_type"), str(r["intermediate"]).lower()) in gold_tt for r in rs), sum(str(r["intermediate"]).lower() in golds for r in rs)]
        print(f"{s:8s} {f:22s} {n:4d} " + " ".join(f"{x / n:{w}.2f}" for x, w in zip(c, (6, 5, 5, 7, 5))))
