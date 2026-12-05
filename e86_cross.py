#%% E86: the stored-state lineup at <|message_model|> (runs/e86_mm_lofo, gpt-6-luna) against v10 and v8_plain on NDIF (gpt-6-luna), question by question, and by the model's own commitment.
#   python e86_cross.py    -> runs/e86/cross.json
import json

from mechtools import *

from e86_map import REQUEST, questions

Q = questions()
mm = {r["id"]: bool(r["pass"]) for r in map(json.loads, open("runs/e86_mm_lofo/results.jsonl"))}
def entry(tag: str) -> dict:
    return {r["id"]: bool(r["pass"]) for run in (f"evr_um_{tag}", f"evr_umgen_{tag}", f"e84_{tag}") for r in map(json.loads, open(f"runs/{run}/table.jsonl")) if r["id"] in mm}
v10, v8p = entry("v10"), entry("v8_plain")
out = {}
print(f"{bold}{'family':8s} {'n':>4s} {'v8_plain':>9s} {'mm lineup':>10s} {'v10':>5s} {'both':>5s} {'mm only':>8s} {'v10 only':>9s} {'neither':>8s} {'either':>7s}   mm lineup where the model\'s reply names the gold, and where it does not{endc}")
for f in REQUEST:
    ids = [i for i in mm if Q[i]["family"] == f]
    a, b = np.array([mm[i] for i in ids]), np.array([v10[i] for i in ids])
    c = [Q[i].get("commit") for i in ids]
    by = {k: [int(sum(x for x, y in zip(a, c) if y is k)), sum(y is k for y in c)] for k in (True, False)}
    out[f] = {"n": len(ids), "v8_plain": int(sum(v8p[i] for i in ids)), "mm": int(a.sum()), "v10": int(b.sum()), "both": int((a & b).sum()), "mm_only": int((a & ~b).sum()), "v10_only": int((~a & b).sum()), "neither": int((~a & ~b).sum()), "commit": by[True], "no_commit": by[False]}
    o = out[f]
    print(f"{f:8s} {o['n']:4d} {o['v8_plain']:9d} {o['mm']:10d} {o['v10']:5d} {o['both']:5d} {o['mm_only']:8d} {o['v10_only']:9d} {o['neither']:8d} {o['n'] - o['neither']:7d}   {by[True][0]}/{by[True][1]}  {by[False][0]}/{by[False][1]}")
json.dump(out, open("runs/e86/cross.json", "w"), indent=1)

# the entry without restart lines if a probe on the state chose the position (e86_gate.py, each family routed by a probe trained on the other families): a routed question is read by the
# lineup at <|message_model|>, the others as v8_plain reads them. S_new is the mean over the ten families; the four families that are not chat requests keep v8_plain's rates.
routed, score = json.load(open("runs/e86/gate.json"))["routed"], json.load(open("runs/e84_score.json"))["entries"]
rate = {f: float(np.mean([mm[i] if routed[i] else v8p[i] for i in mm if Q[i]["family"] == f])) for f in REQUEST}
oracle = {f: out[f]["mm"] / out[f]["n"] for f in REQUEST}
rest = {f: score["v8_plain"]["rates"][f] for f in ("g-art", "g-mlt", "g-held", "g-poem")}
s_new = {"v8_plain": score["v8_plain"]["S_new"], "probe": float(np.mean(list((rate | rest).values()))), "oracle": float(np.mean(list((oracle | rest).values()))), "v10": score["v10"]["S_new"], "base-jlens-last": score["base-jlens-last"]["S_new"]}
print("with the probe's routing: " + "  ".join(f"{f} {x:.3f}" for f, x in rate.items()))
print("S_new: " + "  ".join(f"{k} {v:.3f}" for k, v in s_new.items()))
json.dump(out | {"probe_routed_rate": rate, "S_new": s_new}, open("runs/e86/cross.json", "w"), indent=1)
