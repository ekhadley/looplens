#%% E52: v7 (looped-lens-challenge/submission_v7) against v5 (submission_v5_rsa2), both on NDIF through harness.py and judged with gpt-6-luna.
#   python e52_compare.py redraw <run> [families...]   a second gpt-6-luna draw of a judged run's readouts, in runs/e52_draw2_<run>/ (results.jsonl)
#   python e52_compare.py table                        the paired table per family, the A/B/C readout check, well-formedness, rule counts and NDIF times; runs/e52_compare.json
import json
import os
import re
import sys
from collections import Counter, defaultdict

from transformers import AutoTokenizer

from mechtools import *

sys.argv += [""] if len(sys.argv) < 2 else []
sys.path.append("looped-lens-challenge/final-evals")
from lens_eval import data
from lens_eval.run import evaluate

# (v7 run, v5 run) per set; a family is compared on the questions both runs have
PAIRS = {"A/B/C stand-ins": [("e52_v7_abc", r) for r in ("e48_v5A", "e48_v5B", "e48_v5C")], "cand": [("e52_v7_cand", "cand_v5-rsa2_ndif")], "cand2": [("e52_v7_cand2", "cand2_v5")],
         "shift": [("e52_v7_shift", "shift_v5")], "broad": [("e52_v7_broad", "broad_v5-rsa2_ndif")], "clean": [("e52_v7_clean", "e52_v5_clean")], "renders": [("e52_v7_render", "e52_v5_render")],
         "variant": [("e52_var", "e52_v5_render"), ("e52_var", "cand2_v5"), ("e52_var", "shift_v5")]}
NOISY = ("mlh", "mlt", "typoh", "typo")  # families judged twice

def passes(run: str, draw2: bool = False) -> dict:
    path = f"runs/e52_draw2_{run}/results.jsonl" if draw2 else f"runs/{run}/results.jsonl"
    return {r["id"]: r["pass"] for r in map(json.loads, open(path))} if os.path.exists(path) else {}

def readouts(run: str) -> dict:
    return {r["id"]: r["readouts"] for r in map(json.loads, open(f"runs/{run}/out/readouts.jsonl"))}

def timing(run: str) -> list:
    """[(queue s, run s)] per NDIF request, from nnsight's status lines in the run's log."""
    secs = lambda t: sum(float(x[:-1]) * {"m": 60, "s": 1, "h": 3600}[x[-1]] for x in t.split())
    last = defaultdict(dict)
    for m in re.finditer(r"\[(\w{32})\] (\w+)\s+\(([^)]*)\)", open(f"logs/h_{run}.log").read()):
        last[m.group(1)][m.group(2)] = secs(m.group(3))
    return [(s.get("QUEUED", 0), s.get("RUNNING", 0)) for s in last.values() if "COMPLETED" in s]

if sys.argv[1] == "redraw":
    run, fams = sys.argv[2], sys.argv[3:]
    qs = {i: q for i, q in data.read_questions(f"runs/{run}/rows.jsonl").items() if not fams or q["family"] in fams}
    got = readouts(run)
    evaluate([{"id": i, "readouts": got[i]} for i in qs], name=f"e52_draw2_{run}", model="gpt-6-luna", questions=qs, out_dir=f"runs/e52_draw2_{run}")

if sys.argv[1] == "table":
    out = {"families": [], "abc": {}, "formed": {}, "timing": {}}
    print(f"{'set':16s} {'family':10s} {'n':>4s} {'v5':>4s} {'v7':>4s} {'v5only':>6s} {'v7only':>6s}   second draws: v5 v7, and on questions where each entry's two draws agree")
    for s, pairs in PAIRS.items():
        for a, b in pairs:
            fa = {q["id"]: q["family"] for q in map(json.loads, open(f"runs/{a}/rows.jsonl"))}
            fb = {q["id"]: q["family"] for q in map(json.loads, open(f"runs/{b}/rows.jsonl"))}
            pa, pb, pa2, pb2 = passes(a), passes(b), passes(a, True), passes(b, True)
            for fam in dict.fromkeys(fa.values()):
                ids = [i for i in fa if fa[i] == fam and fb.get(i) == fam]
                if not ids: continue
                row = {"set": s, "v7run": a, "v5run": b, "family": fam, "n": len(ids), "v5": sum(pb[i] for i in ids), "v7": sum(pa[i] for i in ids),
                       "v5only": sum(pb[i] and not pa[i] for i in ids), "v7only": sum(pa[i] and not pb[i] for i in ids)}
                extra = ""
                if all(i in pa2 and i in pb2 for i in ids):
                    agree = [i for i in ids if pa[i] == pa2[i] and pb[i] == pb2[i]]
                    row |= {"v5_draw2": sum(pb2[i] for i in ids), "v7_draw2": sum(pa2[i] for i in ids), "agree_n": len(agree), "agree_v5": sum(pb[i] for i in agree), "agree_v7": sum(pa[i] for i in agree),
                            "v5_flips": sum(pb[i] != pb2[i] for i in ids), "v7_flips": sum(pa[i] != pa2[i] for i in ids)}
                    extra = f"   {row['v5_draw2']:4d} {row['v7_draw2']:4d}   agree {row['agree_n']}: v5 {row['agree_v5']} v7 {row['agree_v7']}   flips v5 {row['v5_flips']} v7 {row['v7_flips']}"
                out["families"].append(row)
                print(f"{s:16s} {fam:10s} {row['n']:4d} {row['v5']:4d} {row['v7']:4d} {row['v5only']:6d} {row['v7only']:6d}{extra}")

    # A, B and C stand-ins: same visits, top token and top-10 overlap against v5's run, beside two runs of v5 itself (E44's e44_t_A and e44_t_A0)
    r7 = readouts("e52_v7_abc")
    for x, ref in [("A", "e48_v5A"), ("B", "e48_v5B"), ("C", "e48_v5C"), ("v5 against v5 (A)", "e44_t_A0")]:
        r5, mine = readouts(ref), (readouts("e44_t_A") if x.startswith("v5") else r7)
        ids = list(r5)
        same_visits = sum([l["layer"] for l in mine[i]] == [l["layer"] for l in r5[i]] for i in ids)
        lines = [(u, w) for i in ids for u, w in zip(mine[i], r5[i])]
        top1 = sum(u["tokens"][0] == w["tokens"][0] for u, w in lines) / len(lines)
        ov = sum(len(set(u["tokens"]) & set(w["tokens"])) / 10 for u, w in lines) / len(lines)
        out["abc"][x] = {"n": len(ids), "same_visits": same_visits, "lines": len(lines), "top1": top1, "top10": ov}
        print(f"{cyan}{x:18s} {len(ids)} questions: same visits {same_visits}, {len(lines)} lines, top token equal {top1:.3f}, top-10 overlap {ov:.3f}{endc}")

    # every v7 readout well formed: 1 to 10 lines, distinct visits, 10 tokens each, none over 64 characters
    for run in sorted({a for pairs in PAIRS.values() for a, _ in pairs} | {"e52_v7_odd", "e52_v7_render"}):
        ro = readouts(run)
        n_q = sum(1 for _ in open(f"runs/{run}/questions.jsonl"))
        bad = [i for i, r in ro.items() if not (1 <= len(r) <= 10 and len({l["layer"] for l in r}) == len(r) and all(len(l["tokens"]) == 10 and all(len(t) <= 64 for t in l["tokens"]) for l in r))]
        t = timing(run)
        route = [r["route"] for r in map(json.loads, open(f"runs/{run}/table.jsonl"))]  # in questions.jsonl's order, 100 per request
        mix = [dict(Counter(route[k : k + 100])) for k in range(0, len(route), 100)]
        out["formed"][run] = {"questions": n_q, "readouts": len(ro), "bad": bad}
        out["timing"][run] = [{"queue": q, "run": r, "routes": m} for (q, r), m in zip(t, mix)]
        print(f"{run:16s} {len(ro)} of {n_q} readouts, {len(bad)} malformed; requests (queue s, run s, routes): {[(round(q), round(r), m) for (q, r), m in zip(t, mix)]}")
    json.dump(out, open("runs/e52_compare.json", "w"), indent=1)
