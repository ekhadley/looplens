#%% E78 tests 6 (selector) and 7 (format), from the judged lineups in runs/e78/v<draw>_<variant>_<set>/.
#   python e78_lines.py format     the two-pass line's own gold and final-answer rates (label 29 in the p2drop45 lineup's judge calls): chains in chat form and plain form,
#                                  plain with a trailing space (sp), the no-answer form (noans), and the fresh chains -> runs/e78/format.json
#   python e78_lines.py selector   E51's held-out-families score (e51_score.py's definitions: 24 families of cand, cand2 without conj, broad and shift with at least 10 questions,
#                                  broad's arithmetic left out; S_one and S_multi on one-token and several-token golds, families of 15 or more) for v10 and v10_p2 from the same
#                                  NDIF readouts, one luna draw -> runs/e78/selector.json
import sys

from transformers import AutoTokenizer

from mechtools import *

from e50_dkit import fam_of
from lens_eval.scoring import verified_mapping

STAGE = sys.argv[1]
jl = lambda path: [json.loads(l) for l in open(path)]
norm = lambda s: str(s).strip().lower()

def named29(D):
    """{id: (row, set of options the label-29 line names)}."""
    rows = {q["id"]: q for q in jl(f"{D}/rows.jsonl")}
    subs = {x["id"]: x["readouts"] for x in jl(f"{D}/submissions.jsonl")}
    calls = {c["id"]: c for c in (json.loads(l) for l in open(f"{D}/judge_calls.jsonl").read().split("\n")[:-1]) if c.get("parsed") is not None}
    out = {}
    for i, q in rows.items():
        m, _ = verified_mapping(calls[i]["parsed"], subs[i], 5)
        out[i] = (q, {q["options"][o] for o in m.get(29, {})})
    return out

def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return [round(c - h, 3), round(c + h, 3)]

if STAGE == "format":
    out = {}
    for s, label in [("e62", "chains"), ("sp", "plain + trailing space"), ("noans", "no-answer form"), ("fresh", "fresh chains")]:
        got = named29(f"runs/e78/v1_p2drop45_{s}")
        groups = {"chat": [i for i, (q, _) in got.items() if q["family"] == "sc-chat"], "plain": [i for i, (q, _) in got.items() if q["family"] != "sc-chat"]}
        for g, ids in groups.items():
            if not ids: continue
            gold = sum(got[i][0]["intermediate"] in got[i][1] for i in ids)
            has = [i for i in ids if norm(got[i][0]["answer"]) in map(norm, got[i][0]["options"])]
            ans = sum(any(norm(o) == norm(got[i][0]["answer"]) for o in got[i][1]) for i in has)
            out[f"{label}, {g}"] = {"n": len(ids), "gold": round(gold / len(ids), 3), "gold_ci": wilson(gold, len(ids)), "answer": round(ans / len(has), 3) if has else None, "answer_ci": wilson(ans, len(has)) if has else None}
            print(f"{label:24s} {g:5s} n={len(ids):3d}  gold {gold / len(ids):.2f}  answer {ans / len(has) if has else float('nan'):.2f}")
    json.dump(out, open("runs/e78/format.json", "w"), indent=1)

if STAGE == "selector":
    TOK = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
    def n_sp(g):  # as e51_score.py: a leading lone ' ' token does not count
        ids = TOK(" " + g, add_special_tokens=False)["input_ids"]
        return len(ids) - (TOK.decode(ids[:1]) == " ")
    out = {}
    for e, v in [("v10", "v10"), ("v10_p2", "p2drop45"), ("drop45", "drop45"), ("p2cs", "p2cs")]:
        verdict = {}
        for s in ("shift", "cand", "cand2", "broad"):
            rows = {q["id"]: q for q in jl(f"runs/e78/v1_{v}_{s}/rows.jsonl")}
            for r in jl(f"runs/e78/v1_{v}_{s}/results.jsonl"):
                f = fam_of(s, rows[r["id"]])
                if f and f != "broad-arith": verdict[s, r["id"]] = (f, bool(r["pass"]), n_sp(rows[r["id"]]["intermediate"]) == 1)
        res = {}
        for version, keep in [("S", lambda one: True), ("S_one", lambda one: one), ("S_multi", lambda one: not one)]:
            fams = defaultdict(list)
            for f, p, one in verdict.values():
                if keep(one): fams[f].append(p)
            need = 10 if version == "S" else 15
            rates = {f: np.mean(ps) for f, ps in fams.items() if len(ps) >= need}
            res[version] = round(float(np.mean(list(rates.values()))), 4)
            res[f"{version}_families"] = len(rates)
        out[e] = res
        print(e, res)
    json.dump(out, open("runs/e78/selector.json", "w"), indent=1)
