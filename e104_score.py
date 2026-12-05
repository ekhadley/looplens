#%% E104: submission_e102afwp with its sum route off (submission_e104_nogate), on NDIF, against the entry as it is.
#   python e104_score.py <tag>             tag: nogate (submission_e104_nogate, e102afwp's readers) or ce (submission_e104ce, e102ce's readers)
#   python e104_score.py <tag> answer      the same readouts judged with the final answer among the options
#   python e104_score.py same <run> <run>  how far two harness runs' readouts agree on the questions they share
# Reads the harness runs e104_<set>_<tag> (judged with `harness.py judge`) and, for e104_sums, v11m's stored NDIF runs of the same questions, whose sum route is that of every E102 entry.
# Prints per family: passes with the route off, passes with it on (sums only), questions gained and lost, and the share of questions on which each line votes for the gold.
import sys

from mechtools import *

from e61_opts import with_answer
from utils import data
from lens_eval.run import evaluate

BASE = ["e87_abc_v11m", "e87_chain_v11m", "e87_shift_v11m", "e87_cand_v11m", "e92_v11m"]
results = lambda run: {r["id"]: r for r in map(json.loads, open(f"runs/{run}/results.jsonl"))}
old = {i: r for run in BASE for i, r in results(run).items()}
readouts = lambda run: {r["id"]: r["readouts"] for r in map(json.loads, open(f"runs/{run}/out/readouts.jsonl"))}
TAG = sys.argv[1]

if TAG == "same":
    a, b = readouts(sys.argv[2]), readouts(sys.argv[3])
    pairs = [(x, y) for i in a.keys() & b.keys() for x, y in zip(a[i], b[i], strict=True)]
    assert all(x["layer"] == y["layer"] for x, y in pairs)
    print(f"{len(a.keys() & b.keys())} shared questions, {len(pairs)} lines: same ten tokens in order {np.mean([x['tokens'] == y['tokens'] for x, y in pairs]):.3f}, same top token {np.mean([x['tokens'][0] == y['tokens'][0] for x, y in pairs]):.3f}, mean overlap of the ten {np.mean([len(set(x['tokens']) & set(y['tokens'])) for x, y in pairs]):.2f}")
    sys.exit()

for s in ("sums", "eq", "renders"):
    new = results(f"e104_{s}_{TAG}")
    print(f"{cyan}e104_{s}_{TAG}: {len(new)} questions, {sum(r['status'] == 'judge_failed' for r in new.values())} judge_failed{endc}")
    for fam in dict.fromkeys(r["family"] for r in new.values()):
        rs = [r for r in new.values() if r["family"] == fam]
        line = f"{fam:12s} n {len(rs):3d}  route off {sum(bool(r['pass']) for r in rs):3d}"
        if s == "sums":
            line += f"  route on {sum(bool(old[r['id']]['pass']) for r in rs):3d}  gained {sum(bool(r['pass']) and not old[r['id']]['pass'] for r in rs)}  lost {sum(bool(old[r['id']]['pass']) and not r['pass'] for r in rs)}"
        visits = sorted({int(v) for r in rs for v in r.get("layer_votes", {})})
        gold = {v: np.mean([r.get("layer_votes", {}).get(str(v)) == r["correct_option"] for r in rs]) for v in visits}
        wrong = {v: np.mean([r.get("layer_votes", {}).get(str(v)) not in (None, r["correct_option"]) for r in rs]) for v in visits}
        print(line + "\n      gold vote per line:  " + "  ".join(f"{v}: {gold[v]:.2f}" for v in visits) + "\n      wrong vote per line: " + "  ".join(f"{v}: {wrong[v]:.2f}" for v in visits))

#%% The same readouts judged with each row's final answer in place of one distractor (e61_opts.with_answer), for the rows that have a usable one.
if sys.argv[2:] == ["answer"]:
    def judged(name: str, rows: list, subs: dict) -> dict:
        d = f"runs/e104_ans/{name}" if TAG == "nogate" or name.endswith("_on") else f"runs/e104_ans/{name}_{TAG}"
        os.makedirs(d, exist_ok=True)
        with open(f"{d}/rows.jsonl", "w") as f: f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in rows)
        qs = data.read_questions(f"{d}/rows.jsonl")
        evaluate([{"id": i, "readouts": subs[i]} for i in qs], name=f"e104_ans_{name}", model="gpt-6-luna", questions=qs, out_dir=d)
        return results(d[5:])
    base = {i: r for run in BASE for i, r in readouts(run).items()}
    for s in ("sums", "eq", "renders"):
        rows = [r for r in map(with_answer, map(json.loads, open(f"runs/e104_{s}_{TAG}/rows.jsonl"))) if r]
        off, on = judged(f"{s}_off", rows, readouts(f"e104_{s}_{TAG}")), judged(f"{s}_on", rows, base) if s == "sums" else None
        print(f"{cyan}{s}: {len(rows)} rows with the final answer among the options; judge_failed {sum(r['status'] == 'judge_failed' for r in off.values())} off" + (f", {sum(r['status'] == 'judge_failed' for r in on.values())} on" if on else "") + endc)
        for fam in dict.fromkeys(q["family"] for q in rows):
            qs = [q for q in rows if q["family"] == fam]
            ans = lambda res, v: np.mean([res[q["id"]].get("layer_votes", {}).get(str(v)) == str(q["answer"]).strip() for q in qs])
            line = f"{fam:12s} n {len(qs):3d}  route off {sum(bool(off[q['id']]['pass']) for q in qs):3d}"
            if on: line += f"  route on {sum(bool(on[q['id']]['pass']) for q in qs):3d}  gained {sum(bool(off[q['id']]['pass']) and not on[q['id']]['pass'] for q in qs)}  lost {sum(bool(on[q['id']]['pass']) and not off[q['id']]['pass'] for q in qs)}"
            print(line + "\n      votes for the final answer, route off: " + "  ".join(f"{v}: {ans(off, v):.2f}" for v in sorted({int(v) for q in qs for v in off[q['id']].get('layer_votes', {})}))
                  + ("\n      votes for the final answer, route on:  " + "  ".join(f"{v}: {ans(on, v):.2f}" for v in sorted({int(v) for q in qs for v in on[q['id']].get('layer_votes', {})})) if on else ""))
