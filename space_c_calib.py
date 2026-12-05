#%% E22: calib.py's entries (whose leaderboard C rows are known), the v2 entry, its diagnostic run and late logit-lens lines on the two renders of space_c.py, each as a submission.
# The render on which they land near their C rows is likely C's. python space_c_calib.py calib [judge] [spaced]: with "spaced", only the spaced render is judged with
# the given judge and the unspaced one with the luna table, which has judged all but 0 to 0.9% of the unspaced readouts' tokens.
import sys

from mechtools import *

import calib
from lineups import V2, lines, score_entry
from space_c import RENDERS, ACTS
from space_c_score import QS, GROUPS, JUDGE, J, paired

LB_C = {"v2": 0.81, "v2-diag": 0.17} | {k: lb[2] for k, (_, lb) in calib.ENTRIES.items() if lb}  # leaderboard C rows: the v2 entry, its diagnostic run (a2x-L at 42-47 on all plain text), calib.py's entries

#%% python space_c_calib.py calib [judge]: calib.py's entries (whose C rows are known), the v2 entry, its diagnostic run and late logit-lens lines on both renders, each as a submission.
# The render on which they land near their C rows is likely C's.
if sys.argv[1:2] == ["calib"]:
    P = defaultdict(dict)
    judges = {s: "luna-table" if sys.argv[3:] == ["spaced"] and s == "e22_hop" else JUDGE for s in RENDERS}
    for s in RENDERS:
        qs, JUDGE, J = QS[s], judges[s], "" if judges[s] == "luna-table" else "_luna"
        for entry, (lns, _) in calib.ENTRIES.items():
            r = calib.score_entry(qs, ACTS[s], f"{s}_{entry}{J}", lns, judge_model=JUDGE)
            P[entry][s] = np.array([r[i]["pass"] for i in qs])
        for entry, lineup in [("v2", V2), ("v2-diag", lines("a2x-L", range(42, 48))), ("logit 43-46", lines("logit", range(43, 47))), ("logit 44-47", lines("logit", range(44, 48)))]:
            p = score_entry(lineup, s, f"{s}_{entry.replace(' ', '_')}{J}" if entry != "v2" else f"{s}_sup-v2-routed{J}", judge_model=JUDGE)
            P[entry][s] = np.array([p[i] for i in qs])
    hl = GROUPS["e22_hop"]["headline"]
    print(f"judges: {judges}")
    print(f"{'entry':14s} {'LB C':>5s}  {'unsp 218':>8s} {'sp 218':>7s} {'diff (95%)':>22s}  {'unsp 450':>8s} {'sp 450':>7s}")
    for entry, p in P.items():
        d, ci = paired(p["e22_hop"][hl], p["e22_hops"][hl])
        print(f"{entry:14s} {LB_C.get(entry, float('nan')):5.2f}  {p['e22_hop'][hl].mean():8.3f} {p['e22_hops'][hl].mean():7.3f} {d:+.3f} ({ci[0]:+.3f} to {ci[1]:+.3f})  {p['e22_hop'].mean():8.3f} {p['e22_hops'].mean():7.3f}")
    json.dump({e: {s: v.tolist() for s, v in p.items()} for e, p in P.items()} | {"ids": list(QS["e22_hop"])}, open(f"runs/lineups/e22_calib_{judges['e22_hop']}_{judges['e22_hops']}.json", "w"))


#%% python space_c_calib.py fit <json in runs/lineups/>: for each render and question subset, how far the entries with known C rows land from them (mean signed and absolute error, Pearson r)
if sys.argv[1:2] == ["fit"]:
    d = json.load(open(f"runs/lineups/{sys.argv[2]}"))
    known = [e for e in d if e in LB_C]
    for sub, m in [("headline 218", GROUPS["e22_hop"]["headline"]), ("all 450", GROUPS["e22_hop"]["all"])]:
        for s in RENDERS:
            for name, es in [("with v2-diag", known), ("without v2-diag", [e for e in known if e != "v2-diag"])]:
                local, lb = np.array([np.mean(np.array(d[e][s])[m]) for e in es]), np.array([LB_C[e] for e in es])
                print(f"{sub:12s} {s:8s} {name:15s} n {len(es):2d}: local minus C mean {np.mean(local - lb):+.3f}, mean |error| {np.mean(np.abs(local - lb)):.3f}, r {np.corrcoef(local, lb)[0, 1]:.3f}")
