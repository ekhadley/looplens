# python /tmp/luna_v2.py: the v2 entry scored as a submission with gpt-6-luna on clean and arith2, next to the luna table's verdicts
import sys; sys.path.insert(0, "/home/ek/wgmn/looplens")
from lineups import *
add_sup("gen2-L-a1", "a2x-L")
for s in ["clean", "arith2"]:
    t_ = score_entry(V2, s, f"{s}_sup-v2-routed_table")
    p = score_entry(V2, s, f"{s}_sup-v2-routed_luna", judge_model="gpt-6-luna")
    ids = list(QS[s])
    print(f"{s}: questions where luna and the table agree {np.mean([p[i] == t_[i] for i in ids]):.3f}")
    for split in (["dev", "holdout"] if s == "clean" else [None]):
        keep = [split is None or QS[s][i]["split"] == split for i in ids]
        for judge, r in [("luna", p), ("table", t_)]:
            by = {g: [r[i] for i, m_, k in zip(ids, m, keep) if m_ and k] for g, m in GROUPS[s].items()}
            head = f"headline {0.29 * np.mean(by['entity']) + 0.21 * np.mean(by['processing']) + 0.5 * np.mean(by['two-hop']):.3f} " if s == "clean" else ""
            print(f"{s} {split or ''} {judge}: {head}" + " ".join(f"{g} {sum(v)}/{len(v)}" for g, v in by.items()), flush=True)
