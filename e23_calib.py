#%% E23 part 3: the four lenses with known dataset A rows on data/arith2r.jsonl (e23_renders.py; states from a box in runs/sup/arith2r_last.safetensors, last token, all 48 visits).
# Lenses and their A rows: the starter logit lens at its 10 visits (0.66), Peter Lu's ink lens v1 at its 5 visits (0.67), our a2x-L at 42-47 (0.77, the v2 entry's A read),
# mingly's lens.safetensors at 24, 34, 36, 42-47 (0.96). Per render and item group: each lens's pass rate and the distance sum over lenses of (rate - A row)^2.
# Also data/arith2s.jsonl (small operands in 8 shapes, two ranges) and data/arith2t.jsonl (all 402 bank items in two renders), from the same box run.
#   MINGLY_LENS=<path to lens.safetensors> python -I e23_calib.py <set>
import sys
sys.path.insert(0, "/home/ek/wgmn/looplens")
import json

from safetensors import safe_open

from mechtools import *

from utils import local, logit_lens, TableJudge, STARTER_VISITS, data
import lineups
from lineups import VOCAB, lines, sup_lens, ink_lens, score_lineup
from e23_mingly import translated, VISITS as MINGLY_VISITS

S = sys.argv[1]
QS = lineups.QS[S] = data.read_questions(f"data/{S}.jsonl")  # registered at run time so lineups.score_lineup can judge it; lineups.py is not changed
ROW = {"starter": 0.66, "ink": 0.67, "a2": 0.77, "mingly": 0.96}
a2, _, _ = sup_lens("a2x-L")
ink, ink_visits, _ = ink_lens()
LENSES = {  # name -> (source name for the tokens file, visits reported, scores [n, visits, vocab] from states [n, 48, d])
    "starter": ("e23-starter", STARTER_VISITS, lambda H: t.stack([logit_lens(local, H[:, v]) for v in STARTER_VISITS], 1)),
    "ink": ("e23-ink", ink_visits, lambda H: t.stack([ink(local, h[ink_visits]) for h in H])),
    "a2": ("e23-a2x-L", list(range(42, 48)), lambda H: t.stack([a2(local, h)[42:48] for h in H])),
    "mingly": ("e23-mingly-v1", MINGLY_VISITS, lambda H: t.stack([translated(H[:, v], v)[0] for v in MINGLY_VISITS], 1)),
}
ids = list(QS)
with safe_open(f"runs/sup/{S}_last.safetensors", "pt") as f:
    assert json.loads(f.metadata()["ids"]) == ids
    for name, (src, visits, read) in LENSES.items():
        out = {}
        for b in pbar(range(0, len(ids), 32), desc=f"read {name}"):
            H = f.get_slice("states")[b:b + 32].cuda()
            for i, row in zip(ids[b:b + 32], read(H).topk(10).indices.tolist()):
                out[i] = {v: [VOCAB[j] for j in r] for v, r in zip(visits, row)}
        json.dump(out, open(f"runs/lineups/{S}_{src}_tokens.json", "w"), ensure_ascii=False)
        subs = [{"id": i, "readouts": [{"layer": v, "tokens": x} for v, x in out[i].items()]} for i in ids]
        print(f"{name}: luna has never judged {TableJudge().unknown(QS, subs):.1%} of these tokens against their options", flush=True)

GROUPS = {"bank": lambda q: q["source"] == "bank", "fix": lambda q: q["groups"]["kind"] == "fix", "smallmul": lambda q: q["groups"]["kind"] == "smallmul", "chain": lambda q: q["groups"]["kind"] == "chain"}
if S == "arith2s":  # each shape over both ranges, and each range over all shapes
    GROUPS = {k.removesuffix("9"): (lambda q, k=k.removesuffix("9"): q["groups"]["kind"] in (k + "9", k + "20")) for k in dict.fromkeys(q["groups"]["kind"] for q in QS.values()) if k.endswith("9")}
    GROUPS |= {"all 1-9": lambda q: q["groups"]["kind"].endswith("9"), "all 1-20": lambda q: q["groups"]["kind"].endswith("20")}
if S == "arith2t":
    GROUPS = {"bank": lambda q: True}
passed = {}
for judge in ["luna-table", "string-match"]:
    for name, (src, visits, _) in LENSES.items():
        passed[judge, name] = score_lineup(lines(src, visits), S, f"e23_{S}_{src}_{judge}", judge_model=judge)
res = []
for judge in ["luna-table", "string-match"]:
    for r in dict.fromkeys(q["render"] for q in QS.values()):
        for g, keep in GROUPS.items():
            sel = [i for i, q in QS.items() if q["render"] == r and keep(q)]
            rate = {name: float(np.mean([passed[judge, name][i] for i in sel])) for name in LENSES}
            res.append({"judge": judge, "render": r, "group": g, "n": len(sel), **rate, "dist": sum((rate[k] - ROW[k]) ** 2 for k in ROW)})
json.dump(res, open(f"runs/lineups/e23_calib_{S}.json", "w"), indent=1)
for row in sorted((x for x in res if x["judge"] == "luna-table"), key=lambda x: x["dist"]):
    print(f"{row['render']:8s} {row['group']:9s} n {row['n']:3d}  " + "  ".join(f"{k} {row[k]:.2f}" for k in ROW) + f"  dist {row['dist']:.3f}")
