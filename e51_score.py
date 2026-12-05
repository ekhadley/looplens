#%% E51: the held-out-families score, its leave-one-out spread, paired differences, and the validity check against known leaderboard rows.
#   python e51_score.py [all|one|multi]   prints the tables and writes runs/e51_score.json (all), runs/e51_score_one.json, runs/e51_score_multi.json (read by e51_fig.py)
#   one / multi: only questions whose gold is one / several tokens (E53's rule: " " + gold under the Inkling tokenizer, a leading lone ' ' not counted); families with
#   fewer than 15 such questions are dropped from that version
# Score S: the unweighted mean over HELD (24 families with at least 10 questions, none trained on) of the family pass rate; a question's verdict is the mean over
# the gpt-6-luna draws we have of the same readouts (1 or 2). S_core: the same over the 15 families of cand, cand2 and broad (the entries without shift runs).
import glob
import itertools
import json
import random
import sys
from collections import defaultdict

from scipy.stats import spearmanr, pearsonr
from transformers import AutoTokenizer

from mechtools import *

import e50_dkit as K

SETS = ("cand", "cand2", "broad", "shift")
Q = {s: K.data.read_questions(K.SETS[s]) for s in SETS}
FAM = {(s, i): K.fam_of(s, q) for s in SETS for i, q in Q[s].items()}
N = defaultdict(int)
for f in FAM.values(): N[f] += f is not None
HELD = [f for f in dict.fromkeys(FAM.values()) if f and N[f] >= 10]  # drops mlmh (2) and brmt (7); conj and broad-arith are None or excluded below
HELD = [f for f in HELD if f != "broad-arith"]
CORE = [f for f in HELD if not f.startswith("sh-")]
SET_OF = {f: s for (s, i), f in FAM.items() if f}
CHAT = {(s, i): q["model_input"].endswith("<|message_model|>") for s in SETS for i, q in Q[s].items()}
assert len(HELD) == 24 and len(CORE) == 15, (HELD, CORE)
VERSION = sys.argv[1] if len(sys.argv) > 1 else "all"
TOK = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")

def n_sp(g):  # copied from e53_count.py: Inkling writes many words as a lone ' ' then the bare word; the lone space does not count
    ids = TOK(" " + g, add_special_tokens=False)["input_ids"]
    return len(ids) - (TOK.decode(ids[:1]) == " ")

ONE = {(s, i): n_sp(q["intermediate"]) == 1 for s in SETS for i, q in Q[s].items()}
if VERSION != "all":
    FAM = {k: (f if ONE[k] == (VERSION == "one") else None) for k, f in FAM.items()}
    N = defaultdict(int)
    for f in FAM.values(): N[f] += f is not None
    DROPPED = {f: N[f] for f in HELD if N[f] < 15}
    HELD = [f for f in HELD if N[f] >= 15]
    CORE = [f for f in HELD if not f.startswith("sh-")]
    print(f"{bold}version {VERSION}: {len(HELD)} families kept, dropped (under 15 questions): {DROPPED}{endc}")

def res(run, strip=""):
    return {r["id"].removesuffix(strip): r["pass"] for r in map(json.loads, open(f"runs/{run}/results.jsonl"))}

def judge_of(run):
    return json.load(open(f"runs/{run}/score_card.json"))["run"]["judge_model"]

#%% draws: entry -> [ {(set, id): pass} ], first draw from e50's run list, second where the same readouts were judged again
D1, JUDGE = defaultdict(dict), defaultdict(dict)  # JUDGE[entry][set]: judges of the runs used
for e, runs in K.RUNS.items():
    for s, run in runs:
        if s in SETS and os.path.exists(f"runs/{run}/results.jsonl"):
            for i, p in res(run).items():
                if (s, i) not in D1[e]: D1[e][s, i] = p
            JUDGE[e].setdefault(s, set()).add(judge_of(run))
for s, v5run, allsum in [("cand2", "cand2_v5", "e50_allsum_cand2"), ("shift", "shift_v5", "e50_allsum_shift")]:  # v2_diag composed as in e50_dkit
    v5t, al = {r["id"]: r for r in map(json.loads, open(f"runs/{v5run}/table.jsonl"))}, res(allsum)
    D1["v2_diag"] |= {(s, i): (v5t[i]["pass"] if CHAT[s, i] else al[i]) for i in al if not CHAT[s, i] or v5t[i]["route"] == "chat"}
    JUDGE["v2_diag"][s] = {"composed (gpt-6-luna)"}
WS = res("e49_ws", "~ws")
D1["v5_ws"] = D1["v5"] | {("cand", i): p for i, p in WS.items() if ("cand", i) in D1["v5"]}  # the word-start rule fires on no other question of these sets (E49)
D1["v5_ws"] |= {("cand2", i): p for i, p in WS.items() if ("cand2", i) in D1["v5"]}
JUDGE["v5_ws"] = JUDGE["v5"]
for e, pre in (("v7", "e52_v7"), ("v8", "s4_v8"), ("v9", "s4_v9"), ("v8_plain", "e60_v8p")):  # entries built after the prediction was written: their own harness runs
    for st in ("cand", "cand2", "broad", "shift"):
        D1[e] |= {(st, i): p for i, p in res(f"{pre}_{st}").items()}
        JUDGE[e][st] = {judge_of(f"{pre}_{st}")}

V10SET = {r["id"]: r["family"].split(":")[0] for r in map(json.loads, open("runs/s4_v9c_chat/rows.jsonl"))}  # v10 is v9 with restart lines on the chat route: v9's runs, with the chat-route questions from runs/s4_v9c_chat
D1["v10"] = D1["v9"] | {(V10SET[i], i): p for i, p in res("s4_v9c_chat").items() if (V10SET[i], i) in D1["v9"]}
JUDGE["v10"] = JUDGE["v9"]

D2 = defaultdict(dict)
for f in ("luna_rows_P_j44-46.json", "luna_rows_C+j41-43.json"):  # E49: v5's readouts judged again ("v5 redraw")
    for where, g, i, p in json.load(open(f"runs/e49/{f}")):
        if where in SETS: D2["v5"][where, i] = p["v5 redraw"]
for run, s in (("e51_v6_cand_d2", "cand"), ("e51_v6_cand2_d2", "cand2")):
    if os.path.exists(f"runs/{run}/results.jsonl"): D2["v6_plain"] |= {(s, i): p for i, p in res(run).items()}
D2["v5_ws"] = {k: p for k, p in D2["v5"].items() if not (k[1] in WS and k[0] in ("cand", "cand2"))}
if os.path.exists("runs/e51_ws_cand_d2/results.jsonl"):
    D2["v5_ws"] |= {(s, i): p for i, p in res("e51_ws_cand_d2", "~ws").items() for s in ("cand", "cand2") if (s, i) in D1["v5"]}
D2["v7"] = {("cand", i): p for i, p in res("e52_draw2_e52_v7_cand").items()}
D2["v8"] = {("cand", i): p for i, p in res("e52_draw2_s4_v8_cand").items()}
D2["v9"] = {("cand", i): p for i, p in res("e52_draw2_s4_v9_cand").items()}
D2["v10"] = D2["v9"] | {("cand", i): p for i, p in res("e52_draw2_s4_v9c_chat").items() if V10SET[i] == "cand"}
for lens in ("logit", "jlens"):  # on plain text the -last and -app readouts are the same (E43): each is the other's second draw
    a, b = ("starter" if lens == "logit" else "base-jlens-last"), f"base-{lens}-app"
    D2[a] |= {k: D1[b][k] for k in D1[a] if not CHAT[k] and k in D1[b]}
    D2[b] |= {k: D1[a][k] for k in D1[b] if not CHAT[k] and k in D1[a]}

def verdict(e):
    """{(set, id): mean pass over draws}, held-out questions only."""
    return {k: (p + D2[e][k]) / 2 if k in D2[e] else float(p) for k, p in D1[e].items() if FAM.get(k) in HELD}

V = {e: verdict(e) for e in D1}
BYF = {e: {f: [v for k, v in V[e].items() if FAM[k] == f] for f in HELD} for e in V}

def rate(e, f, d=None):
    """Pass rate on family f: draw-averaged (None unless the entry has every question), or draw d alone over the questions that draw has."""
    if d is None: xs = BYF[e][f] if len(BYF[e][f]) == N[f] else []
    else: xs = [(D1, D2)[d - 1][e][k] for k in V[e] if FAM[k] == f and k in (D1, D2)[d - 1][e]]
    return sum(xs) / len(xs) if xs else None

def score(e, fams):
    r = [rate(e, f) for f in fams]
    return None if None in r else sum(r) / len(r)

#%% judge noise per family: verdicts that differ between two draws of the same readouts, pooled over entries
FLIP = {}
for f in HELD:
    d = [D1[e][k] != D2[e][k] for e in D2 for k in D2[e] if FAM.get(k) == f and k in D1[e]]
    FLIP[f] = (sum(d) / len(d), len(d)) if len(d) >= 20 else (0.03, 0)  # 0.03 assumed where no family has two draws (E50)

#%% the table
ENTRIES = [e for e in ["v5", "v5_ws", "v7", "v8", "v9", "v10", "v8_plain", "v6_plain", "base-jlens-app", "base-logit-app", "v2_diag", "starter", "base-jlens-last", "v2_allsum", "v2", "ink-v1", "combo", "mohith-v0.1", "mohith-v0.2a", "mohith-v0.5", "pranav-v1", "pranav-cursor", "sqq-template"] if e in V]
out = {"HELD": HELD, "CORE": CORE, "N": {f: N[f] for f in HELD}, "FLIP": FLIP, "entries": {}}
print(f"{bold}family pass counts (draw-averaged), n, judge flips per 100 (draw pairs){endc}")
print("family     n  flip " + " ".join(f"{e[:9]:>9s}" for e in ENTRIES))
for f in HELD:
    print(f"{f:9s} {N[f]:3d} {100 * FLIP[f][0]:5.1f} " + " ".join(f"{sum(BYF[e][f]):9.1f}" if rate(e, f) is not None else f"{'-':>9s}" for e in ENTRIES))
for e in ENTRIES:
    S, Sc = score(e, HELD), score(e, CORE)
    full = S is not None
    fams = HELD if full else CORE
    if score(e, fams) is None:
        out["entries"][e] = {"S": None, "S_core": None, "rates": {f: rate(e, f) for f in HELD}}
        continue
    lofo = {f: score(e, [g for g in fams if g != f]) for f in fams}
    loso = {s: score(e, [g for g in fams if SET_OF[g] != s]) for s in SETS if any(SET_OF[g] == s for g in fams)}
    worst = min(fams, key=lambda f: rate(e, f))
    out["entries"][e] = {"S": S, "S_core": Sc, "lofo": lofo, "loso": loso, "worst": [worst, rate(e, worst)], "rates": {f: rate(e, f) for f in HELD},
                         "d1": {f: rate(e, f, 1) for f in HELD}, "d2": {f: rate(e, f, 2) for f in HELD}, "two_draws": sum(k in D2[e] for k in V[e]), "n": len(V[e]),
                         "judges": {s: sorted(j) for s, j in JUDGE[e].items()}}
    print(f"{purple}{e:15s}{endc} S {S if S is None else round(S, 4)}  S_core {Sc:.4f}  LOFO {min(lofo.values()):.4f}..{max(lofo.values()):.4f}  leave-one-set-out "
          + " ".join(f"-{s} {v:.4f}" for s, v in loso.items()) + f"  worst {worst} {rate(e, worst):.3f}  two draws on {out['entries'][e]['two_draws']}/{len(V[e])}  judges {out['entries'][e]['judges']}")

#%% paired differences between entries: bootstrap over questions within each family, and the LOFO range of the difference
def paired(a, b, fams, B=2000):
    ka = {f: [k for k in V[a] if FAM[k] == f] for f in fams}
    diff = lambda ks: sum(sum(V[a][k] - V[b][k] for k in ks[f]) / len(ks[f]) for f in fams) / len(fams)
    rnd, base = random.Random(0), diff(ka)
    boots = sorted(diff({f: rnd.choices(ka[f], k=len(ka[f])) for f in fams}) for _ in range(B))
    lofo = [score(a, [g for g in fams if g != f]) - score(b, [g for g in fams if g != f]) for f in fams]
    fd = [rate(a, f) - rate(b, f) for f in fams]  # D is one family: the share of held-out families where the order holds by 0.05 is the forecast for a single new family
    return {"d": base, "lo": boots[int(0.025 * B)], "hi": boots[int(0.975 * B)], "lofo_min": min(lofo), "lofo_max": max(lofo),
            "fams_a_ahead": sum(x > 0 for x in fd), "fams_b_ahead": sum(x < 0 for x in fd), "fams_a5": sum(x >= 0.05 for x in fd), "fams_tie5": sum(abs(x) < 0.05 for x in fd), "fams_b5": sum(x <= -0.05 for x in fd)}

full = sorted([e for e in ENTRIES if out["entries"][e]["S"] is not None], key=lambda e: -out["entries"][e]["S"])
core = sorted([e for e in ENTRIES if out["entries"][e]["S_core"] is not None], key=lambda e: -out["entries"][e]["S_core"])
out["order_full"], out["order_core"], out["pairs_full"], out["pairs_core"] = full, core, {}, {}
for name, order, fams in (("full", full, HELD), ("core", core, CORE)):
    print(f"\n{bold}order on S_{name} and adjacent pairs (difference, 95% bootstrap over questions, LOFO range, families ahead/behind){endc}")
    for a, b in zip(order, order[1:]):
        p = paired(a, b, fams)
        out[f"pairs_{name}"][f"{a}|{b}"] = p
        print(f"  {a:15s} > {b:15s} {p['d']:+.4f} [{p['lo']:+.4f}, {p['hi']:+.4f}]  LOFO {p['lofo_min']:+.4f}..{p['lofo_max']:+.4f}  fams by 0.05: ahead {p['fams_a5']}, tie {p['fams_tie5']}, behind {p['fams_b5']}")
    if name == "full":
        for a, b in [("v5", "v6_plain"), ("v8_plain", "v6_plain"), ("v8", "v8_plain"), ("v10", "v8_plain"), ("v5", "base-jlens-app"), ("v5_ws", "v5"), ("v7", "v5"), ("v7", "v5_ws"), ("v8", "v5"), ("v8", "v7"), ("v9", "v5"), ("v9", "v8"), ("v10", "v5"), ("v10", "v9"), ("v6_plain", "base-jlens-app"), ("v5", "starter"), ("v6_plain", "starter"), ("v5_ws", "v6_plain")]:
            p = paired(a, b, fams); out["pairs_full"][f"{a}|{b}"] = p
            print(f"  (extra) {a} - {b} {p['d']:+.4f} [{p['lo']:+.4f}, {p['hi']:+.4f}]  LOFO {p['lofo_min']:+.4f}..{p['lofo_max']:+.4f}  fams by 0.05: ahead {p['fams_a5']}, tie {p['fams_tie5']}, behind {p['fams_b5']}")

#%% validity: S_core against the leaderboard rows of the entries with known A, B, C rows (newest snapshot)
snap = sorted(glob.glob("data/leaderboard/lb_2*_*.json"))[-1]
rows = {r["id"]: r for r in K.load_lb(snap)["rows"]}
val = []
for e, rid in K.KNOWN.items():
    sc = K.scores(rows[rid])
    if e in out["entries"] and out["entries"][e]["S_core"] is not None: val.append((e, out["entries"][e]["S_core"], {k[-1]: sc[k] for k in K.OLD}))
out["validity"] = {"snapshot": snap, "rows": val, "stats": {}}
print(f"\n{bold}validity on {snap}: S_core against leaderboard rows ({len(val)} entries){endc}")
for e, s, sc in val: print(f"  {e:15s} S_core {s:.3f}  A {sc['A']:.3f} B {sc['B']:.3f} C {sc['C']:.3f} mean {sum(sc.values()) / 3:.3f}")
for label, sub in (("all", val), ("other teams' and the starter", [v for v in val if v[0] not in ("combo", "v2_diag", "v2_allsum", "v5", "v2", "v3")])):
    xs = [v[1] for v in sub]
    for tgt in ("mean", "A", "B", "C"):
        ys = [sum(v[2].values()) / 3 if tgt == "mean" else v[2][tgt] for v in sub]
        rho, pr = spearmanr(xs, ys)
        r, _ = pearsonr(xs, ys)
        out["validity"]["stats"][f"{label}|{tgt}"] = {"k": len(sub), "spearman": rho, "p": pr, "pearson": r}
        print(f"  {label:30s} k {len(sub):2d} vs {tgt:4s}: Spearman {rho:+.2f} (p {pr:.3f}), Pearson {r:+.2f}")
for label, fams in (("S_core", CORE), ("S_core without broad", [f for f in CORE if f != "broad"]), ("S_core without the chat families", [f for f in CORE if f not in ("broad", "mmh", "assoc", "kc", "kcd", "rba", "chain")])):
    sub = [(e, score(e, fams), sum(sc.values()) / 3) for e, _, sc in val]
    conc = [(a[1] - b[1]) * (a[2] - b[2]) > 0 for a, b in itertools.combinations(sub, 2) if abs(a[2] - b[2]) >= 0.05]
    bad = [(a[0], b[0]) for a, b in itertools.combinations(sub, 2) if abs(a[2] - b[2]) >= 0.05 and (a[1] - b[1]) * (a[2] - b[2]) <= 0]
    rho = spearmanr([x[1] for x in sub], [x[2] for x in sub])[0]
    out["validity"]["stats"][f"pairs|{label}"] = {"concordant": sum(conc), "pairs": len(conc), "discordant": bad, "spearman": rho}
    print(f"  {label:34s}: Spearman {rho:+.2f} with the LB mean; pairs whose LB means differ by 0.05 or more: {sum(conc)} of {len(conc)} in the same order; reversed: {bad}")
out["VERSION"] = VERSION
out["DROPPED"] = DROPPED if VERSION != "all" else {}
json.dump(out, open("runs/e51_score.json" if VERSION == "all" else f"runs/e51_score_{VERSION}.json", "w"), indent=1)
