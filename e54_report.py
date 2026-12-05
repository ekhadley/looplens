#%% E54: prices and the threshold trade-off, from runs/e54/route.json (e54_gate.py route) and the forced-route NDIF runs, and the figure figures/e54_gate.html.
#   python e54_report.py   prints the price table, the margin quantiles and the threshold table; writes runs/e54/report.json and the figure
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mechtools import *

GATES = ["old", "g3", "g3o", "g4"]
TAUS = [-2, -1, 0, 0.5, 1, 2, 3, 4, 6]
route = json.load(open("runs/e54/route.json"))
anchor = json.load(open("runs/e54/anchor_margins.json"))
table = lambda n: {r["id"]: r for r in map(json.loads, open(f"runs/{n}/table.jsonl"))}
fsum, ford = table("e54_price_fsum"), table("e54_price_ford")
A_sum, A_ord = table("e48_v5A"), table("e54_A_ford")
fp = json.load(open("runs/e50/fingerprint.json"))["cell"]

# What the sum route gains (+) or loses (-) against the question's ordinary route, per question, paired on the same readouts' questions
def paired(ids, s, o): return sum(s[i]["pass"] for i in ids) / len(ids), sum(o[i]["pass"] for i in ids) / len(ids), len(ids)
PRICE_FAMS = {}
for fam in sorted({r["family"] for r in fsum.values()}):
    ids = [i for i, r in fsum.items() if r["family"] == fam]
    PRICE_FAMS[fam] = paired(ids, fsum, ford)
PRICE_FAMS["A (arith2-eq)"] = paired(list(A_sum), A_sum, A_ord)
print(f"{purple}sum route against the ordinary route, same questions (gpt-6-luna){endc}")
for fam, (s, o, n) in PRICE_FAMS.items():
    print(f"  {fam:16} n {n:3}  sum {s:.2f}  ordinary {o:.2f}  sum minus ordinary {s - o:+.2f}")
gain_word = PRICE_FAMS["p-sh-aword"][0] - PRICE_FAMS["p-sh-aword"][1]
gain_expr = PRICE_FAMS["A (arith2-eq)"][0] - PRICE_FAMS["A (arith2-eq)"][1]
one_cost = {f: PRICE_FAMS[f][1] - PRICE_FAMS[f][0] for f in ["p-one", "p-oneword", "p-sh-noturn"]}

def kind(r):
    """pos: two-step arithmetic (should take the sum route); one: one-step arithmetic; neg: everything else. Rows used for training are left out (None)."""
    f, s = r["family"], r["set"]
    if s.startswith("e54tr"):
        if not f.endswith(":sel") or s == "e54tr": return None
        return "pos" if f.startswith("e54-pos") else "one" if r["kind"] == "one" or r["kind"].startswith("oneword") else "neg"
    if s == "e54_price": return None  # its questions are shift's or priced; counted in their own sets
    if "arith2" in f or f in ("sh-achat", "sh-aword", "chain"): return "pos"
    if (f == "readout" and r["kind"] == "arith") or (f == "sh-noturn" and r["kind"].startswith("arith")) or (f == "broad" and r["kind"].startswith("arith")): return "one"
    return "neg"

def gain(r):
    """sum-route pass rate minus ordinary-route pass rate for this question's family (positives) or ordinary minus sum (the cost of a false positive)"""
    f = r["family"]
    if kind(r) == "pos": return gain_word if f in ("sh-aword",) or "word" in f else gain_expr
    if kind(r) == "one": return one_cost["p-sh-noturn"] if r["set"] == "shift" else one_cost["p-oneword"] if "oneword" in r["kind"] else one_cost["p-one"]
    c = fp.get(f, {})
    return (c["v5"][0] / c["v5"][1] - c["v2_allsum"][0] / c["v2_allsum"][1]) if "v5" in c and "v2_allsum" in c else 0.93 - 0.17  # E50 cells; else the C stand-in against v2_diag's C row

rows = [r | {"k": kind(r), "price": gain(r)} for r in route.values() if kind(r)]
print(f"{purple}margin of the sum class over the next class, quantiles per kind of question{endc}")
for g in GATES:
    for k in ["pos", "one", "neg"]:
        m = np.array([r[g] for r in rows if r["k"] == k])
        print(f"  {g:4} {k}: n {len(m)}, fires {(m > 0).sum()}, quantiles 1/5/50/95/99%: " + " ".join(f"{np.percentile(m, q):.1f}" for q in (1, 5, 50, 95, 99)))

# Threshold: a question takes the sum route when margin > tau. Against tau = 0: positives lost (or gained, tau < 0), negatives removed (or added), and the priced net in questions
thr = {}
for g in GATES:
    thr[g] = []
    for tau in TAUS:
        lo, hi = min(0, tau), max(0, tau)
        moved = [r for r in rows if lo < r[g] <= hi]
        sign = 1 if tau > 0 else -1  # tau > 0 takes the moved questions off the sum route; tau < 0 puts them on it
        pos, one, neg = (sum(r["k"] == k for r in moved) for k in ("pos", "one", "neg"))
        net = sign * sum(r["price"] * (-1 if r["k"] == "pos" else 1) for r in moved)
        local = [r for r in moved if not r["set"].startswith("e54tr")]
        net_local = sign * sum(r["price"] * (-1 if r["k"] == "pos" else 1) for r in local)
        anc = sum(lo < m <= hi for m in anchor[g])
        thr[g].append(dict(tau=tau, pos=pos, one=one, neg=neg, net=net, local_pos=sum(r["k"] == "pos" for r in local), local_one=sum(r["k"] == "one" for r in local), local_neg=sum(r["k"] == "neg" for r in local), net_local=net_local, anchor=anc))
    print(f"{purple}{g}: threshold against 0 (moved off the sum route for tau > 0, onto it for tau < 0; net = questions gained by the move, priced){endc}")
    for d in thr[g]:
        print(f"  tau {d['tau']:+5}: all held-out pos {d['pos']:4} one {d['one']:4} neg {d['neg']:4} net {d['net']:+6.1f} | local sets pos {d['local_pos']:3} one {d['local_one']:3} neg {d['local_neg']:3} net {d['net_local']:+5.1f} | FineWeb positions {d['anchor']}")

# Per family share sent to the sum route
fams = defaultdict(list)
for r in rows:
    if r["set"] in ("D", "B", "C"): continue  # copies of clean and cand2 questions
    fams[r["set"] + ":" + ("all renders" if r["set"].startswith("arith2") else r["family"].replace("e54-", "").removesuffix(":sel"))].append(r)
order = sorted(fams, key=lambda f: (fams[f][0]["k"] != "pos", fams[f][0]["k"] != "one", f))
share = {f: {g: sum(r[g] > 0 for r in fams[f]) / len(fams[f]) for g in GATES} | {"n": len(fams[f]), "k": fams[f][0]["k"]} for f in order}
json.dump({"price": PRICE_FAMS, "threshold": thr, "share": share}, open("runs/e54/report.json", "w"), indent=1)

fig = make_subplots(rows=2, cols=1, vertical_spacing=0.28, subplot_titles=["Share of each family sent to the sum route (bars: gate44w-c in v5, g3, g3o, g4; families left to right: two-step arithmetic, one-step arithmetic, the rest)",
                                                                           "Threshold on the gate's margin: questions moved, against tau = 0 (tau > 0 takes them off the sum route, tau < 0 adds them)"])
for g, col in zip(GATES, SERIES):
    fig.add_trace(go.Bar(x=[f"{f} ({share[f]['n']})" for f in order], y=[share[f][g] for f in order], name=f"{g}: share to sum route", marker_color=col, legendgroup="a"), row=1, col=1)
for g, col in zip(GATES, SERIES):
    for k, pat in [("pos", ""), ("one", "/"), ("neg", "x")]:
        fig.add_trace(go.Bar(x=[f"tau {d['tau']:+g}" for d in thr[g]], y=[d[k] for d in thr[g]], name=f"{g}: {dict(pos='two-step arithmetic', one='one-step arithmetic', neg='other')[k]} moved", marker_color=col, marker_pattern_shape=pat, offsetgroup=f"{g}{k}", legendgroup="b"), row=2, col=1)
fig.update_layout(**DARK, barmode="group", height=1100, title="E54: the route gate (state entering visit 44 at v5's read position) — old gate44w-c against the retrained gates", legend=dict(font=dict(size=10)))
fig.update_xaxes(tickangle=60, tickfont=dict(size=9), row=1, col=1)
fig.update_yaxes(title="share to sum route", row=1, col=1)
fig.update_yaxes(title="questions moved", type="log", row=2, col=1)
os.makedirs("figures", exist_ok=True)
write_dark_html(fig, "figures/e54_gate.html")
print(f"{green}figures/e54_gate.html, runs/e54/report.json{endc}")
