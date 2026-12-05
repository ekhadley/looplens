#%% E62: figures/e62_chains.html, from runs/e62/table.json, votes_<judge>.json, top.json and stage2.json (e62_score.py).
from plotly.subplots import make_subplots
import plotly.graph_objects as go

from mechtools import *

table, top, stage2 = (json.load(open(f"runs/e62/{f}.json")) for f in ("table", "top", "stage2"))
votes = json.load(open("runs/e62/votes_gpt-6-luna.json"))
GROUPS = ["all", "seen", "near", "far"]
GROUP_NAMES = {"all": "all chains", "seen": "kinds in training", "near": "held out, near", "far": "held out, far"}
NAMES = {"base": "logit lens, starter's visits", "plainA": "general lens (v8_plain's lines)", "fullA": "general lens + rs-gen (v10's lines)", "plainB": "general lens retrained", "fullC": "both retrained", "rsA": "rs-gen 37-40 alone", "rsC": "rs-gen retrained, alone"}
COLOR = {"base": "#8a8a80", "plainA": SERIES[0], "fullA": SERIES[1], "plainB": "#7fb4f5", "fullC": "#f09a72", "rsA": SERIES[2], "rsC": "#6fd0ad"}
fig = make_subplots(rows=3, cols=2, vertical_spacing=0.11, horizontal_spacing=0.07, subplot_titles=[
    "1. Readers as they are, final answer among the five options: share of chains passed", "2. The same readouts with the final answer taken out of the options (luna table)",
    "3. What each kind of line votes for (v10's lines, all chains)", "4. Top token of the general lens on held-out kinds: as it is (solid) and retrained with chains (pale)",
    "5. Retraining with chains of other kinds, final answer among the options", "6. Guard sets (luna table): readers as they are and retrained"])

for col, k in ((1, 1), (2, 2)):  # panels 1 and 2: with and without the final answer
    for name in ("base", "plainA", "fullA"):
        cells = [table[name][f"{g}|all"] for g in GROUPS]
        fig.add_bar(row=1, col=col, x=[f"{GROUP_NAMES[g]}<br>n {c[0]}" for g, c in zip(GROUPS, cells)], y=[c[k] / c[0] for c in cells], text=[f"{c[k] / c[0]:.2f}" for c in cells], textposition="outside",
                    name=NAMES[name], marker_color=COLOR[name], legendgroup=name, showlegend=col == 1)

kinds = ["restart 37-40", "gen 12,24,36", "gen 44", "gen 45-47"]  # panel 3
for cls, color in [("first step", SERIES[2]), ("final answer", SERIES[1]), ("neighbour", SERIES[3]), ("other", "#8a8a80"), ("none", "#3a3a37")]:
    shares = [votes["fullA"][f"{k}|all"].get(cls, 0) / sum(votes["fullA"][f"{k}|all"].values()) for k in kinds]
    fig.add_bar(row=2, col=1, x=[f"{k}<br>{sum(votes['fullA'][f'{k}|all'].values())} lines" for k in kinds], y=shares, text=[f"{s:.2f}" for s in shares], textposition="outside", name=f"votes: {cls}", marker_color=color, legendgroup="votes")

visits = ["43", "44", "45", "46", "47"]  # panel 4: near and far held-out kinds pooled by n
n_near, n_far = table["plainA"]["near|all"][0], table["plainA"]["far|all"][0]
pooled = lambda reader, v, j: (top[f"{reader}|near"][v][j] * n_near + top[f"{reader}|far"][v][j] * n_far) / (n_near + n_far)
for reader, j, label, color in [("gen2-L-a1", 0, "first step, as it is", SERIES[2]), ("gen-e62", 0, "first step, retrained", "#6fd0ad"), ("gen2-L-a1", 1, "final answer, as it is", SERIES[1]), ("gen-e62", 1, "final answer, retrained", "#f09a72")]:
    ys = [pooled(reader, v, j) for v in visits]
    fig.add_bar(row=2, col=2, x=[f"visit {v}" for v in visits], y=ys, text=[f"{y:.2f}" for y in ys], textposition="outside", name=f"top token: {label}", marker_color=color, legendgroup="top")

fams = ["seen", "near", "far", "held out (near and far)"]  # panel 5
for name in ("plainA", "plainB", "fullA", "fullC", "rsA", "rsC"):
    rows = [stage2[f"e62_chain|{f}"] for f in fams]
    if name not in rows[0]: continue
    fig.add_bar(row=3, col=1, x=[f"{GROUP_NAMES.get(f, 'held out, both')}<br>n {r['n']}" for f, r in zip(fams, rows)], y=[r[name] / r["n"] for r in rows], text=[f"{r[name] / r['n']:.2f}" for r in rows], textposition="outside",
                name=NAMES[name], marker_color=COLOR[name], legendgroup=name, showlegend=name not in ("plainA", "fullA"))

guards = [("e62_abc|abc arith2-eq", "A stand-in"), ("e62_abc|abc readout", "B stand-in"), ("e62_abc|abc multihop", "C stand-in"), ("broad|broad", "broad"), ("shift|sh-num", "sh-num"), ("shift|sh-3hop", "sh-3hop"), ("shift|sh-achat", "sh-achat")]  # panel 6
for name in ("plainA", "plainB", "fullA", "fullC"):
    rows = [stage2[k] for k, _ in guards]
    if name not in rows[0]: continue
    fig.add_bar(row=3, col=2, x=[f"{label}<br>n {r['n']}" for (_, label), r in zip(guards, rows)], y=[r[name] / r["n"] for r in rows], text=[f"{r[name] / r['n']:.2f}" for r in rows], textposition="outside",
                name=NAMES[name], marker_color=COLOR[name], legendgroup=name, showlegend=False)

fig.update_layout(**DARK, height=1500, width=1700, barmode="group", title="E62: same-type chains (first step and final answer are members of one list). Readouts from a Vast box's states; judge gpt-6-luna unless a panel says otherwise",
                  legend=dict(orientation="h", y=-0.04), margin=dict(t=90), uniformtext_minsize=9)
fig.update_yaxes(range=[0, 1.08], gridcolor="#2c2c2a")
write_dark_html(fig, "figures/e62_chains.html")
print(f"{green}figures/e62_chains.html{endc}")
