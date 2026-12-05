#%% E88: figures/e88_lineups.html, from runs/e88/lineups.json (e88_lineups.py) and the leaderboard snapshot of 2026-11-27 22:40 CST.
from plotly.subplots import make_subplots
import plotly.graph_objects as go

from mechtools import *

d = json.load(open("runs/e88/lineups.json"))
NAMES = list(d["orig"]["total"])[::-1]  # v10 at the top of a horizontal chart
SHORT = {"restart + 12, 24, 36 + 44 (plain), restart + 44 (chat)": "restart + 44, plain keeps 12, 24, 36", "restart + 12, 24, 36 (plain), restart (chat)": "restart only, plain keeps 12, 24, 36", "38, 39, 40 only": "38, 39, 40 only, every route"}
label = lambda n: SHORT.get(n, n)
PICK = "restart + 44"
GUARD = {"arith2-eq": "A stand-in", "readout": "B stand-in", "multihop": "C stand-in"}
BOARD = [  # team, lines at visit 42 or later of how many, D row; data/leaderboard/lb_20261127_2240.json. Ours are per route (v5's chat route has no restart lines).
    ("vtjeng<br>15:42 CST", "3 of 10 lines", 0.26), ("vtjeng<br>21:42 CST", "0 of 3 lines", 0.81), ("team-<br>macromackie", "2 of 10 lines", 0.84), ("bhutagannadi", "5 of the 16 lines<br>over its routes", 0.94),
    ("ours, v5", "chat 4 of 4<br>plain 3 of 10", 0.46), ("ours, v10", "chat 4 of 8<br>plain 3 of 10", 0.67)]

fig = make_subplots(rows=3, cols=2, vertical_spacing=0.09, horizontal_spacing=0.2, row_heights=[0.36, 0.32, 0.32], subplot_titles=[
    f"1. Each set's own options: questions passed of {sum(d['orig']['n'].values()):,}", f"2. The final answer among the five options: questions passed of {sum(d['ans']['n'].values()):,}",
    f"3. Own options, \"{PICK}\" minus v10, per family (questions; families that change)", f"4. Final answer among the options, \"{PICK}\" minus v10, per family (questions)",
    "5. The board: D row, and how many of an entry's lines are at visit 42 or later", "6. Two judge draws of the same readouts (1,903 questions): each lineup minus v10"])

for col, cond in ((1, "orig"), (2, "ans")):  # panels 1 and 2
    n, tot = sum(d[cond]["n"].values()), d[cond]["total"]
    fig.add_bar(row=1, col=col, orientation="h", y=[label(x) for x in NAMES], x=[tot[x] / n for x in NAMES], marker_color=[SERIES[1] if x == "v10" else SERIES[2] if x == PICK else SERIES[0] for x in NAMES],
                text=[f"{tot[x]:,}  ({tot[x] - tot['v10']:+d}; gained {d[cond]['gained'][x]}, lost {d[cond]['lost'][x]})" if x != "v10" else f"{tot[x]:,}" for x in NAMES], textposition="outside", showlegend=False)
    fig.update_xaxes(row=1, col=col, range=[0, 1.45], tickvals=[0, 0.25, 0.5, 0.75, 1], title="share of questions passed")

for col, cond in ((1, "orig"), (2, "ans")):  # panels 3 and 4
    diff = {f: d[cond]["pass"][PICK][f] - d[cond]["pass"]["v10"][f] for f in d[cond]["n"]}
    fams = [f for f in diff if diff[f] or f in GUARD] if cond == "orig" else [f for f in diff if d[cond]["n"][f] >= 10]
    fig.add_bar(row=2, col=col, x=[f"{GUARD.get(f, f)}<br>n {d[cond]['n'][f]}" for f in fams], y=[diff[f] for f in fams], marker_color=[SERIES[2] if diff[f] >= 0 else SERIES[1] for f in fams],
                text=[f"{diff[f]:+d}" for f in fams], textposition="outside", showlegend=False)
    lo, hi = min(diff.values()), max(diff.values())
    fig.update_yaxes(row=2, col=col, range=[lo - (hi - lo) * 0.2 - 1, hi + (hi - lo) * 0.2 + 1], title="questions")

fig.add_bar(row=3, col=1, x=[f"{t}<br>{l}" for t, l, _ in BOARD], y=[r for _, _, r in BOARD], marker_color=[SERIES[1] if t.startswith("ours") else SERIES[0] for t, _, _ in BOARD],  # panel 5
            text=[f"D {r:.2f}" for _, _, r in BOARD], textposition="outside", showlegend=False)
fig.update_xaxes(row=3, col=1, tickangle=0)
fig.update_yaxes(row=3, col=1, range=[0, 1.1], title="Dataset D pass rate")

dr = d["draws"]["pass"]  # panel 6
names6 = [x for x in d["orig"]["total"] if x not in ("v10", "stored only")]
for k, (name, color) in enumerate((("judge draw 1", SERIES[0]), ("judge draw 2", SERIES[3]))):
    ys = [dr[x][k] - dr["v10"][k] for x in names6]
    fig.add_bar(row=3, col=2, x=[label(x).replace(", plain keeps", ",<br>plain keeps").replace(", every", ",<br>every").replace(", sum", ",<br>sum") for x in names6], y=ys, text=[f"{y:+d}" for y in ys], textposition="outside", name=name, marker_color=color)
fig.update_yaxes(row=3, col=2, range=[-32, 8], title="questions of 1,903")

fig.update_layout(**DARK, height=1750, width=1800, barmode="group", uniformtext_minsize=9, margin=dict(t=150, l=330),
                  title="E88: v10 with some of its lines left out, recounted from stored gpt-6-luna line votes (no new model run)<br>"
                        "<sup>v10 reads restart lines at 37-40 on every route, plus trained stored-state lines: 44-47 on chat, 12, 24, 36 and 44-46 on plain text, 44 on sums. A question passes when the gold option has strictly the most line votes.<br>"
                        "Orange is v10, green is the lineup with only line 44 kept beside the restart lines. Panels 1 and 2 are the same lineups under two kinds of options; panel 2's sets are E61's swapped rows and E62's same-type chains.</sup>",
                  legend=dict(orientation="h", y=0.045, x=0.62))
fig.update_yaxes(gridcolor="#2c2c2a")
write_dark_html(fig, "figures/e88_lineups.html")
print(f"{green}figures/e88_lineups.html{endc}")
