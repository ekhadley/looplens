#%% E73: figures/e73_jlens_v2.html, from runs/e73/conv.pt, sweep.pt (luna table), luna_table.json and lineups.json (gpt-6-luna).
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mechtools import *

conv, sweep, lineups = t.load("runs/e73/conv.pt"), t.load("runs/e73/sweep.pt"), json.load(open("runs/e73/lineups.json"))
ARMS = {"logit": ("logit lens", "#8a8a85"), "plain-p3": ("plain backward, 3 passes (fw160's first 32 prompts)", "#e8843c"), "nxgorh-p3": ("detached backward, 3 passes", "#f2c14e"), "plain-p1": ("plain backward, 1-pass model", "#4fa3e3"), "plain-p2": ("plain backward, 2-pass model", "#2f6fb5"), "nxgorh-p2": ("detached backward, 2-pass model", "#5fd0b0")}
FAMS = {"c-typo": "typo (199): the intended word", "c-hop": "two-hop (218): the bridge", "arith2-eq": "two-step sums (402): the first step", "c-multi": "other languages (261)"}
BLOCKS = {"prelude": (0, 6), "pass 1": (7, 18), "pass 2": (19, 30), "pass 3": (31, 42), "coda": (43, 48)}
fam = np.array(sweep["family"])
titles = ["Two 16-prompt fits: share of top-10 tokens in common"] + [f"{name}, share of questions whose line votes for it" for name in FAMS.values()] + ["Fixed lineups as submissions, gpt-6-luna: questions passed"]
fig = make_subplots(rows=3, cols=2, subplot_titles=titles, vertical_spacing=0.09, horizontal_spacing=0.06)
cells = [(1, 1), (1, 2), (2, 1), (2, 2), (3, 1)]
for arm, (label, color) in ARMS.items():
    if arm in conv: fig.add_trace(go.Scatter(x=list(range(len(conv[arm]["tokens"]))), y=conv[arm]["tokens"], mode="lines", line=dict(color=color, width=2), name=label, legendgroup=arm), row=1, col=1)
    for (r, c), f in zip(cells[1:], FAMS):
        V = sweep["votes"][arm][t.tensor(fam == f)]
        xs = [s for s in range(49) if (V[:, s] >= 0).any()]
        fig.add_trace(go.Scatter(x=xs, y=[(V[:, s] == 1).float().mean().item() for s in xs], mode="lines", line=dict(color=color, width=2), name=label, legendgroup=arm, showlegend=arm == "logit" and (r, c) == (1, 2)), row=r, col=c)
for r, c in cells:
    for name, (a, b) in BLOCKS.items():
        if a: fig.add_vline(x=a - 0.5, line=dict(color="#3a3a37", width=1), row=r, col=c)
        fig.add_annotation(x=(a + b) / 2, y=1.04, text=name, showarrow=False, font=dict(color="#8a8a85", size=11), row=r, col=c)
    fig.update_yaxes(range=[0, 1.1], row=r, col=c)
    fig.update_xaxes(title_text="source state (s: the active block entering visit s; 18 and 30 are the finished sums of passes 1 and 2)" if r == 3 else None, row=r, col=c)
bars = {"c-typo": "typo", "typoh": "typo, held out", "mlt": "typo, other languages", "c-multi": "other languages", "c-hop": "two-hop", "mlh": "two-hop, other languages"}
for (name, row), color in zip(lineups["passes"].items(), ["#8a8a85", "#e8843c", "#f2c14e", "#4fa3e3", "#c58af9"]):
    ys = [row[f] / lineups["n"][f] for f in bars]
    fig.add_trace(go.Bar(x=[f"{label}<br>({lineups['n'][f]})" for f, label in bars.items()], y=ys, text=[str(row[f]) for f in bars], textposition="outside", marker=dict(color=color, line=dict(width=0)), name=name, legendgroup="lineups", legendgrouptitle_text="lineups (bottom right)"), row=3, col=2)
fig.update_yaxes(range=[0, 1.1], row=3, col=2)
fig.update_layout(template="plotly_dark", paper_bgcolor="#151513", plot_bgcolor="#1c1c1a", font=dict(family="Inter, sans-serif", size=12, color="#d8d6cf"), height=1250, width=1700, margin=dict(t=130), barmode="group", legend=dict(orientation="h", y=-0.07),
    title=dict(text="E73: J-lens fits with a detached backward pass and with fewer passes (32 to 64 FineWeb prompts each)<br><sup>A detached backward pass makes the fit stable at every state (top left) but reads no more on passes 1 and 2. Fits of the 1-pass and 2-pass model read the intended word of a typo from the prelude on, and no hidden step.<br>Per-visit panels are luna-table votes (50 to 70% of tokens never judged, so levels are understated); the bars are gpt-6-luna, with two-hop in its answer-in-options form.</sup>"))
fig.write_html("figures/e73_jlens_v2.html", include_plotlyjs="cdn")
