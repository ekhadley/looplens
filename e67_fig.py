#%% E67 figure: pursuit against the plain top 10 per family (gpt-6-luna, logit lens, arm p130), and the luna-table sweep of every arm on both lenses.
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mechtools import *

GRAY, ORANGE, BLUE, LIGHT, AQUA, PURPLE = "#8a8a8a", "#e76624", "#338ced", "#7fb6f2", "#00a888", "#a070d0"
O, C, T = (json.load(open(f"runs/e67/{x}.json")) for x in ("luna_logit_p130_orig", "luna_logit_p130_col", "table"))
FAMS = ["multihop", "mmh", "sh-3hop", "chain", "assoc", "rba", "readout-entity", "readout-processing", "broad"]
ARMS = {"p000": ("pursuit, all 10", LIGHT), "p030": ("pursuit, top 3 kept", BLUE), "p100": ("centered, all 10", PURPLE), "p130": ("centered, top 3 kept", ORANGE)}

fig = make_subplots(rows=3, cols=1, vertical_spacing=0.1, subplot_titles=[
    "gpt-6-luna, logit lens, original options: share of lines at visits 45-47 that vote for the gold (arith2-eq not luna-judged; luna table: 0.66 plain, 0.53 pursuit)",
    "gpt-6-luna, logit lens, the final answer placed among the options (E61 form): the same share",
    "Luna table sweep: each arm minus the plain top 10, per-line share at 45-47, 95% paired bootstrap intervals (logit lens solid, J-lens faded)"])
for src, row in ((O, 1), (C, 2)):
    fams = [f for f in FAMS if f"{'orig' if row == 1 else 'col'}|fam|{f}" in src]
    for arm, name, color in (("base", "plain top 10", GRAY), ("p130", "pursuit: centered, top 3 kept", ORANGE)):
        v = [src[f"{'orig' if row == 1 else 'col'}|fam|{f}"] for f in fams]
        fig.add_trace(go.Bar(x=[f"{f}<br>n {x['n']}" for f, x in zip(fams, v)], y=[x[arm][0] for x in v], name=name, marker_color=color, marker_line_width=0, showlegend=row == 1, legendgroup=arm,
                             text=[f"{x[arm][0]:.2f}" for x in v], textposition="outside"), row, 1)
    fig.update_yaxes(title_text="share of lines voting gold", range=[0, 1.1], row=row, col=1)
groups = ["group1", "assoc", "rba", "B", "broad"]
for lens, opacity in (("logit", 1.0), ("jmean", 0.45)):
    for arm, (name, color) in ARMS.items():
        d = [T[lens][f"orig|{g}|line"][arm]["diff"] for g in groups]
        fig.add_trace(go.Bar(x=["group 1 (5 families)", "assoc", "rba", "B stand-in", "broad"], y=[x[0] for x in d], name=f"{name} ({'logit' if lens == 'logit' else 'J-lens'})", marker_color=color, opacity=opacity, marker_line_width=0, legendgroup="t",
                             error_y=dict(type="data", symmetric=False, array=[x[1][1] - x[0] for x in d], arrayminus=[x[0] - x[1][0] for x in d], color="#ddd", thickness=1)), 3, 1)
fig.update_yaxes(title_text="change against plain top 10", row=3, col=1)
fig.update_layout(template="plotly_dark", barmode="group", bargap=0.2, height=1500, width=1500, paper_bgcolor="#191919", plot_bgcolor="#191919",
                  title="E67: 10 tokens by non-negative matching pursuit over the line's top 500 unembedding rows, against the plain top 10 of the same line<br>"
                        "<sup>Read position: appended token for chat, last token for plain text. Pursuit gains on the story families (assoc, rba) and plain two-hop, and loses on numbers (chain, arith2-eq), at no cost on next-token families.</sup>")
fig.update_yaxes(gridcolor="#333")
fig.write_html("figures/e67_pursuit.html", include_plotlyjs="cdn")
print("figures/e67_pursuit.html")
