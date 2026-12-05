#%% E51 figure: held-out family pass rates per entry with a judge-noise band, and the score per entry (one-token, all, multi-token) with its leave-one-family-out range.
import json

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mechtools import *

A, O, M = (json.load(open(f"runs/e51_score{s}.json")) for s in ("", "_one", "_multi"))
ENT = ["v5", "v5_ws", "v6_plain", "base-jlens-app", "base-logit-app", "starter", "base-jlens-last"]
COL = ["#338ced", "#7fb6f2", "#e76624", "#00a888", "#8fd694", "#c9a227", "#b07cd8"]

fig = make_subplots(rows=3, cols=1, vertical_spacing=0.09, row_heights=[0.4, 0.3, 0.3],
                    subplot_titles=["pass rate per held-out family (all questions, draw-averaged gpt-6-luna). Bar whisker: +/- half the family's judge flip rate (verdicts that differ between two draws of identical readouts); * = family in the one-token score",
                                    "the score per entry: S_one (primary, 18 families), S (24 families), S_multi (8 families). Whisker: range of the score with each family left out in turn",
                                    "one-token families only: pass rate per family (the families S_one averages)"])
fams = A["HELD"]
lab = [f + ("*" if f in O["HELD"] else "") for f in fams]
for e, c in zip(ENT, COL):
    r = A["entries"][e]["rates"]
    fig.add_trace(go.Bar(x=lab, y=[r[f] for f in fams], name=e, marker_color=c, legendgroup=e, marker_line_width=0,
                         error_y=dict(type="data", array=[A["FLIP"][f][0] / 2 for f in fams], color="#bbb", thickness=1, width=2),
                         customdata=[f"{r[f] * A['N'][f]:.1f}/{A['N'][f]}" for f in fams], hovertemplate="%{x} " + e + ": %{customdata}<extra></extra>"), 1, 1)
for k, (name, d) in enumerate((("S_one", O), ("S", A), ("S_multi", M))):
    ys = [d["entries"][e]["S"] for e in ENT]
    lo = [y - min(d["entries"][e]["lofo"].values()) for y, e in zip(ys, ENT)]
    hi = [max(d["entries"][e]["lofo"].values()) - y for y, e in zip(ys, ENT)]
    fig.add_trace(go.Bar(x=ENT, y=ys, name=name, marker_color=["#ededed", "#9a9a9a", "#555"][k], marker_line_width=0, showlegend=True, legendgroup="score",
                         error_y=dict(type="data", array=hi, arrayminus=lo, color="#e76624", thickness=1.5, width=4),
                         text=[f"{y:.3f}" for y in ys], textposition="outside", hovertemplate="%{x} " + name + ": %{y:.3f}<extra></extra>"), 2, 1)
for e, c in zip(ENT, COL):
    r = O["entries"][e]["rates"]
    fig.add_trace(go.Bar(x=O["HELD"], y=[r[f] for f in O["HELD"]], name=e, marker_color=c, legendgroup=e, showlegend=False, marker_line_width=0,
                         customdata=[f"{r[f] * O['N'][f]:.1f}/{O['N'][f]}" for f in O["HELD"]], hovertemplate="%{x} " + e + " (one-token): %{customdata}<extra></extra>"), 3, 1)
for row in (1, 2, 3): fig.update_yaxes(range=[0, 1.08], gridcolor="#333", title_text="pass rate" if row != 2 else "score", row=row, col=1)
fig.update_layout(template="plotly_dark", barmode="group", bargap=0.2, bargroupgap=0.05, height=1500, width=1500, paper_bgcolor="#191919", plot_bgcolor="#191919",
                  title="E51: held-out-families score for choosing the entry for E (pre-registered before D). Hover for counts. Data: runs/e51_score*.json")
fig.write_html("figures/e51_selector.html")
print("figures/e51_selector.html")
