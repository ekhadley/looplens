#%% E65 figure: future-token templates against the logit lens, the J-lens, E58's reader and the tuned lens. From runs/e65/grid.json (held-out FineWeb), runs/e65/luna_pass.json and
# runs/e58_luna1_* (gpt-6-luna, lines 43-46 as a submission) and runs/e65/by_count.json (pass rate by the number of positions behind the gold's template).
import sys
from glob import glob

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mechtools import *

sys.argv = [sys.argv[0], "none"]
import e58_test as E

G, C, BY = json.load(open("runs/e65/grid.json")), json.load(open("runs/e65/chosen.json")), json.load(open("runs/e65/by_count.json"))
COL = {"logit": "#338ced", "jlens": "#e76624", "new": "#e8b923", "tuned": "#00a888", "tpl_b": "#e0559a", "tpl_a": "#a06cd5"}
NAME = {"logit": "logit lens", "jlens": "jlens-final-fw160.mean", "new": "E58's later-token reader (.new)", "tuned": "tuned-final-fw20480", "tpl_b": "template, later-token window", "tpl_a": "template, next-token window"}
VIS = [24, 36, 40, 41, 42, 43, 44, 45, 46, 47]
tpl = lambda w, col: [next(r["hits"][col] for r in G["templates"] if r["w"] == w and r["visit"] == v and all(r[k] == x for k, x in C[w].items())) for v in VIS]
def passes(pattern):
    return {r["id"]: bool(r["pass"]) for d in glob(pattern) for r in map(json.loads, open(f"{d}/results.jsonl"))}
P = json.load(open("runs/e65/luna_pass.json")) | {n: passes(f"runs/e58_luna1_*_{n}_43-46") for n in ("logit", "jlens", "new")}
fam = {i: E.family(s, q) for s, qs in E.QS.items() for i, q in qs.items()}
FAMS = ["poem", "assoc", "rba", "chain-d3", "mmh", "mlh", "c-hop", "c-entity", "c-proc", "broad", "broad-arith"]

fig = make_subplots(rows=2, cols=2, column_widths=[0.6, 0.4], vertical_spacing=0.14, horizontal_spacing=0.07, subplot_titles=[
    "Held-out FineWeb: a later new content word in the top 10", "Held-out FineWeb: the next token in the top 10",
    "gpt-6-luna, lines 43-46 as a submission (a missing bar was not judged with luna)", "Hidden-step families, by positions behind the gold's template"])
for col, c, names in ((2, 1, ("logit", "jlens", "new", "tuned", "tpl_b")), (1, 2, ("logit", "jlens", "tuned", "tpl_a"))):
    for n in names:
        y = tpl(n[-1], col) if n.startswith("tpl") else [G["readers"][n][str(v)][col] for v in VIS]
        fig.add_trace(go.Bar(x=[str(v) for v in VIS], y=y, name=NAME[n], marker_color=COL[n], legendgroup=n, showlegend=c == 1 or n == "tpl_a"), 1, c)
for n in ("logit", "jlens", "new", "tpl_b", "tpl_a"):
    cells = {f: [P[n][i] for i in fam if fam[i] == f and i in P[n]] for f in FAMS}
    fig.add_trace(go.Bar(x=[f for f in FAMS if cells[f]], y=[np.mean(cells[f]) for f in FAMS if cells[f]], name=NAME[n], marker_color=COL[n], legendgroup=n, showlegend=False, customdata=[f"{sum(cells[f])}/{len(cells[f])}" for f in FAMS if cells[f]], hovertemplate="%{x}: %{customdata}<extra>" + NAME[n] + "</extra>"), 2, 1)
fig.update_xaxes(title_text="visit (state entering it)", row=1)
fig.update_yaxes(title_text="share of positions", row=1, col=1)
fig.update_yaxes(gridcolor="#333")
fig.update_yaxes(range=[0, 1.02], title_text="pass rate", row=2, col=1)
g = BY["hidden-step (poem, assoc, rba, mmh, mlh, c-hop)"]
for n in ("logit", "new", "tpl_b"):
    fig.add_trace(go.Bar(x=list(g), y=[v[n] for v in g.values()], name=NAME[n], marker_color=COL[n], legendgroup=n, showlegend=False, customdata=[v["n"] for v in g.values()], hovertemplate="%{x}: %{y:.2f} of %{customdata}<extra>" + NAME[n] + "</extra>"), 2, 2)
fig.update_xaxes(title_text="fit positions where the gold is a later-token target", row=2, col=2)
fig.update_yaxes(range=[0, 1.02], row=2, col=2)
fig.update_layout(template="plotly_dark", barmode="group", bargap=0.2, height=1050, width=1600, paper_bgcolor="#191919", plot_bgcolor="#191919", font_size=12, margin=dict(t=215),
                  title=dict(y=0.985, font_size=14, text="E65: future-token templates, built from 311,296 FineWeb positions with no training and no task labels.<br>"
                             "A token's template at a visit is the mean RMS-normed state at the positions before the token, centered and whitened. A state is scored against every template with a Gaussian classifier rule.<br>"
                             "Settings were chosen on held-out FineWeb (shard 19): full rank, no shrinkage, rows with 10 or more positions.<br>"
                             "Later-token window: content words 2 to 12 tokens ahead, not yet in the text (12,370 rows). Next-token window: 3,629 rows.<br>"
                             "On FineWeb the later-token template ties E58's trained reader in the coda and beats it at visits 24 to 42. On the families it is below the logit lens, the J-lens and E58's reader everywhere but poem.<br>"
                             "Its pass rate rises with the number of positions behind the gold's template, and E58's reader is at or above it at every count."))
fig.write_html("figures/e65_templates.html")
print("figures/e65_templates.html")
