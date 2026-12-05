#%% E74 figure: the affine activation reconstructor (AR) and its token dictionaries beside E65's templates and the other readers. python e74_fig.py -> figures/e74_reconstructor.html
# From runs/e74/checks.json (held-out reconstruction), runs/e74/tplcheck.json, runs/e74/<arm>/grid.json and runs/e65/grid.json (held-out FineWeb), runs/e74/luna_table.json (gpt-6-luna) and runs/e74/by_count.json.
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mechtools import *

CK, TC, BY, LU = (json.load(open(f"runs/e74/{f}.json")) for f in ("checks", "tplcheck", "by_count", "luna_table"))
G = {a: json.load(open(f"runs/e74/{a}/grid.json"))["per_visit"] for a in ("aff", "gapaff")}
G65, C65 = json.load(open("runs/e65/grid.json")), json.load(open("runs/e65/chosen.json"))
VIS = [24, 36, 40, 41, 42, 43, 44, 45, 46, 47]
COL = {"logit": "#338ced", "jlens": "#e76624", "new": "#e8b923", "tpl_b": "#e0559a", "tpl_a": "#a06cd5", "aff": "#00a888", "aff_rr": "#7fd8c4", "gapaff": "#c0392b", "gapaff_rr": "#f08a7e"}
NAME = {"logit": "logit lens", "jlens": "jlens-final-fw160.mean", "new": "E58's later-token reader", "tpl_b": "E65 template, later window", "tpl_a": "E65 template, next window",
        "aff": "AR dictionary, next (nearest rows)", "aff_rr": "AR next, logit top 50 re-ranked", "gapaff": "AR dictionary, gap (nearest rows)", "gapaff_rr": "AR gap, logit top 50 re-ranked"}
tpl = lambda w, col: [next(r["hits"][col] for r in G65["templates"] if r["w"] == w and r["visit"] == v and all(r[k] == x for k, x in C65[w].items())) for v in VIS]

fig = make_subplots(rows=3, cols=2, vertical_spacing=0.09, horizontal_spacing=0.07, subplot_titles=[
    "Held-out reconstruction, visit 45: whitened FVE by span length", "Visit 45: whitened cosine, AR row vs E65 template, by template count",
    "Held-out FineWeb: the next token in the top 10", "Held-out FineWeb: a later new content word in the top 10",
    "gpt-6-luna, lines 43-46 as a submission", "Hidden-step families (gpt-6-luna), by positions behind the gold's E65 template"])
LS = ["1", "2", "4", "8", "16", "32"]
for key, nm, c in (("next_all", "next, one map for all lengths", "#00a888"), ("next_1", "next, map fit on one-token spans (the dictionary's)", "#7fd8c4"), ("gap_all", "gap, one map for all lengths", "#c0392b"), ("gap_1", "gap, map fit on one-token spans", "#f08a7e")):
    fig.add_trace(go.Bar(x=LS, y=[CK["affine"][key]["45"][l]["fve_w"] for l in LS], name=nm, marker_color=c, legendgroup="rec", legendgrouptitle_text="reconstruction"), 1, 1)
for arm, w in (("aff", "next-token AR vs next-window template"), ("gapaff", "gap AR vs later-window template")):
    b = TC[arm]["45"]
    fig.add_trace(go.Bar(x=[f"{k} (n={v['n']})" for k, v in b.items()], y=[v["whitened"] for v in b.values()], name=w, marker_color=COL[arm], legendgroup="tc", legendgrouptitle_text="cosine to template"), 1, 2)
for c, col, names in ((1, 1, ("logit", "tpl_a", "aff", "aff_rr")), (2, 2, ("logit", "new", "tpl_b", "gapaff", "gapaff_rr"))):
    for n in names:
        y = tpl(n[-1], col) if n.startswith("tpl") else [G[n.replace("_rr", "")][str(v)]["rr" if n.endswith("_rr") else "near"][col] for v in VIS] if n.startswith(("aff", "gapaff")) else [G65["readers"][n][str(v)][col] for v in VIS]
        fig.add_trace(go.Bar(x=[str(v) for v in VIS], y=y, name=NAME[n], marker_color=COL[n], legendgroup=n, showlegend=n not in ("logit",) or c == 1), 2, c)
FAMS = [f for f in LU["families"]]
for n in LU["lineups"]:
    cells = LU["lineups"][n]
    fig.add_trace(go.Bar(x=[f for f in FAMS if f in cells], y=[cells[f][0] / cells[f][1] for f in FAMS if f in cells], name=NAME[n], marker_color=COL[n], legendgroup=n, showlegend=False,
                         customdata=[f"{cells[f][0]}/{cells[f][1]}" for f in FAMS if f in cells], hovertemplate="%{x}: %{customdata}<extra>" + NAME[n] + "</extra>"), 3, 1)
g = BY["hidden-step (poem, assoc, rba, mmh, mlh, c-hop)"]
for n in [k for k in next(iter(g.values())) if k != "n"]:
    key = {"aff 43-46": "aff", "aff_rr 43-46": "aff_rr", "gapaff 43-46": "gapaff", "gapaff_rr 43-46": "gapaff_rr"}.get(n, n)
    fig.add_trace(go.Bar(x=[f"{b} (n={v['n']})" for b, v in g.items()], y=[v.get(n) for v in g.values()], name=NAME[key], marker_color=COL[key], legendgroup=key, showlegend=False), 3, 2)
fig.update_xaxes(title_text="span length (tokens)", row=1, col=1)
fig.update_xaxes(title_text="visit (state entering it)", row=2)
fig.update_yaxes(gridcolor="#333")
fig.update_yaxes(range=[0, 1.02], row=3)
fig.update_layout(template="plotly_dark", barmode="group", bargap=0.2, height=1500, width=1600, paper_bgcolor="#191919", plot_bgcolor="#191919", font_size=12, margin=dict(t=200),
                  title=dict(y=0.99, font_size=14, text="E74: an affine activation reconstructor (AR) and its full-coverage token dictionary, with no trained copy of the model.<br>"
                             "AR: the model run on a span of FineWeb text alone, its RMS-normed states mean-pooled, then a ridge map to the state before the span (next: right before it; gap: 2 to 12 tokens before it). 311,296 training pairs.<br>"
                             "Dictionary: each of the 200,058 tokens run alone and mapped, so every token has a row (E65's templates had 3,629 and 12,370).<br>"
                             "Readout: a state is whitened and scored against every row by E65's rules (chosen on held-out FineWeb), or the logit lens's top 50 are re-ranked by that score."))
fig.write_html("figures/e74_reconstructor.html")
print("figures/e74_reconstructor.html")
