#%% E63 figure: each demotion rule's gain on the collision cases and its change on B's stand-in (gpt-6-luna), per-family pass rates, and where the unchanged lineup's lines vote.
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mechtools import *

BLUE, LIGHT, ORANGE, AQUA, GRAY, RED = "#338ced", "#7fb6f2", "#e76624", "#00a888", "#8a8a8a", "#d64550"
L = json.load(open("runs/e63/luna_col_guard.json"))
O = json.load(open("runs/e63/luna_col_orig_guard.json"))
RULES = {"a1.next": "a1: drop N's top word,<br>spare F's top", "a3.next": "a3: drop N's top 3,<br>spare F's top", "b.next.1": "b: soft penalty,<br>lambda 1", "e.next.3": "e: drop N's top word<br>if F's margin < 3 nats",
         "c.next": "control c:<br>random words", "d.next": "control d:<br>always drop N's top word", "v44+base": "reference:<br>no lines after visit 44"}
gap = O["rules"]["base"]["orig"]["score"] - O["rules"]["base"]["col"]["score"]

fig = make_subplots(rows=3, cols=1, vertical_spacing=0.11, subplot_titles=[
    f"Each rule against the unchanged lineup (gpt-6-luna, paired, 95% bootstrap intervals). Putting the answer among the options costs {gap:.2f}: that is the most a rule could win back",
    "Pass rate per family: original options, the final answer among the options, and three rules on the latter",
    "Where the unchanged lineup's lines vote when the final answer is an option: share of lines voting for it, by visit"])
for g, name, color in (("col", "final answer among the options (13 families)", ORANGE), ("B", "B's stand-in: one-step chat questions", BLUE)):
    d = [L["rules"][r][g]["diff"] for r in RULES]
    fig.add_trace(go.Bar(x=list(RULES.values()), y=[x[0] for x in d], name=name, marker_color=color, marker_line_width=0, legendgroup="1", legendgrouptitle_text="panel 1",
                         error_y=dict(type="data", symmetric=False, array=[x[1][1] - x[0] for x in d], arrayminus=[x[0] - x[1][0] for x in d], color="#ddd", thickness=1.2),
                         text=[f"{x[0]:+.3f}" for x in d], textposition="outside"), 1, 1)
fig.add_hline(y=gap, line_dash="dash", line_color=GRAY, annotation_text=f"the whole drop, +{gap:.2f}", annotation_position="top left", row=1, col=1)
fig.update_yaxes(title_text="change in mean pass rate", range=[-0.37, 0.27], row=1, col=1)

fams = list(L["n"]["col"])
n = L["n"]["col"]
for name, src, r, g, color in (("original options", O, "base", "orig", GRAY), ("answer among options, unchanged", L, "base", "col", ORANGE), ("rule e (margin 3)", L, "e.next.3", "col", AQUA),
                               ("control d (always drop)", L, "d.next", "col", RED), ("no lines after 44", L, "v44+base", "col", LIGHT)):
    k = src["rules"][r][g]["fam"]
    fig.add_trace(go.Bar(x=[f"{f}<br>n {n[f]}" for f in fams], y=[k[f] / n[f] for f in fams], name=name, marker_color=color, marker_line_width=0, legendgroup="2", legendgrouptitle_text="panel 2",
                         customdata=[f"{k[f]}/{n[f]}" for f in fams], hovertemplate="%{x}<br>" + name + ": %{customdata}<extra></extra>"), 2, 1)
fig.update_yaxes(title_text="pass rate", range=[0, 1], row=2, col=1)

S = L["rules"]["base"]["line_shares"]
for band, color in (("early", LIGHT), ("42-44", BLUE), ("45-47", ORANGE)):
    xs = [f for f in fams if f"{f}|{band}" in S]
    fig.add_trace(go.Bar(x=xs, y=[S[f"{f}|{band}"][1] for f in xs], name=f"visits {band if band != 'early' else '12, 24, 36'}", marker_color=color, marker_line_width=0, legendgroup="3", legendgrouptitle_text="panel 3",
                         customdata=[S[f"{f}|{band}"][0] for f in xs], hovertemplate="%{x}<br>votes for the final answer: %{y:.2f}<br>votes for the gold: %{customdata:.2f}<extra></extra>"), 3, 1)
fig.update_yaxes(title_text="share of lines voting for the final answer", range=[0, 1], row=3, col=1)

fig.update_layout(template="plotly_dark", barmode="group", bargap=0.25, bargroupgap=0.06, height=1500, width=1500, paper_bgcolor="#191919", plot_bgcolor="#191919", legend=dict(groupclick="toggleitem"),
                  title="E63: demoting the final answer with a second lens on the same state. Stored-state lines only (gen 44-47 chat; gen 12, 24, 36, 43-47 plain; a2 42-47 sum route).<br>"
                        "<sup>F is the lens the line reads, N is E58's next-token reader on the same state. No rule wins back more than a fifth of the drop without costing one-step questions.</sup>")
fig.update_yaxes(gridcolor="#333")
fig.write_html("figures/e63_demotion.html", include_plotlyjs="cdn")
print("figures/e63_demotion.html")
