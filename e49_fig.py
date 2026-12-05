#%% E49 figure: pass rate per family for v5 (two gpt-6-luna draws) and each variant judged by gpt-6-luna, and v5 read where the last word starts (NDIF, runs/e49_ws).
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mechtools import *

from e49_lineups import ws_rows

COLORS = ["#338ced", "#7fb6f2", "#e76624", "#00a888"]  # dark categorical slots: blue (v5), a lighter blue (v5's second draw), orange, aqua

def rows(path):
    return json.load(open(path))

def cells(R, arms):
    """{(place, group): {arm: (passed, n)}}"""
    out = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for place, g, i, p in R:
        for a in arms:
            out[f"{place} / {g}"][a][0] += p[a]
            out[f"{place} / {g}"][a][1] += 1
    return out

PANELS = [("plain route: J-lens at 44-46 in place of gen 44-46", "runs/e49/luna_rows_P_j44-46.json", ["v5 first", "v5 redraw", "P j44-46"]),
          ("chat route: 4 v5 lines plus 3 more at 41-43", "runs/e49/luna_rows_C+j41-43.json", ["v5 first", "v5 redraw", "C+j41-43"]),
          ("read where the last word starts (v5 with its restart lines, on NDIF)", None, ["v5 @last", "v5 @word start"])]

fig = make_subplots(rows=3, cols=1, subplot_titles=[p[0] for p in PANELS], vertical_spacing=0.12)
for r, (title, path, arms) in enumerate(PANELS, 1):
    R = ws_rows() if path is None else rows(path)
    if r == 2:
        L = {i: p for _, _, i, p in rows("runs/e49/luna_rows_C+l41-43.json")}
        assert set(L) == {i for _, _, i, _ in R}
        R, arms = [(a, b, i, p | L[i]) for a, b, i, p in R], arms + ["C+l41-43"]
    C = cells(R, arms)
    keys = list(C)
    for k, a in enumerate(arms):
        fig.add_trace(go.Bar(x=keys, y=[C[x][a][0] / C[x][a][1] for x in keys], name=a, marker_color=COLORS[k], legendgroup=str(r), legendgrouptitle_text=f"panel {r}",
                             customdata=[f"{C[x][a][0]}/{C[x][a][1]}" for x in keys], hovertemplate="%{x}<br>" + a + ": %{customdata}<extra></extra>", marker_line_width=0), r, 1)
    fig.update_yaxes(range=[0, 1], title_text="pass rate", gridcolor="#333", row=r, col=1)
fig.update_layout(template="plotly_dark", barmode="group", bargap=0.25, bargroupgap=0.08, height=1300, width=1400, paper_bgcolor="#191919", plot_bgcolor="#191919", legend=dict(groupclick="toggleitem"),
                  title="E49: E45's two lineup changes on other data, gpt-6-luna. v5 first = v5's earlier luna run, v5 redraw = luna again on the same readouts (judge noise). Hover for counts.")
fig.write_html("figures/e49_lineups.html")
