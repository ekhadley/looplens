#%% E55 figure: figures/e55_general_restart.html. Top two rows: each reader's lines 37-40 alone, per family (luna table, runs/e55_tab/luna-table.json), one-token and multi-token golds.
# Third row: the entries on NDIF with gpt-6-luna (runs/e55_compare.json): v5 against variants A and B, with judge-noise bars. Fourth row: swap test (runs/e55_tab/swap.json).
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mechtools import *

from e55_score import n_any, questions, group

BG, INK, INK2, GRID = "#191919", "#efefef", "#9c9c9c", "#303030"
C = {"rs-plain": "#e76624", "rs-a2": "#00a888", "rsg-r16": "#338ced", "v5": "#d28e05", "A": "#338ced", "B": "#9887ef", "model": "#9c9c9c"}
NOISY = {"mlh", "mlt", "typoh"}  # gpt-6-luna flips 6 to 17 of 100 verdicts here on identical readouts (E43); 0 to 5 elsewhere
FAMS = [("e22_hop", "headline"), ("e22_hop", "new"), ("arith2s", None), ("arith2t", None), ("e55_ood", None), ("cand", "mmh"), ("cand", "assoc"), ("cand", "mlh"), ("cand", "mlt"), ("cand", "typoh"), ("cand", "chain"),
        ("cand2", "poem"), ("cand2", "dm"), ("cand2", "kc"), ("cand2", "kcd"), ("cand2", "wi"), ("cand2", "rba"), ("cand2", "mhmt"), ("shift", "sh-3hop"), ("shift", "sh-num"), ("shift", "sh-desc"),
        ("shift", "sh-noturn"), ("shift", "sh-achat"), ("shift", "sh-aword"), ("clean", "typo"), ("clean", "multilingual")]
tab = json.load(open("runs/e55_tab/luna-table.json"))
cmp_ = json.load(open("runs/e55_compare.json")) if os.path.exists("runs/e55_compare.json") else {}
swap = json.load(open("runs/e55_tab/swap.json"))

fig = make_subplots(rows=4, cols=1, vertical_spacing=0.09, subplot_titles=[
    "Readers alone, one-token golds: share passed with lines 37-40 (luna table)", "Readers alone, multi-token golds", "Entries on NDIF, gpt-6-luna, all golds: v5 against rs-gen in its place (A) and with no sum route (B); bars = judge noise (±10 on mlh, mlt, typoh, ±5 elsewhere, per 100)",
    "Swap test at visit 39: share naming the donor's intermediate (solid) and the host's (hatched)"])
for row, part in [(1, "one"), (2, "multi")]:
    for r in ["rs-plain", "rs-a2", "rsg-r16"]:
        xs, ys, hov = [], [], []
        for s, g in FAMS:
            qs = questions(s)
            ids = [i for i, q in qs.items() if (g is None or group(s, q) == g) and (n_any(q["intermediate"]) == 1) == (part == "one")]
            if len(ids) < 5: continue
            p = sum(tab[s][r][i] for i in ids)
            xs.append(f"{s}:{g or 'all'}"); ys.append(p / len(ids)); hov.append(f"{r} {s} {g or ''}: {p}/{len(ids)}")
        fig.add_bar(x=xs, y=ys, name=r, marker_color=C[r], hovertext=hov, hoverinfo="text", legendgroup=r, showlegend=row == 1, row=row, col=1)
if cmp_:
    keys = [k for k in cmp_ if k.endswith("|all")]
    for v in ["v5", "A", "B"]:
        xs = [k.rsplit("|", 1)[0] for k in keys if v in cmp_[k]]
        ys = [cmp_[k][v] / cmp_[k]["n"] for k in keys if v in cmp_[k]]
        err = [(10 if k.split("|")[1] in NOISY else 5) / 100 for k in keys if v in cmp_[k]]
        hov = [f"{v} {k}: {cmp_[k][v]}/{cmp_[k]['n']}" + (f" (v5-only {cmp_[k]['v5only_' + v]}, {v}-only {cmp_[k][v + 'only']})" if v != "v5" else "") for k in keys if v in cmp_[k]]
        fig.add_bar(x=xs, y=ys, name={"v5": "v5 entry", "A": "variant A (rsg, gate kept)", "B": "variant B (rsg, no sum route)"}[v], marker_color=C[v], error_y=dict(type="data", array=err, color=INK2, thickness=1),
                    hovertext=hov, hoverinfo="text", row=3, col=1)
SW = [("e22_hop", "headline"), ("arith2t", "arith2t-teq"), ("arith2s", "arith2s-eq"), ("shift", "sh-3hop"), ("shift", "sh-num"), ("shift", "sh-aword"), ("shift", "sh-qa")]
for r in ["rs-plain", "rs-a2", "rsg-r16", "model"]:
    xs = [f"{s}:{g}" for s, g in SW]
    d = [swap[f"{s}|{g}|{r}"]["39"][0] for s, g in SW]
    h = [swap[f"{s}|{g}|{r}"]["39"][1] for s, g in SW]
    fig.add_bar(x=xs, y=d, name=f"{r} donor", marker_color=C[r], legendgroup=r, showlegend=r == "model", hovertext=[f"{r} donor {v:.2f}" for v in d], hoverinfo="text", offsetgroup=r + "d", row=4, col=1)
    fig.add_bar(x=xs, y=h, name=f"{r} host", marker_color=C[r], marker_pattern_shape="/", legendgroup=r, showlegend=False, hovertext=[f"{r} host {v:.2f}" for v in h], hoverinfo="text", offsetgroup=r + "h", row=4, col=1)
fig.update_layout(template="plotly_dark", paper_bgcolor="#0b0b0b", plot_bgcolor=BG, font=dict(color=INK), barmode="group", bargap=0.25, bargroupgap=0.05, height=1700, width=1500,
                  title="E55: one general restart reader (rs-gen, rsg-r16) against the specialists rs-plain and rs-a2 and the v5 entry", legend=dict(orientation="h", y=1.04))
fig.update_yaxes(range=[0, 1.05], gridcolor=GRID, zerolinecolor="#474747")
fig.update_xaxes(tickangle=-40, tickfont=dict(size=10, color=INK2))
os.makedirs("figures", exist_ok=True)
fig.write_html("figures/e55_general_restart.html", include_plotlyjs="cdn")
print("figures/e55_general_restart.html")
