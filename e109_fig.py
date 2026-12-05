import json

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mechtools import *

# E109's figure: figures/e109_kinds_curve.html from runs/e109/curve.json (e109_curve.py) and runs/e109/plan.json (e109_plan.py).
C = json.load(open("runs/e109/curve.json"))
RUNS = json.load(open("runs/e109/plan.json"))["runs"]
O, K = C["orderings"], ["01", "02", "04", "08", "15"]
COL = {"0": "#d28e05", "1": "#e24d8b", "2": "#0aac23", "3": "#9887ef", "all": "#8a8a8a"}
HELD = {o: ", ".join(RUNS[f"e109-o{o}-k01"]["test"]) for o in O}
PANELS = [("held-out hard units", "the ordering's 2 held-out hard units (of sums, plans, poem, two-hop)"), ("held-out E92 kinds", "the ordering's 4 held-out E92 kinds"), ("x: E92's 7 test kinds", "E92's 7 test kinds (no run trains on them)"),
          ("x: transl, scene", "translation and scene (no run trains on them)"), ("sums", "sums, held out (orderings 0 and 2)"), ("plans", "plans, held out (orderings 0 and 3)"), ("poem", "poem, held out (orderings 1 and 2)"),
          ("hop", "two-hop, held out (orderings 1 and 3)"), ("x: rhymes", "rhymes (no run trains on them; 'poem' is their trained relative)"), ("x: pattern", "pattern, the item after next (no run trains on it)"),
          ("trained units", "check: the run's own trained units"), (None, "check: the 6 held-out units by training epoch, 15-unit runs (0 = no edit)")]
fmt = lambda v: f"{v:.2f}".replace("0.", ".", 1) if v < 1 else "1.0"
fig = make_subplots(rows=3, cols=4, vertical_spacing=0.09, horizontal_spacing=0.035, subplot_titles=[t for _, t in PANELS])
shown = set()
def bar(o: str, x: list, y: list, row: int, col: int, hover: list = None):
    name = "trained on all 21 units" if o == "all" else f"ordering {o} (held out: {HELD[o]})"
    fig.add_trace(go.Bar(name=name, legendgroup=o, showlegend=o not in shown, x=x, y=y, marker_color=COL[o], text=[fmt(v) for v in y], textposition="outside", textfont_size=8, cliponaxis=False,
                         customdata=hover or [""] * len(x), hovertemplate="%{x} units: %{y:.2f}<br>%{customdata}<extra>" + name.split(" (")[0] + "</extra>"), row, col)
    shown.add(o)
for i, (g, _) in enumerate(PANELS):
    row, col = i // 4 + 1, i % 4 + 1
    if g is None:
        for o in O: bar(o, [str(e) for e in range(5)], C["epochs"][o]["15"], row, col)
        continue
    for o in O:
        if g not in O[o]: continue
        ks = [k for k in K if k in O[o][g]]
        bar(o, [str(int(k)) for k in ks], [O[o][g][k] for k in ks], row, col, ["trained: " + ", ".join(RUNS[f"e109-o{o}-k{k}"]["units"]) for k in ks])
    if g in C["x"] and "all 21" in C["x"][g]: bar("all", ["21"], [C["x"][g]["all 21"]], row, col, ["trained: every unit"])
    no = [O[o][g]["no edit"] for o in O if g in O[o] and "no edit" in O[o][g]]
    if no: fig.add_hline(y=float(np.mean(no)), line=dict(color="#bbbbbb", width=1, dash="dot"), annotation_text=f"no edit {np.mean(no):.2f}", annotation_font_size=9, annotation_position="top left", row=row, col=col)
fig.update_yaxes(range=[0, 1.12], tickvals=[0, 0.25, 0.5, 0.75, 1], gridcolor="#2c2c2c")
fig.update_xaxes(type="category", tickfont_size=10)
for col in range(1, 4): fig.update_xaxes(title_text="units the reader trained on (the first n of its ordering)", title_font_size=10, row=3, col=col)
fig.update_xaxes(title_text="training epoch", title_font_size=10, row=3, col=4)
fig.update_yaxes(title_text="held-out gold-vote rate", title_font_size=10, col=1)
for a in fig.layout.annotations: a.font.size = 11
fig.update_layout(template="plotly_dark", height=1150, width=1800, barmode="group", bargap=0.2, bargroupgap=0.06, margin=dict(t=185, b=50), legend=dict(orientation="h", yanchor="bottom", y=1.035, x=0, font_size=11),
    title=dict(text="E109: does a restart reader read kinds of prompt it never trained on better when it trains on more kinds?"
                    "<br><span style='font-size:11px'>21 readers trained from scratch on the first 1, 2, 4, 8 and 15 of 15 units (a unit is one kind of training row or a group of near-duplicates), in four random orderings; each ordering holds 6 other units out of all of its runs. "
                    "Every run sees the same number of training rows, so only the number of kinds differs.<br>A bar is the share of up to 120 held-out prompts per kind on which the readout's first option token is the gold "
                    "(exact token match on the box, no judge; one seed; mean of edit visits 26 and 38). Hover a bar for the units that run trained on.</span>", font_size=14, y=0.992, yanchor="top"))
os.makedirs("figures", exist_ok=True)
plots.write_dark_html(fig, "figures/e109_kinds_curve.html")
print("figures/e109_kinds_curve.html")
