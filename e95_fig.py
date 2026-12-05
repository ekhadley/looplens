import json

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mechtools import *

# E95's figure: figures/e95_rhyme_ceiling.html from runs/e95/results.json (e95_tav.py).
res = json.load(open("runs/e95/results.json"))
cfg = res["chosen_config"]
BUCKETS = ["3", "4", "5+", "all"]
N = {"3": 115, "4": 49, "5+": 36, "all": 200}
V10 = {"3": 34 / 115, "4": 18 / 49, "5+": 24 / 36, "all": 76 / 200}  # v10 on g-poem with gpt-6-luna (E84)
lu = res["lineups"][res["best_lineup"]]
cell = res["chosen_cell"]
ctl = res["control"]["rhyme+global, all rows, 10 words"]
ctl_h = res["control"]["hard: rhyme+global, all rows, 10 words"]
bars = [  # (name, g-poem as built, hard version, color)
    ("text only: the 10 commonest training endings with line one's rhyme sound", ctl, ctl_h, "#8a8a8a"),
    (f"untrained logit lens, its best cell on the test (v{res['logit_best']['visit']}, offset {res['logit_best']['offset']})", res["logit_best"]["gpoem"], res["logit_best_hard"]["hard"], "#3987e5"),
    ("v10's restart reader (gpt-6-luna; not scored on the hard version)", V10, None, "#d95926"),
    (f"trained reader, one cell chosen on sel ({cell['run']}, visit {cell['visit']})", cell["gpoem"], cell["hard"], "#c98500"),
    (f"trained readers, lineup chosen on sel ({res['best_lineup'].split()[0]}, {len(lu['lines'])} lines)", lu["eval"], lu["hard"], "#e8c35a"),
    ("model's own 64 samples: share that end on the gold", res["samples64"]["p_gold"], res["samples64"]["p_gold"], "#199e70"),
    ("oracle: the model's most frequent of 64 sampled endings (no vote if it is not an option)", res["samples64"]["oracle_mode"], res["hard"]["oracle_ranked"], "#5fd3a5"),
]
fig = make_subplots(rows=2, cols=3, specs=[[{}, {}, {}], [{"colspan": 3}, None, None]], row_heights=[0.55, 0.45], vertical_spacing=0.12, horizontal_spacing=0.06,
    subplot_titles=[f"trained reader {cfg}, g-poem as built", f"trained reader {cfg}, hard version", "untrained logit lens, g-poem as built",
                    "pass rate by commit (how many of 8 samples ended on the gold). Left of each pair: g-poem as built (rare rhymes as distractors); right, hatched: hard version (the model's own other endings)"])
hover = "offset %{x}, visit %{y}: %{z:.2f}<extra></extra>"
for col, z in ((1, res["grid"][cfg]["table"]), (2, res["grid_hard"][cfg]), (3, res["logit_grid"])):
    fig.add_trace(go.Heatmap(z=z, x=list(range(10)), y=list(range(48)), zmin=0, zmax=1, colorscale="Inferno", showscale=col == 3, colorbar=dict(len=0.5, y=0.78, title="pass"), hovertemplate=hover), 1, col)
    fig.update_xaxes(title_text="tokens before the prompt's end (0 = the newline)", row=1, col=col)
fig.update_yaxes(title_text="visit (state entering it)", row=1, col=1)
for name, d, h, color in bars:
    fig.add_trace(go.Bar(name=name, x=[[("commit " + b if b != "all" else "all") + f" (n={N[b]})" for b in BUCKETS for _ in (0, 1)], ["built", "hard"] * 4],
        y=[v for b in BUCKETS for v in (d[b], h[b] if h else None)], marker_color=color, marker_pattern_shape=["", "/"] * 4,
        text=[f"{v:.2f}" if v is not None else "" for b in BUCKETS for v in (d[b], h[b] if h else None)], textposition="outside", textfont_size=9), 2, 1)
fig.update_yaxes(range=[0, 1.1], title_text="pass rate", row=2, col=1)
fig.update_layout(template="plotly_dark", height=1400, width=1700, barmode="group", margin=dict(b=260), legend=dict(orientation="v", yanchor="top", y=-0.06, x=0),
    title=dict(text="E95: can a reader trained on other couplets read the rhyme the model plans for line two? g-poem, 200 couplets; a line passes if its best-ranked option token is the gold (luna table; hard version by string match)", font_size=14))
os.makedirs("figures", exist_ok=True)
plots.write_dark_html(fig, "figures/e95_rhyme_ceiling.html")
print("figures/e95_rhyme_ceiling.html")
