import json
import sys

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mechtools import *

# E114's figure: figures/e114_coda_reader_arms.html, from runs/e114/score_<judge>.json (e114_score.py). python e114_fig.py [judge, default luna-table]
# Four panels of the 42-44 lineup's pass rate: the coda run on fewer positions, E92's held-out kinds under the same arms, one layer's write zeroed at the read position, and the edit's parts.
JUDGE = sys.argv[1] if len(sys.argv) > 1 else "luna-table"
S = json.load(open(f"runs/e114/score_{JUDGE}.json"))
ALPHA = json.load(open("runs/e114/box/e92_alpha.json"))
SETS = {"broad|orig": "broad<br>(one-step chat)", "e62_chain|orig": "E62 chains<br>(final answer<br>is an option)", "shift|orig": "shift", "shift|ans": "shift<br>+ answer option", "cand|orig": "cand",
        "cand|ans": "cand<br>+ answer option", "e92|orig": "E92<br>held-out kinds", "e92|ans": "E92<br>+ answer option", "e84|orig": "E84 families"}
GRAY, BLUE, ORANGE, GREEN, AMBER, PINK, VIOLET = "#8a8a8a", "#3987e5", "#d95926", "#199e70", "#c98500", "#e24d8b", "#9887ef"
ISO = {"model": ("unedited model", GRAY), "iso1-codas": ("reader, coda sees the read position only", ORANGE), "iso4-codas": ("reader, coda sees the last 4 positions", AMBER),
       "iso16-codas": ("reader, coda sees the last 16 positions", GREEN), "codas": ("reader, coda sees every position (E91's)", BLUE)}
ZERO = {"codas": ("reader, nothing zeroed", BLUE), "codas-nomoe19": ("layer 19's MoE write zeroed", AMBER), "codas-nomoe20": ("layer 20's MoE write zeroed", ORANGE),
        "codas-nomoe21": ("layer 21's MoE write zeroed", PINK), "codas-noattn20": ("layer 20's attention write zeroed", VIOLET)}
EDIT = {"model": ("unedited model", GRAY), "model-codamix": ("unedited, final mix forced onto the coda block", VIOLET), "codas-mean": ("reader's mean direction only (one fixed vector per visit)", GREEN),
        "codas-noq": ("reader, final-mix query direction removed from the edit", PINK), "codas-natmix": ("reader, final mix held at the unedited model's weights", AMBER), "codas": ("reader (E91's)", BLUE)}
PANELS = [("1. How much of the prompt the coda needs. The reader's edit is applied, then the coda runs on only the last positions.", ISO, list(SETS)),
          ("3. One layer's write at the read position zeroed, under the reader. Neon: layer 20's MoE overwrites the first step with the final answer.", ZERO, ["e62_chain|orig", "shift|ans", "cand|ans", "e92|ans", "shift|orig", "cand|orig", "e92|orig", "broad|orig"]),
          ("4. What the edit is. Neon: it works by raising the coda block's weight in the final mix.", EDIT, list(SETS))]
fams = list(S["e92|orig"]["codas"]["by_family"])
fig = make_subplots(rows=4, cols=1, vertical_spacing=0.1, subplot_titles=[PANELS[0][0], "2. E92's seven held-out kinds under the arms of panel 1.", PANELS[1][0], PANELS[2][0]])

def bars(row: int, arms: dict, xs: list, value, legend: str | None):
    """One panel of grouped bars; legend names the legend its arms go in (None: the arms are already in one)."""
    for a, (label, color) in arms.items():
        y = [value(a, x) for x in xs]
        fig.add_trace(go.Bar(x=[SETS.get(x, x.replace("e92-", "")) for x in xs], y=y, name=label, marker_color=color, text=[f"{v:.2f}" for v in y], textposition="outside", textfont_size=9, cliponaxis=False,
                             legend=legend, showlegend=legend is not None, hovertemplate=f"{label}<br>%{{x}}: %{{y:.3f}}<extra></extra>"), row, 1)

bars(1, ISO, PANELS[0][2], lambda a, x: S[x][a]["42-44"], "legend")
bars(2, ISO, fams, lambda a, f: S["e92|orig"][a]["by_family"][f], None)
bars(3, ZERO, PANELS[1][2], lambda a, x: S[x][a]["42-44"], "legend2")
bars(4, EDIT, PANELS[2][2], lambda a, x: S[x][a]["42-44"], "legend3")
fig.update_yaxes(range=[0, 1.1], tickvals=[0, 0.25, 0.5, 0.75, 1], gridcolor="#2c2c2c", title_text="pass rate, lines 42-44", title_font_size=10)
for k, a in enumerate(fig.layout.annotations): a.update(font_size=12, x=0, xanchor="left", yshift=44 if k == 3 else 26)  # panel 4's legend takes two rows
top = lambda axis: fig.layout[axis].domain[1] + 0.004  # a panel's legend sits between its title and its bars
leg = dict(orientation="h", yanchor="bottom", x=0, font_size=10)
mix = f"model {ALPHA['model']['44']:.2f}, reader {min(ALPHA['codas'].values()):.2f} to {max(ALPHA['codas'].values()):.2f}"
fig.update_layout(template="plotly_dark", height=1750, width=1500, barmode="group", bargap=0.22, margin=dict(t=245, b=40), legend=leg | dict(y=top("yaxis")), legend2=leg | dict(y=top("yaxis3")), legend3=leg | dict(y=top("yaxis4")),
    title=dict(text=f"E114: what E91's swap-trained coda reader needs in order to work ({JUDGE}; one box run, no retraining)"
                    "<br><span style='font-size:11px'>The reader adds a trained rank-16 edit to the state entering a coda visit (42 to 46) at the read position, lets the model's own remaining coda layers run, and reads the output. "
                    "<br>It follows a swapped-in state on two-hop chains (E91), so it is the fallback if restart readers are ruled out.<br>"
                    "Every bar is the pass rate of a three-line lineup (the reader at visits 42, 43, 44; the gold must have strictly the most votes). '+ answer option' replaces one distractor with the model's final answer.<br>"
                    "Panels 1 and 2 test the idea of running the coda on the read position alone, which would make the reader a function of that one state by construction. "
                    "Panel 3 tests whether one layer is where the final answer overwrites the first step.<br>"
                    f"Panel 4 tests the claimed mechanism. Measured coda-block weight in the final mix on E92: {mix}. Holding it at the model's value changes nothing, and forcing it to 1 without the edit does nothing.</span>", font_size=15, y=0.985, yanchor="top"))
plots.write_dark_html(fig, f"figures/e114_coda_reader_arms{'' if JUDGE == 'luna-table' else '_' + JUDGE}.html")
