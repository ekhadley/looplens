import json

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mechtools import *

# E107's figure: figures/e107_edit_visit_rank.html from runs/e107/table.json (e107_table.py).
T = json.load(open("runs/e107/table.json"))["table"]
BV = T["by visit, rank 16"]
VISITS = [int(c.split("/")[0]) for c in BV["one-step (one, typo, multi)"]]
LEFT = ["planned words (plan, dplan, poem)", "context latents (ctx)", "E92 kinds, half a", "sums (a2, a2c, wp, chain)", "two-hop (hop)", "E92 kinds, half b"]
X = ["x: E92's 7 test kinds", "x: rhymes (g-poem, poem)", "x: pattern"]
SHORT = {"planned words (plan, dplan, poem)": "planned words", "context latents (ctx)": "context latents", "E92 kinds, half a": "E92 half a", "sums (a2, a2c, wp, chain)": "sums", "two-hop (hop)": "two-hop", "E92 kinds, half b": "E92 half b"}
C = {"left out": "#e76624", "trained": "#338ced", "split A": "#00a888", "split B": "#eb6263", "donor": "#e76624", "host": "#8a8a8a"}
NAMES = {"left out": "left out: the reader never trained on this group", "trained": "trained: the other split's reader, which did", "split A": "never-trained kind, reader of split A (trained without planned words and context latents)",
         "split B": "never-trained kind, reader of split B (trained without sums and two-hop)"}
RANKC = {0: "#d28e05", 1: "#e24d8b", 4: "#0aac23", 16: "#9887ef"}
fmt = lambda v: "" if v is None else f"{v:.2f}".replace("0.", ".", 1) if v < 1 else "1.0"

fig = make_subplots(rows=5, cols=3, specs=[[{}] * 3] * 4 + [[{"colspan": 3}, None, None]], vertical_spacing=0.055, horizontal_spacing=0.035,
    subplot_titles=[f"{g}: left out of split {'A' if i < 3 else 'B'}" for i, g in enumerate(LEFT)] + [f"{g} (no run trains on it)" for g in X]
                   + [f"edit visit {v} by rank of the edit (0 = one trained vector): rate with the group left out" for v in (17, 29, 38)]
                   + ["swap test, rank 16: the state at the edit point comes from another prompt of the same family. Share of readouts that hold a gold token of the donor prompt (a reader of the state would name it) and of the host prompt"])
shown = set()
def bar(name: str, key: str, x: list, y: list, row: int, col: int, color: str = None, group: str = None):
    fig.add_trace(go.Bar(name=name, legendgroup=group or key, showlegend=key not in shown, x=x, y=y, marker_color=color or C[key], text=[fmt(v) for v in y], textposition="outside", textfont_size=8, cliponaxis=False,
                         hovertemplate="%{x}: %{y:.2f}<extra>" + name.split(":")[0] + "</extra>"), row, col)
    shown.add(key)
for i, g in enumerate(LEFT + X):
    row, col = i // 3 + 1, i % 3 + 1
    cells = [BV[g].get(f"{v}/r16", {}) for v in VISITS]
    for key in (("left out", "trained") if g in LEFT else ("split A", "split B")):
        bar(NAMES[key], key, [str(v) for v in VISITS], [c.get(key) for c in cells], row, col)
    no = float(np.mean([c["no edit"] for c in cells if c]))
    fig.add_hline(y=no, line=dict(color="#bbbbbb", width=1, dash="dot"), annotation_text=f"no edit {no:.2f}", annotation_font_size=9, annotation_position="top left", row=row, col=col)
for col, v in enumerate((17, 29, 38), 1):
    R = T[f"by rank, visit {v}"]
    for rank in (0, 1, 4, 16):
        bar(f"rank {rank}", f"rank {rank}", [SHORT[g] for g in LEFT], [R[g].get(f"{v}/r{rank}", {}).get("left out") for g in LEFT], 4, col, RANKC[rank])
x = [[str(v) for v in VISITS for _ in "AB"], [f"{s}" for _ in VISITS for s in "AB"]]
for k, key in enumerate(("donor", "host")):
    bar(f"{key} prompt's gold in the readout (pairs of bars: split A, split B)", key, x, [T["swap"][str(v)].get(s, [None, None])[k] for v in VISITS for s in "AB"], 5, 1)
fig.update_yaxes(range=[0, 1.12], tickvals=[0, 0.25, 0.5, 0.75, 1], gridcolor="#2c2c2c")
fig.update_xaxes(tickfont_size=10)
for row in (1, 2, 3, 4): fig.update_xaxes(type="category", row=row)
for col in (1, 2, 3): fig.update_xaxes(title_text="edit visit (the state entering it is edited); passes 1, 2, 3 of the looped layers are visits 6-17, 18-29, 30-41", title_font_size=10, row=3, col=col)
fig.update_yaxes(title_text="held-out gold-vote rate", title_font_size=10, col=1)
for a in fig.layout.annotations: a.font.size = 11
fig.update_layout(template="plotly_dark", height=1750, width=1800, barmode="group", bargap=0.22, bargroupgap=0.06, margin=dict(t=175, b=40), legend=dict(orientation="h", yanchor="bottom", y=1.022, x=0, font_size=11),
    title=dict(text="E107: does it matter where a restart reader edits the state, or how large the edit is? 20 readers trained from scratch (15 edit visits at rank 16; ranks 0, 1, 4 at visits 17, 29, 38), each twice with a different set of kinds left out."
                    "<br><span style='font-size:11px'>A bar is the share of 120 held-out prompts per kind on which the readout's first option token is the gold (exact token match on the box, no judge; one seed). Rows 1-2: a group left out of one split against the same group trained in the other.</span>", font_size=14, y=0.992, yanchor="top"))
os.makedirs("figures", exist_ok=True)
plots.write_dark_html(fig, "figures/e107_edit_visit_rank.html")
print("figures/e107_edit_visit_rank.html")
