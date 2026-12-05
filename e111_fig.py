import json

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mechtools import *

# E111's figure: figures/e111_where_absent.html. The plain lenses' gold-vote rate at every visit (runs/e111/rates.json, from e111_box.py on E107's held-out rows) beside E107's
# restart readers at their edit visits (runs/e107/table.json), per group of kinds. The shaded band is where E59's full-position swap found that the read position does not yet carry
# the answer (two-hop before 36, sums before 42, rhymes never), so a reader of that state alone should be near its floor there.
R = json.load(open("runs/e111/rates.json"))
BV = json.load(open("runs/e107/table.json"))["table"]["by visit, rank 16"]
E92A, E92B = ["alphafirst", "color", "heavier", "opposite", "place", "riddle", "seqnum", "unscramble"], ["animal", "count", "numfact", "pass", "pronoun", "row", "sport"]
GROUPS = {  # E107's groups: title -> (kinds, E107's key, E59's first visit at which the read position carries the answer, or 48 for never, or None if not measured)
    "two-hop": (["hop"], "two-hop (hop)", 36), "sums": (["a2", "a2c", "wp", "chain"], "sums (a2, a2c, wp, chain)", 42),
    "rhymes (never trained)": (["x-g-poem", "x-poem"], "x: rhymes (g-poem, poem)", 48), "one-step (one, typo, multi)": (["one", "typo", "multi"], "one-step (one, typo, multi)", None),
    "planned words": (["plan", "dplan", "poem"], "planned words (plan, dplan, poem)", None), "context latents": (["ctx"], "context latents (ctx)", None),
    "E92 kinds, half a": (E92A, "E92 kinds, half a", None), "E92 kinds, half b": (E92B, "E92 kinds, half b", None),
    "E92's 7 test kinds (never trained)": ([f"x-{k}" for k in ("emoji", "taller", "convert", "rhyme", "speaker", "food", "weather")], "x: E92's 7 test kinds", None),
    "translation, scene (never trained)": (["x-transl", "x-scene"], "x: transl, scene", None), "pattern (never trained)": (["x-pattern"], "x: pattern", None),
}
LENS = {"logit": ("logit lens (untrained)", "#338ced"), "jlens": ("J-lens (untrained)", "#e76624"), "gen": ("gen sup lens (sup-logit-tr21522-r256oa)", "#00a888"), "supj": ("sup-jlens-tr3271-r256o", "#d28e05")}
RS = {"trained": ("restart reader, trained on the kind", "#9887ef"), "left out": ("restart reader, kind left out of training", "#e24d8b")}
mean = lambda lens, kinds, v: float(np.mean([R[lens][k][v] for k in kinds]))

def restart(key):
    """{line: ([visits], [rates])} for E107's rank-16 readers of a group: trained and left out, or for kinds that both splits train or neither does, the mean of the two splits."""
    cells = {int(c.split("/")[0]): d for c, d in BV[key].items()}
    vs = sorted(cells)
    if "trained" in cells[vs[0]]: return {k: (vs, [cells[v][k] for v in vs]) for k in ("trained", "left out")}
    both = [float(np.mean([cells[v][s] for s in ("split A", "split B") if s in cells[v]])) for v in vs]
    return {"trained" if key.startswith("one-step") else "left out": (vs, both)}

names = list(GROUPS)
fig = make_subplots(rows=5, cols=3, specs=[[{}] * 3] * 4 + [[{"colspan": 3}, None, None]], vertical_spacing=0.055, horizontal_spacing=0.035,
                    subplot_titles=names + ["", "mean gold-vote rate inside the shaded band (visits 6 to the band's end, at E107's edit visits), per reader"])
shown = set()
summary = defaultdict(dict)
for i, g in enumerate(names):
    kinds, key, arrive = GROUPS[g]
    row, col = i // 3 + 1, i % 3 + 1
    if arrive is not None:
        fig.add_vrect(x0=0.5, x1=min(arrive, 47.5) - 0.5, fillcolor="#8a8a8a", opacity=0.22, line_width=0, layer="below", exclude_empty_subplots=False, row=row, col=col)
    for lens, (label, c) in LENS.items():
        y = [mean(lens, kinds, v) for v in range(1, 48)]
        fig.add_trace(go.Scatter(x=list(range(1, 48)), y=y, mode="lines", line=dict(color=c, width=2), name=label, legendgroup=lens, showlegend=lens not in shown,
                                 hovertemplate=f"{label}<br>visit %{{x}}: %{{y:.2f}}<extra></extra>"), row, col)
        shown.add(lens)
    for line, (vs, y) in restart(key).items():
        label, c = RS[line]
        fig.add_trace(go.Scatter(x=vs, y=y, mode="lines+markers", line=dict(color=c, width=2, dash="dot"), marker=dict(size=8, color=c), name=label, legendgroup=line, showlegend=line not in shown,
                                 hovertemplate=f"{label}<br>edit visit %{{x}}: %{{y:.2f}}<extra></extra>"), row, col)
        shown.add(line)
        if arrive is not None: summary[g][label] = float(np.mean([r for v, r in zip(vs, y) if v < arrive]))
    m = float(np.mean([R["model"][k] for k in kinds]))
    fig.add_hline(y=m, line=dict(color="#bbbbbb", width=1, dash="dot"), annotation_text=f"model's own output {m:.2f}", annotation_font_size=9, annotation_position="top left", row=row, col=col)
    if arrive is not None:
        vs = [v for v in sorted(int(c.split("/")[0]) for c in BV[key]) if v < arrive]
        for lens, (label, c) in LENS.items(): summary[g][label] = float(np.mean([mean(lens, kinds, v) for v in vs]))
        summary[g]["model's own output"] = m
COLORS = {**{l: c for l, c in LENS.values()}, **{l: c for l, c in RS.values()}, "model's own output": "#8a8a8a"}
for label in COLORS:
    gs = [g for g in summary if label in summary[g]]
    y = [summary[g][label] for g in gs]
    fig.add_trace(go.Bar(x=gs, y=y, name=label, marker_color=COLORS[label], showlegend=label == "model's own output", text=[f"{v:.2f}" for v in y], textposition="outside", textfont_size=9, cliponaxis=False,
                         hovertemplate=f"{label}<br>%{{x}}: %{{y:.2f}}<extra></extra>"), 5, 1)
fig.update_yaxes(range=[0, 1.08], tickvals=[0, 0.25, 0.5, 0.75, 1], gridcolor="#2c2c2c")
for row in (1, 2, 3, 4): fig.update_xaxes(range=[0.5, 47.5], tickvals=[1, 6, 12, 18, 24, 30, 36, 42, 47], gridcolor="#2c2c2c", row=row)
for col in (1, 2, 3): fig.update_xaxes(title_text="visit (the state entering it; passes of the loop are 6-17, 18-29, 30-41)", title_font_size=10, row=4, col=col)
fig.update_yaxes(title_text="held-out gold-vote rate", title_font_size=10, col=1)
for a in fig.layout.annotations: a.font.size = 11
fig.update_layout(template="plotly_dark", height=1750, width=1800, barmode="group", bargap=0.2, margin=dict(t=200, b=40), legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font_size=11),
    title=dict(text="E111: what each reader scores where the answer is not yet at the read position. Plain lenses read the state entering each visit; a restart reader edits it and runs the model on."
                    "<br><span style='font-size:11px'>Same held-out rows as E107 (up to 120 per kind), same vote rule: the readout's first option token is the gold's (exact token, no judge, one seed).<br>"
                    "Shaded: E59's full-position swap found the read position does not yet decide the answer there (two-hop before 36, sums before 42; rhymes never).<br>"
                    "A reader of the state alone should sit near its floor in the band; a high score there came from elsewhere (the prompt, via later layers, or a trained prior).<br>Rhymes' restart line is the mean of two readers that never saw rhymes; split B's trained on planned-word kinds. The sup lenses dip at 18 and 30, where they read another state than they were trained on.</span>", font_size=14, y=0.992, yanchor="top"))
plots.write_dark_html(fig, "figures/e111_where_absent.html")
json.dump(summary, open("runs/e111/summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
