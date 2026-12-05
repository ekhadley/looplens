#%% E76 figure: the eight cells (base x later-token map x FineWeb mean) per family, gpt-6-luna, lines 43-46 at the entry's position. From runs/e76/scores.json (e76_test.py score).
import plotly.graph_objects as go

from mechtools import *

S = json.load(open("runs/e76/scores.json"))
CELLS = {"logit": "#7fb8f5", "logit-m": "#338ced", "Lmap": "#f2d77a", "Lmap-m": "#c99a00", "jlens": "#f5a77a", "jlens-m": "#e76624", "Jmap": "#8fe0c8", "Jmap-m": "#00a888"}
NAMES = {"logit": "logit lens", "logit-m": "logit lens - FineWeb mean", "Lmap": "logit + later-token map", "Lmap-m": "logit + map - mean", "jlens": "J-lens", "jlens-m": "J-lens - mean", "Jmap": "J-lens + map", "Jmap-m": "J-lens + map - mean (full stack)"}
FAMS = ["poem", "assoc", "rba", "dm", "mmh", "mlh", "chain-d2", "chain-d3", "c-hop", "c-entity", "c-proc", "broad", "broad-arith"]
fig = go.Figure()
for c, col in CELLS.items():
    k = S["counts"][c]
    fig.add_trace(go.Bar(x=FAMS + ["story mean", "cost mean"], y=[k[f] / S["n"][f] for f in FAMS] + [S["story"][c], S["cost"][c]], name=NAMES[c], marker_color=col,
                         customdata=[f"{k[f]}/{S['n'][f]}" for f in FAMS] + [f"{S['story'][c]:.3f}", f"{S['cost'][c]:.3f}"], hovertemplate="%{x}: %{customdata}<extra>" + NAMES[c] + "</extra>"))
fig.add_vline(x=8.5, line_color="#888", line_dash="dot")
fig.add_vline(x=12.5, line_color="#888", line_dash="dot")
fig.update_yaxes(range=[0, 1.02], title_text="pass rate (gpt-6-luna)", gridcolor="#333")
fig.update_layout(template="plotly_dark", barmode="group", bargap=0.18, height=720, width=1600, paper_bgcolor="#191919", plot_bgcolor="#191919", font_size=12, margin=dict(t=170),
                  title=dict(y=0.975, font_size=13, text="E76: stacking three task-free pieces: a base (logit lens or J-lens), a later-token map trained on FineWeb (target: new content words 2 to 12 tokens later),<br>"
                             "and the FineWeb mean log-probability subtracted. Lines 43-46 as a submission at the entry's position, judged with gpt-6-luna.<br>"
                             "Left of the first dotted line: target families (gold not the next token). Between the lines: cost families (gold is the next token).<br>"
                             "Story mean = mean of poem, assoc, rba. Light bars: no mean subtracted; dark bars: mean subtracted. Hover for counts."))
fig.write_html("figures/e76_stack.html")
print("figures/e76_stack.html")
