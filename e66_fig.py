#%% E66 figures: figures/e66_passes.html (U8) and figures/e66_wrongbridge.html (U6), from runs/e66/u8_rates.json and runs/e66/u6_rates.json.
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mechtools import *
from mechtools.plots import SERIES, write_dark_html

BLUE, ORANGE, GRAY = SERIES[0], SERIES[1], "#8a8a8a"
U8 = json.load(open("runs/e66/u8_rates.json"))
FAMS = ["two-hop", "sh-qa", "sh-lang", "sh-chat", "sh-num", "sh-3hop", "arith2-eq", "chain", "mmh", "e62-chain", "broad", "readout"]
LINES = ["p1", "p2", "p3", "L44", "L45", "ctrl"]
NAMES = {"p1": "output, 1 pass", "p2": "output, 2 passes", "p3": "output, 3 passes", "L44": "logit lens 44", "L45": "logit lens 45", "ctrl": "control"}

fig = make_subplots(rows=3, cols=4, subplot_titles=[f"{f} (n={U8[f]['n']})" for f in FAMS], vertical_spacing=0.1, horizontal_spacing=0.04, shared_yaxes=True)
for k, f in enumerate(FAMS):
    R = U8[f]
    for key, ci, color, label in [("gold", "gold_ci", BLUE, "names the gold (intermediate)"), ("answer", "answer_ci", ORANGE, "names the final answer")]:
        if R["p1"][key] is None or (key == "answer" and R["n_answer"] < 10): continue
        y = [R[ln][key] for ln in LINES]
        fig.add_bar(x=[NAMES[ln] for ln in LINES], y=y, name=label, marker_color=color, legendgroup=key, showlegend=k == 0, row=k // 4 + 1, col=k % 4 + 1,
                    error_y=dict(type="data", symmetric=False, array=[R[ln][ci][1] - v for ln, v in zip(LINES, y)], arrayminus=[v - R[ln][ci][0] for ln, v in zip(LINES, y)], thickness=1, width=2, color="#bbbbbb"),
                    hovertemplate=f"{f}<br>%{{x}}<br>{label}: %{{y:.2f}}<extra></extra>")
fig.update_layout(title="E66 (U8): the model's own output after 1, 2, 3 passes, read as a one-line lens at the entry's read position<br><sup>gpt-6-luna; a bar is the share of questions whose line names the option, with 95% Wilson intervals. "
    "<sup>Answer rates only where the final answer was put among the options (e61_opts.with_answer; e62 chains have it already). Control: another question's 1-pass output against this question's options. broad and readout are one-step (cost).</sup>",
    barmode="group", bargap=0.25, bargroupgap=0.08, height=1100, margin=dict(t=150), legend=dict(orientation="h", y=1.06, x=0), template="plotly_dark", paper_bgcolor="#111", plot_bgcolor="#1a1a1a")
fig.update_yaxes(range=[0, 1.02], gridcolor="#333")
fig.update_xaxes(tickangle=40, tickfont=dict(size=9))
write_dark_html(fig, "figures/e66_passes.html")

U6 = json.load(open("runs/e66/u6_rates.json"))
PICK = [("logit", "44", "logit lens 44"), ("jlens", "44", "J-lens 44"), ("gen", "44", "general sup lens 44"), ("gen", "45", "general sup lens 45"), ("gen-early", "any", "general lens, any of 1-5"),
        ("rsg", "38", "rs-gen restart 38"), ("passes", "p1", "output, 1 pass"), ("passes", "p2", "output, 2 passes"), ("passes", "p1L44", "logit 44 after 1 pass"), ("passes", "p2L44", "logit 44 after 2 passes")]
fig = make_subplots(rows=1, cols=2, subplot_titles=[f"strong set (n={U6['logit']['strong']['44']['n']}): the two-hop answer is the second hop from the model's bridge", f"weak set (n={U6['logit']['weak']['44']['n']}): wrong one-token bridge, wrong two-hop answer"], shared_yaxes=True, horizontal_spacing=0.05)
for c, subset in enumerate(["strong", "weak"]):
    for key, color, label in [("model", BLUE, "names the model's (wrong) bridge"), ("true", ORANGE, "names the true bridge"), ("distractor", GRAY, "names another option (mean of 3)")]:
        V = [U6[r][subset][ln] for r, ln, _ in PICK]
        err = dict(type="data", symmetric=False, array=[v[f"{key}_ci"][1] - v[key] for v in V], arrayminus=[v[key] - v[f"{key}_ci"][0] for v in V], thickness=1, width=2, color="#bbbbbb") if key != "distractor" else None
        fig.add_bar(x=[n for _, _, n in PICK], y=[v[key] for v in V], name=label, marker_color=color, legendgroup=key, showlegend=c == 0, error_y=err, row=1, col=c + 1, hovertemplate=f"%{{x}}<br>{label}: %{{y:.2f}}<extra></extra>")
fig.update_layout(title="E66 (U6): wrong-bridge items, plain-text two-hop at the last token. Does a reader name the bridge the model took, or the true one? <br><sup>gpt-6-luna, 95% Wilson intervals. "
    "A reader of the state should name the model's bridge. The logit lens's true-bridge rate is what the state itself carries; rates above it come from the reader.</sup>",
    barmode="group", bargap=0.25, bargroupgap=0.08, height=680, margin=dict(t=160), legend=dict(orientation="h", y=1.12, x=0), template="plotly_dark", paper_bgcolor="#111", plot_bgcolor="#1a1a1a")
fig.update_yaxes(range=[0, 1.02], gridcolor="#333")
fig.update_xaxes(tickangle=35)
write_dark_html(fig, "figures/e66_wrongbridge.html")
print("figures/e66_passes.html, figures/e66_wrongbridge.html")
