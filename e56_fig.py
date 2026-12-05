#%% E56 figure: per family, questions passed by each arm's lines 37-40 (host's gold, and the donor's gold for the swapped and donor-edit arms), gpt-6-luna. figures/e56_rsgen_story.html
import json

import plotly.graph_objects as go

from mechtools import *

rep = json.load(open("runs/e56/report_gpt-6-luna.json"))
FAMS = ["assoc", "rba", "mmh", "poem"]
ARMS = [("zero", "no edit (model's own output, 1 line)"), ("zonly", "fixed part z alone"), ("swap", "donor's state, no edit"), ("rsg", "rs-gen edit (v10's lines)"), ("swap_rsg", "donor's state, then the edit"), ("ddelta", "edit computed on the donor's state, added to the host's")]
fig = go.Figure()
for k, (arm, name) in enumerate(ARMS):
    fig.add_bar(name=name, x=FAMS, y=[rep[f"{f}/{arm}"]["pass_host"] / rep[f"{f}/{arm}"]["n"] for f in FAMS], marker_color=SERIES[k % len(SERIES)],
                text=[f"{rep[f'{f}/{arm}']['pass_host']}/{rep[f'{f}/{arm}']['n']}" for f in FAMS], textposition="outside")
for arm in ("swap_rsg", "ddelta"):
    fig.add_scatter(name=f"{arm}: passes judged against the donor's question", x=FAMS, y=[rep[f"{f}/{arm}"]["pass_donor"] / rep[f"{f}/{arm}"]["n"] for f in FAMS], mode="markers", marker=dict(symbol="x", size=11, color="white" if arm == "swap_rsg" else "gray"))
fig.update_layout(barmode="group", title="E56: rs-gen's lines 37-40 on story families. The state at the read position does not matter; the edit's state-dependent term works from any prompt's state<br><sup>Share of questions passed (gpt-6-luna). Bars: judged against the host's question. Crosses: the same readouts judged against the donor's question (rba's donor is the mirror story, whose gold is the host's other role).</sup>", yaxis_title="share passed", yaxis_range=[0, 1.05], height=600)
write_dark_html(fig, "figures/e56_rsgen_story.html")
print(f"{green}wrote figures/e56_rsgen_story.html{endc}")
