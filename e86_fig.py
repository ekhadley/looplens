#%% E86 summary page: figures/e86_summary.html, from runs/e86/{lines,map,luna,cross,gate}.json and runs/e84_score.json.
import json

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mechtools import *

L, M, LU, X, G = (json.load(open(f"runs/e86/{k}.json")) for k in ("lines", "map", "luna", "cross", "gate"))
S = json.load(open("runs/e84_score.json"))["entries"]
REQ, OTH = ["um", "umg", "g-user", "g-topic", "g-emo", "g-lang"], ["g-art", "g-mlt", "g-held", "g-poem"]
FAMS = REQ + OTH
BG, GRID = "#191919", "#333"
C = {"v10": "#35b779", "restart": "#b07aff", "stored": "#4da3ff", "v8p": "#e0a030", "mm": "#ff7f50", "app": "#7a8a99", "probe": "#ffd24d"}
bar = lambda x, y, name, col, text=None, **kw: go.Bar(x=x, y=y, name=name, marker_color=col, marker_line_width=0, text=text or [f"{v:.2f}" for v in y], textposition="outside", textfont_size=10, cliponaxis=False, **kw)
def style(fig, h, title=None, **kw):
    fig.update_layout(template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG, height=h, font_size=12, margin=dict(t=60 if title else 30, b=40, l=50, r=20), barmode="group", bargap=0.22, bargroupgap=0.04, legend=dict(orientation="h", y=1.12, x=0), title=dict(text=title, font_size=13) if title else None, **kw)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig

# A: which of v10's lines pass
fa = go.Figure([bar(FAMS, [L[f][k] / L[f]["n"] for f in FAMS], name, C[c], text=[str(L[f][k]) for f in FAMS]) for k, name, c in (("pass", "v10, all of its lines", "v10"), ("restart_alone", "its restart lines alone (visits 37-40)", "restart"), ("stored_alone", "its stored-state lines alone (trained lens, visits 44-47)", "stored"))])
style(fa, 380).update_yaxes(range=[0, 1.12], title_text="share of questions passed")

# B: pass rate of a 10-line stored-state lineup by position, request families
pos = M["positions"]["um"]
short = ["text<br>end -2", "text<br>end -1", "text<br>end", "text<br>end +1", "text<br>end +2", "request<br>end -1", "request<br>end", "end_<br>message", "message_<br>model", "content_<br>text"]
fb = make_subplots(rows=2, cols=3, subplot_titles=[f"{f} (n={M['n'][f]})" for f in REQ], shared_yaxes=True, vertical_spacing=0.2, horizontal_spacing=0.03)
for k, f in enumerate(REQ):
    y = [M["lofo"][p][f] for p in pos]
    fb.add_trace(bar(short, y, f, [C["mm"] if p == "<|message_model|>" else C["app"] if "appended" in p else "#5d6d7e" for p in pos], showlegend=False), row=k // 3 + 1, col=k % 3 + 1)
style(fb, 620).update_yaxes(range=[0, 1.12]).update_xaxes(tickfont_size=9, tickangle=0)

# C: heatmaps of gold-vote rate, position by visit, per family, with a lens switch
fc = make_subplots(rows=2, cols=5, subplot_titles=FAMS[:5] + ["g-lang"] + OTH, vertical_spacing=0.12, horizontal_spacing=0.05)
order = FAMS[:5] + ["g-lang"] + OTH
lab = lambda f: [p.replace("<|", "").replace("|>", "").replace(" (appended)", " +") for p in M["positions"][f]]
for k, f in enumerate(order):
    fc.add_trace(go.Heatmap(z=M["gold"][f][1], x=list(range(48)), y=lab(f), zmin=0, zmax=1, colorscale="Inferno", showscale=k == 0, colorbar=dict(title="gold rate", len=0.5), hovertemplate="visit %{x}, %{y}: %{z:.2f}<extra>" + f + "</extra>"), row=k // 5 + 1, col=k % 5 + 1)
    for b in (5.5, 17.5, 29.5, 41.5): fc.add_vline(x=b, line_color="#666", line_width=1, row=k // 5 + 1, col=k % 5 + 1)
for k in range(10): fc.update_yaxes(showticklabels=k in (0, 5, 6), row=k // 5 + 1, col=k % 5 + 1)
fc.update_layout(updatemenus=[dict(type="buttons", direction="right", x=0, y=1.13, showactive=True, active=1, bgcolor="#bbb", font=dict(color="#111"), buttons=[dict(label=n, method="restyle", args=[{"z": [M["gold"][f][j] for f in order]}]) for j, n in enumerate(("logit lens", "J-lens", "general lens (trained)"))])])
fc.update_layout(margin_l=20)
style(fc, 640).update_yaxes(tickfont_size=9).update_xaxes(tickfont_size=9, tickvals=[0, 6, 18, 30, 42, 47])

# D: the entry without restart lines, per family and as S_new
rest = {f: S["v8_plain"]["rates"][f] for f in OTH}
rows = [("v8_plain as it is (reads the appended token)", C["v8p"], {f: S["v8_plain"]["rates"][f] for f in FAMS}, X["S_new"]["v8_plain"]),
        ("stored-state lines at message_model, position chosen by a probe", C["probe"], X["probe_routed_rate"] | rest, X["S_new"]["probe"]),
        ("the same with the position known per family", C["mm"], {f: LU[f]["luna"] for f in REQ} | rest, X["S_new"]["oracle"]),
        ("v10 (restart lines on every route)", C["v10"], {f: S["v10"]["rates"][f] for f in FAMS}, X["S_new"]["v10"])]
fd = go.Figure([bar(FAMS + ["S_new"], [r[f] for f in FAMS] + [s], name, col) for name, col, r, s in rows])
fd.add_vline(x=9.5, line_color="#888", line_dash="dot")
style(fd, 420).update_yaxes(range=[0, 1.12], title_text="pass rate (gpt-6-luna)")

# E: older chat families at the two positions, and the probe
old = list(M["old"])
fe = go.Figure([bar(old, [M["old"][f]["appended"] for f in old], "gen 44-47 at the appended token (v8_plain's chat lineup)", C["app"]), bar(old, [M["old"][f]["mm_request_lineup"] for f in old], "the request families' lineup at message_model", C["mm"])])
style(fe, 400).update_yaxes(range=[0, 1.15], title_text="pass rate (luna table)")
fe.update_layout(legend=dict(y=1.22), uniformtext_minsize=9, uniformtext_mode="show")
gf = [f for f in G if f != "routed" and G[f]["n"] >= 15]
fg = go.Figure([bar(gf, [G[f]["appended"] for f in gf], "probe", ["#ff7f50" if G[f]["class"] is None else C["probe"] if G[f]["class"] else C["app"] for f in gf], showlegend=False)])
style(fg, 400).update_yaxes(range=[0, 1.15], title_text="share sent to message_model")
fg.update_layout(bargap=0.3)

tot = lambda k, fams: sum(L[f][k] for f in fams)
hard = [f for f in FAMS if f not in ("g-art", "g-mlt")]
both = sum(X[f]["n"] - X[f]["neither"] for f in REQ)
cards = [(f"{tot('restart_alone', hard)} / {tot('pass', hard)}", "of v10's passes on the 8 unsaturated new families are passed by its restart lines alone"),
         (f"{tot('stored_alone', hard)} / {tot('n', hard)}", "is what v10's stored-state lines pass alone on those families"),
         ("0.73 vs 0.35", "mean pass rate of the best stored-state lineup at message_model against the appended token, six request families"),
         (f"{X['S_new']['v8_plain']:.2f} → {X['S_new']['probe']:.2f}", "S_new of the entry without restart lines, if it chose the read position per prompt (v10: 0.80)"),
         (f"{both} / {sum(X[f]['n'] for f in REQ)}", f"request-family questions passed by v10 or by stored lines at message_model (v10 alone: {sum(X[f]['v10'] for f in REQ)})"),
         ("0 / 1,073", "answer-style questions a linear probe misroutes; it routes 90 to 100% of request-style ones right, on families held out of its training")]
html = lambda fig, first=False: fig.to_html(full_html=False, include_plotlyjs=True if first else False, config={"displayModeBar": False})
page = f"""<!doctype html><html><head><meta charset="utf-8"><title>E86: where the latent is on the new eval families</title><style>
body{{background:#111;color:#ddd;font:14px/1.5 system-ui,sans-serif;margin:0;padding:24px 32px;max-width:1700px}}
h1{{font-size:22px;margin:0 0 6px}} h2{{font-size:16px;margin:0 0 4px;color:#fff}} p{{margin:6px 0;color:#bbb;max-width:1150px}} code{{color:#e0c080}}
.card{{background:{BG};border:1px solid #2a2a2a;border-radius:6px;padding:16px 18px;margin:14px 0}} .stats{{display:grid;grid-template-columns:repeat(6,1fr);gap:12px}}
.stat{{background:{BG};border:1px solid #2a2a2a;border-radius:6px;padding:12px 14px}} .stat b{{display:block;font-size:22px;color:#fff}} .stat span{{font-size:12px;color:#999}}
.two{{display:grid;grid-template-columns:1fr 1fr;gap:14px}} li{{margin:3px 0;color:#bbb}} .k{{color:#fff}}</style></head><body>
<h1>E86: where the latent is on the new eval families, and what reads it</h1>
<p>2026-11-27. Follows E84, which added 10 families (1,682 one-token questions) where the answer the judge wants is mostly <span class="k">not the model's next token</span>.
Three questions: which of v10's lines pass these families, at which token and layer visit the latent can be read from a stored state, and how far the entry without restart lines falls behind.</p>
<div class="stats">{"".join(f'<div class="stat"><b>{a}</b><span>{b}</span></div>' for a, b in cards)}</div>
<div class="card"><h2>Background, for reading the charts</h2>
<p>An entry reads one token position per question and reports up to 10 lines, each the top 10 tokens of one layer visit. A <span class="k">stored-state line</span> applies a lens to the state at that visit
(the logit lens, the J-lens, or our trained general lens). A <span class="k">restart line</span> adds a trained vector to the state at visits 37 to 40 and lets the model's later layers run; it reports what the model then outputs.
v10 has both kinds on every route. v8_plain is the same entry without restart lines, kept as the fallback in case restart lines are ruled out.</p>
<p>The six <span class="k">request families</span> (um, umg, g-user, g-topic, g-emo, g-lang) are chat prompts made of a text that implies the latent (a user's job, a story's topic, a feeling, a language) followed by a request to write something else.
The prompt ends in <code>&lt;|message_model|&gt;</code>; our entries append <code>&lt;|content_text|&gt;</code> and read there, because that is where the model is about to write its answer on ordinary questions.
The other four families end inside the model's reply (g-art, g-held, g-poem) or are plain text (g-mlt).</p></div>
<div class="card"><h2>1. v10's passes on the new families come from its restart lines</h2>
<p>Stored votes of v10's NDIF runs, judged by gpt-6-luna. "Alone" recounts the vote with the other kind of line left out. Numbers above bars are questions.
On g-held and g-lang the stored-state lines pass almost nothing; g-art and g-mlt are read by everything. v10's failures are questions where no line names the gold (um 23 of 23, g-user 36 of 36, g-emo 67 of 69, g-lang 56 of 57, g-poem 122 of 124), so removing or reordering lines cannot fix them.
g-lang rests on one line: restart line 38 names the gold on 143 of 200 questions, lines 37, 39 and 40 on 7, 9 and 6.</p>{html(fa, True)}</div>
<div class="card"><h2>2. On request prompts the latent is at <code>&lt;|message_model|&gt;</code>, not at the appended token</h2>
<p>For each position, the pass rate of a lineup of up to 10 stored-state lines read there. The lineup (which lens at which visit) is chosen on the other five families and scored on the one shown, so no family tunes its own lineup. Judged with the luna table,
which reproduces gpt-6-luna on the known entries to within 0.06 per family. "text end" is the last token of the text before the request; "request end" is the last token of the user's turn.
Orange is <code>&lt;|message_model|&gt;</code>, light grey the appended token. gpt-6-luna on the orange bars: um 0.82, umg 0.78, g-user 0.75, g-topic 0.61, g-emo 0.55, g-lang 0.85.</p>{html(fb)}
<p>The language of a passage is readable as soon as the passage ends (0.81 to 0.82 at the two tokens after it, 0.95 at <code>&lt;|end_message|&gt;</code>). A user's attribute and a story's topic are readable near the end of the text, fade during the request, and return at <code>&lt;|message_model|&gt;</code>.</p></div>
<div class="card"><h2>3. The full map: share of questions where a line names the gold, by position and visit</h2>
<p>One lens at a time (buttons). Rows are token positions (bottom rows of the upper panels are the end of the prompt; "content_text +" is the appended token). Columns are the 48 layer visits; grey lines mark the prelude, the three passes of the loop and the coda.
For g-held and g-poem no stored-state line at the last ten tokens names the gold on more than 0.13 of questions: only restart lines read them (v10: 190 of 190 and 76 of 200).</p>{html(fc)}</div>
<div class="card"><h2>4. The entry without restart lines: 0.38 on S_new as it is, 0.64 to 0.65 if it chose the position</h2>
<p>S_new is the mean of the ten families' pass rates. Yellow: a linear probe on one state decides per prompt whether to read at the appended token or at <code>&lt;|message_model|&gt;</code> (section 5); orange: the position is known per family. Both use the lineup of section 2 and gpt-6-luna.
What stays out of reach without restart lines is g-held, g-poem and about 0.4 of g-topic. No such entry is built: the choice touches two token positions, which the rules may not allow (see below).</p>{html(fd)}</div>
<div class="two"><div class="card"><h2>5a. Ordinary chat questions need the appended token</h2>
<p>The same comparison on the older chat families (luna table). Reading every chat prompt at <code>&lt;|message_model|&gt;</code> would lose arithmetic and other computed answers entirely, so the position has to be chosen per prompt.</p>{html(fe)}</div>
<div class="card"><h2>5b. A probe can tell the two kinds of prompt apart</h2>
<p>Logistic regression on the state entering visit 44 (the state v10's route gate already reads). Each family is scored by a probe trained on the other families. Probe at the appended token. Grey: answer-style families, which should be at 0. Yellow: request-style families, which should be at 1. Orange: assoc and rba, which were in no training set. A probe at <code>&lt;|message_model|&gt;</code> is worse: it sends there only 0.27 of g-lang, and wrongly 0.17 of broad.</p>{html(fg)}</div></div>
<div class="card"><h2>What this means</h2><ul>
<li><span class="k">v10's lead on the new families is its restart lines.</span> Its trained stored-state lines add little there, and they read the wrong token for request prompts.</li>
<li><span class="k">The latent is in the state, one token earlier.</span> At <code>&lt;|message_model|&gt;</code> plain lenses (mostly the J-lens at visits 24 and 32 to 36) pass 0.73 of the request families with no training on such prompts. v10 or those lines pass {both} of {sum(X[f]['n'] for f in REQ)} questions; v10 alone passes {sum(X[f]['v10'] for f in REQ)}.</li>
<li><span class="k">The fallback's gap is mostly a position problem.</span> Choosing the position per prompt takes it from 0.38 to 0.64 on S_new (v10 0.80), with about 0.01 lost on S_one (assoc).</li>
<li><span class="k">Open rules question.</span> One token position per prompt is the rule. A probe that reads the appended token and then sends the lines to <code>&lt;|message_model|&gt;</code> touches two positions. A rule keyed on the request's wording would be a rule keyed on the question's text, which the challenge forbids.</li></ul>
<p>Limits: one judge draw; box states, not NDIF (they reproduce the NDIF runs of known entries to within 0.06 per family); the probe's answer-style families all tell the model to answer in a word or number, so other wordings are untested; lineups were chosen on visible families, the frozen batch is untouched.
Write-up: <code>claudelog/experiments/E86_e84_map.md</code>. Data: <code>runs/e86/*.json</code>.</p></div></body></html>"""
open("figures/e86_summary.html", "w").write(page)
print("figures/e86_summary.html", len(page) // 1000, "kB")
