#%% E58 figure: the later-token reader against the logit lens, the J-lens and the controls, per family. From runs/e58_test/table.json (luna table) and runs/e58_test/luna*_*.json (gpt-6-luna).
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mechtools import *

T = json.load(open("runs/e58_test/table.json"))
L1, L2, LN = (json.load(open(f"runs/e58_test/{k}.json")) for k in ("luna1_target", "luna2_target", "luna1_nexttok"))
COL = {"logit 43-46": "#338ced", "jlens 43-46": "#e76624", "new 43-46": "#e8b923", "new12 44-47": "#c98a00", "logit 43-46 + new 40-42,47": "#00a888", "next 43-46": "#a06cd5", "all 43-46": "#d2b48c", "emb 0": "#888888"}
slug = lambda k: k.replace(" + ", "+").replace(" ", "_").replace(",", "_")
TARGET = ["poem", "assoc", "rba", "chain-d3", "mmh", "mlh"]
NEXT = ["c-entity", "c-proc", "c-hop", "broad", "broad-arith", "c-typo", "c-multi"]

fig = make_subplots(rows=3, cols=1, vertical_spacing=0.09, subplot_titles=[
    "gpt-6-luna, families where the gold is written later or never (bars: draw 1; markers: draw 2 where run)",
    "gpt-6-luna, families where the gold is the next token (clean's readout and two-hop, broad)",
    "luna table, every family and reader (after the luna runs, luna has never judged 8 to 37% of the later readers' tokens; the table matched luna within 1 question on poem, rba and c-proc)"])
for k, col in COL.items():
    s = slug(k)
    if s in L1:
        fig.add_trace(go.Bar(x=TARGET, y=[L1[s][f]["pass"] / L1[s][f]["n"] for f in TARGET], name=k, marker_color=col, legendgroup=k, customdata=[f"{L1[s][f]['pass']}/{L1[s][f]['n']}" for f in TARGET], hovertemplate="%{x}: %{customdata}<extra>" + k + "</extra>"), 1, 1)
    if s in L2:
        fig.add_trace(go.Scatter(x=TARGET, y=[L2[s][f]["pass"] / L2[s][f]["n"] for f in TARGET], mode="markers", marker=dict(color="#ffffff", size=7, symbol="diamond"), name=f"{k} (draw 2)", legendgroup=k, showlegend=False, offsetgroup=k, hovertemplate="%{x}: draw 2 %{y:.2f}<extra>" + k + "</extra>"), 1, 1)
    if s in LN:
        fams = [f for f in NEXT if f in LN[s]]
        fig.add_trace(go.Bar(x=fams, y=[LN[s][f]["pass"] / LN[s][f]["n"] for f in fams], name=k, marker_color=col, legendgroup=k, showlegend=False, customdata=[f"{LN[s][f]['pass']}/{LN[s][f]['n']}" for f in fams], hovertemplate="%{x}: %{customdata}<extra>" + k + "</extra>"), 2, 1)
    fams = list(T["n"])
    fig.add_trace(go.Bar(x=fams, y=[T["lineups"][f][k] / T["n"][f] for f in fams], name=k, marker_color=col, legendgroup=k, showlegend=s not in L1 and s not in LN, customdata=[f"{T['lineups'][f][k]}/{T['n'][f]}" for f in fams], hovertemplate="%{x}: %{customdata}<extra>" + k + "</extra>"), 3, 1)
fig.update_yaxes(range=[0, 1.02], title_text="pass rate", gridcolor="#333")
fig.update_layout(template="plotly_dark", barmode="group", bargap=0.2, height=1300, width=1500, paper_bgcolor="#191919", plot_bgcolor="#191919", font_size=12, margin=dict(t=170),
                  title=dict(y=0.985, text="E58: a reader of later tokens, trained on FineWeb with no task labels (sup-logit-fwlater5632-r256.new: logit lens plus a rank-256 map at each visit, target the content words 2 to 12 tokens later that are not already in the text).<br>"
                             "Read at the entry's position (appended <|content_text|> for chat, last token for plain text). Controls: next = the same reader trained on the next token; emb = the same reader on the token embedding; all = repeats of the context allowed in the target.<br>"
                             "It gains on poem (9 against 3 of 30, both luna draws) and rba (21 against 10 to 11 of 69), not on assoc; the J-lens gains more on rba and assoc. Swapped in for logit 43-46 it loses arithmetic and processing; added at 40-42 and 47 it costs nothing there.<br>"
                             "Poem's wins look like topic words of line one that happen to be the rhyme (ship/sand: land; lamp, lighthouse: night): non-option words that rhyme with line one are no more common in its top 10 than in the logit lens's. Hover for counts."))
fig.write_html("figures/e58_later_reader.html")
print("figures/e58_later_reader.html")
