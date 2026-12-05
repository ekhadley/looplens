#%% E52 figure: v5 against v7 per family (gpt-6-luna on NDIF readouts), and the chat-ending variants on broad's renders. From runs/e52_compare.json (python e52_compare.py table).
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mechtools import *

C = json.load(open("runs/e52_compare.json"))["families"]
BLUE, ORANGE, AQUA, GRAY = "#338ced", "#e76624", "#00a888", "#888888"

def band(r, who):
    """the two gpt-6-luna draws' range as an error bar around the first draw, where a second draw exists"""
    if f"{who}_draw2" not in r: return 0, 0
    a, b = r[who], r[f"{who}_draw2"]
    return max(b - a, 0) / r["n"], max(a - b, 0) / r["n"]

fig = make_subplots(rows=2, cols=1, vertical_spacing=0.18, subplot_titles=[
    "v5 against v7 per family, same questions. Error bars: the second gpt-6-luna draw on the same readouts (mlh, mlt, typoh, clean typo and multilingual). Elsewhere luna flips 0 to 5 per family on identical readouts (E48; here 3 of 100 on the C stand-in).",
    "Chat endings on broad's 268 questions (br-a ends <|message_model|><|content_text|>, br-b ends after the user turn, br-c a reply prefilled with 'The answer is'), shift's sh-noturn, and cand2's prefilled replies"])
fams = [r for r in C if r["set"] not in ("renders", "variant")]
x = [f"{r['set'].split()[0]} {r['family']}" for r in fams]
for who, col in (("v5", BLUE), ("v7", ORANGE)):
    hi_lo = [band(r, who) for r in fams]
    fig.add_trace(go.Bar(x=x, y=[r[who] / r["n"] for r in fams], name=who, marker_color=col, marker_line_width=0, legendgroup=who,
                         error_y=dict(type="data", symmetric=False, array=[h for h, _ in hi_lo], arrayminus=[l for _, l in hi_lo], color="#dddddd", thickness=1.5, width=3),
                         customdata=[f"{r[who]}/{r['n']} (v5-only {r['v5only']}, v7-only {r['v7only']})" for r in fams], hovertemplate="%{x}<br>" + who + ": %{customdata}<extra></extra>"), 1, 1)

# panel 2: arms per ending
get = lambda s, fam, v7run: next(r for r in C if r["set"] == s and r["family"] == fam and r["v7run"] == v7run)
broad = get("broad", "broad", "e52_v7_broad")
arms = {"v5": BLUE, "v7": ORANGE, "variant: chat lineup, no append": AQUA}
cells = [("broad, normal render", broad["v5"], broad["v7"], None, 268)]
for fam in ("br-a", "br-b", "br-c"):
    r = get("renders", fam, "e52_v7_render")
    var = next((v["v7"] for v in C if v["set"] == "variant" and v["family"] == fam), None)
    cells.append((fam, r["v5"], r["v7"], var, r["n"]))
sh = get("shift", "sh-noturn", "e52_v7_shift")
cells.append(("sh-noturn", sh["v5"], sh["v7"], get("variant", "sh-noturn", "e52_var")["v7"], sh["n"]))
for fam in ("dm", "poem"):
    r = get("cand2", fam, "e52_v7_cand2")
    cells.append((f"cand2 {fam} (prefilled)", r["v5"], r["v7"], get("variant", fam, "e52_var")["v7"], r["n"]))
for k, (arm, col) in enumerate(arms.items()):
    pts = [(c[0], c[1 + k], c[4]) for c in cells if c[1 + k] is not None]
    fig.add_trace(go.Bar(x=[p[0] for p in pts], y=[p[1] / p[2] for p in pts], name=arm, marker_color=col, marker_line_width=0, legendgroup=arm, showlegend=k == 2,
                         customdata=[f"{p[1]}/{p[2]}" for p in pts], hovertemplate="%{x}<br>" + arm + ": %{customdata}<extra></extra>"), 2, 1)
fig.update_yaxes(range=[0, 1.02], title_text="pass rate", gridcolor="#333")
fig.update_layout(template="plotly_dark", barmode="group", bargap=0.25, bargroupgap=0.06, height=1100, width=1500, paper_bgcolor="#191919", plot_bgcolor="#191919", font_size=12,
                  title="E52: v7 = v5 plus read-position rules (word start; chat ending <|content_text|>; no model turn: append <|message_model|><|content_text|>). gpt-6-luna, NDIF. Hover for counts.")
fig.write_html("figures/e52_position_rules.html")
print("figures/e52_position_rules.html")
