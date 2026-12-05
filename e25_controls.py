#%% E25: controls and curves for the sup lenses, from cached readouts (runs/lineups/<set>_<source>_tokens.json, top 10 at all 48 visits), with no new lens.
#   python e25_controls.py replies   the model's own greedy continuation (8 tokens) of each local two-hop prompt, unspaced and with the trailing space, on NDIF -> data/s2_hop_replies.json
#   python e25_controls.py prelude   per-visit gold hits at visits 0-5 for every lens, beside a shuffled-gold baseline -> runs/lineups/e25_prelude.json
#   python e25_controls.py curves    per-visit curves of gold, final answer, best distractor and shuffled gold for every family and lens -> runs/lineups/e25_curves.json
#   python e25_controls.py failures  the v2 entry's two-hop passes cross-tabulated against the shortcut flag, the bridge's token count and the model's own continuation
# Every lens is read at the v2 entry's position: the appended <|content_text|> token for a chat prompt, the last token for plain text (lineups' "@c" sources, and the
# sup lenses trained there). A visit names the state entering it. "Names" is exact after the scoring code's normalization (scoring._norm), for gold, answer and distractors alike.
import sys

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mechtools import *

from utils import tok, gen_cached, says, data, scoring
from lineups import QS, readouts, add_sup

STAGE = sys.argv[1]
GROUPS = {  # name -> (set, which questions)
    "entity": ("clean", lambda q: q["family"] == "readout" and q["groups"]["kind"] in ("athlete", "landmark", "musician")),
    "processing": ("clean", lambda q: q["family"] == "readout" and q["groups"]["kind"] not in ("athlete", "landmark", "musician")),
    "two-hop": ("clean", lambda q: q["family"] == "multihop"),
    "typo": ("clean", lambda q: q["family"] == "typo"),
    "multilingual": ("clean", lambda q: q["family"] == "multilingual"),
    "arith {e} = ": ("arith2", lambda q: q["family"] == "arith2-eq"),
    "arith {e}=": ("arith2b", lambda q: q["family"] == "arith2-eqn"),
    "arith Compute {e} = ": ("arith2", lambda q: q["family"] == "arith2-ceq"),
    "arith chat, wsb wording": ("arith2", lambda q: q["family"] == "arith2-wsb"),
}
# lens -> its source name in lineups per set. On arith2b (plain text only) the last token is the read position, so the plain sources stand in for "@c".
LENSES = {
    "logit": {"clean": "logit@c", "arith2": "logit@c", "arith2b": "logit"},
    "jlens-final-fw160": {"clean": "jlens@c", "arith2": "jlens@c"},
    "sup-jlens-tr3271-r256o (E10)": {"clean": "e10@c", "arith2": "e10@c"},
    "sup-peterlurf-v1 (ink)": {"clean": "ink@c", "arith2": "ink@c", "arith2b": "ink"},
    "gen2-L-a1 (v2 general)": {s: "gen2-L-a1" for s in ("clean", "arith2", "arith2b")},
    "a2x-L (v2 arithmetic)": {s: "a2x-L" for s in ("clean", "arith2", "arith2b")},
    "hop2-L-a1 (two-hop)": {s: "hop2-L-a1" for s in ("clean", "arith2")},
    "hop2-L (two-hop)": {s: "hop2-L" for s in ("clean", "arith2")},
    "hop-c (two-hop)": {s: "hop-c" for s in ("clean", "arith2")},
    "gen-c-L (general)": {s: "gen-c-L" for s in ("clean", "arith2", "arith2b")},
    "gen-c-a1 (general)": {s: "gen-c-a1" for s in ("clean", "arith2")},
    "a2-logit (arithmetic)": {s: "a2-logit" for s in ("clean", "arith2", "arith2b")},
    "a2c (arithmetic)": {s: "a2c" for s in ("clean", "arith2")},
}
nm = scoring._norm
add_sup("gen2-L-a1", "a2x-L", "hop2-L-a1", "hop2-L", "hop-c", "gen-c-L", "gen-c-a1", "a2-logit", "a2c")  # readouts not cached yet are computed from the box states

def named(src, s, ids, target):
    """[question, 48] bool: whether the source's top 10 at each visit names target(q) for each question id (False where the source has no line at a visit)."""
    T, qs = readouts(src, s), QS[s]
    return np.array([[any(nm(w) == nm(target(qs[i])) for w in T[i].get(v, [])) for v in range(48)] for i in ids])

def shuffled(src, s, ids):
    """[question, 48]: for each question, the mean over the other questions of its group and kind with a different gold of whether its readout names their gold (frequent golds count as often as they occur).
    A lens that names a kind's common bridges whatever the state scores as high here as on its own gold. Questions alone in their kind get NaN."""
    T, qs = readouts(src, s), QS[s]
    sets = {i: [{nm(w) for w in T[i].get(v, [])} for v in range(48)] for i in ids}
    out = np.full((len(ids), 48), np.nan)
    for a, i in enumerate(ids):
        others = [nm(qs[j]["intermediate"]) for j in ids if qs[j]["groups"]["kind"] == qs[i]["groups"]["kind"] and nm(qs[j]["intermediate"]) != nm(qs[i]["intermediate"])]
        if others:
            out[a] = [np.mean([g in sets[i][v] for g in others]) for v in range(48)]
    return out

def best_distractor(src, s, ids):
    """[question, 48]: whether each visit names the question's strongest distractor, the one this lens names at the most visits."""
    qs = QS[s]
    per = [named(src, s, ids, lambda q, d=d: [o for o in q["options"] if o != q["intermediate"]][d]) for d in range(4)]  # [4][question, 48]
    best = np.stack([p.sum(1) for p in per]).argmax(0)
    return np.stack([per[best[a]][a] for a in range(len(ids))])

group_ids = {g: [i for i, q in QS[s].items() if keep(q)] for g, (s, keep) in GROUPS.items()}

#%% python e25_controls.py replies: the model's greedy continuation of each two-hop prompt, unspaced (as clean.jsonl) and with the trailing space (data/e22_hops.jsonl, from E22)
if STAGE == "replies":
    texts = [q["model_input"] for f in ("data/e22_hop.jsonl", "data/e22_hops.jsonl") for q in map(json.loads, open(f))]
    got = gen_cached(texts, "data/s2_hop_replies.json", per_request=60, max_new_tokens=8, do_sample=False)
    print(f"{green}{len(got)} continuations in data/s2_hop_replies.json{endc}")

#%% python e25_controls.py prelude: gold hits at visits 0-5 (the prelude, before the loop) for every lens and group, beside the shuffled-gold baseline and the late visits 43-47
if STAGE == "prelude":
    rows = []
    for lens, srcs in LENSES.items():
        for g, (s, _) in GROUPS.items():
            if s not in srcs: continue
            ids = group_ids[g]
            gold, shuf = named(srcs[s], s, ids, lambda q: q["intermediate"]), shuffled(srcs[s], s, ids)
            rows.append({"lens": lens, "group": g, "n": len(ids), "gold_0_5": gold[:, :6].mean(0).tolist(), "any_0_5": float(gold[:, :6].any(1).mean()), "shuf_0_5": np.nanmean(shuf[:, :6], 0).tolist(), "gold_43_47": float(gold[:, 43:48].mean())})
            r = rows[-1]
            print(f"{lens:30s} {g:26s} n {len(ids):3d}  gold at 0-5 " + " ".join(f"{x:.2f}" for x in r["gold_0_5"]) + f"  any of 0-5 {r['any_0_5']:.2f}  shuffled gold at 0-5 " + " ".join(f"{x:.3f}" for x in r["shuf_0_5"]) + f"  gold at 43-47 {r['gold_43_47']:.2f}")
    json.dump(rows, open("runs/lineups/e25_prelude.json", "w"))

#%% python e25_controls.py curves: per visit, the share of each group's questions whose top 10 names the gold, the final answer, the strongest distractor, and another question's gold
if STAGE == "curves":
    out = {}
    for lens, srcs in LENSES.items():
        for g, (s, _) in GROUPS.items():
            if s not in srcs: continue
            ids = group_ids[g]
            out[f"{lens}|{g}"] = {"n": len(ids), "gold": named(srcs[s], s, ids, lambda q: q["intermediate"]).mean(0).tolist(), "answer": named(srcs[s], s, ids, lambda q: q["answer"]).mean(0).tolist(),
                                  "distractor": best_distractor(srcs[s], s, ids).mean(0).tolist(), "shuffled": np.nanmean(shuffled(srcs[s], s, ids), 0).tolist(), "same": float(np.mean([nm(QS[s][i]["intermediate"]) == nm(QS[s][i]["answer"]) for i in ids]))}
            print(f"{gray}{lens} | {g}{endc}", flush=True)
    json.dump(out, open("runs/lineups/e25_curves.json", "w"))

#%% python e25_controls.py failures: the v2 entry's two-hop verdicts (gpt-6-luna, runs/clean_sup-v2-routed) against the shortcut flag, the bridge's token count and the model's continuation
if STAGE == "failures":
    replies = json.load(open("data/s2_hop_replies.json"))
    v2 = {r["id"]: r for r in map(json.loads, open("runs/clean_sup-v2-routed/results.jsonl"))}
    spaced = {q["id"]: q["model_input"] for q in map(json.loads, open("data/e22_hops.jsonl"))}
    ids = group_ids["two-hop"]
    qs = QS["clean"]
    words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]
    forms = lambda a: f"{a}|{words[int(a)]}" if a.isdigit() and int(a) <= 20 else a
    late_answer = named("gen2-L-a1", "clean", ids, lambda q: q["answer"])[:, 43:48].any(1)
    late_gold = named("gen2-L-a1", "clean", ids, lambda q: q["intermediate"])[:, [12, 24, 36, 43, 44, 45, 46, 47]].any(1)
    rows = []
    for a, i in enumerate(ids):
        q = qs[i]
        rows.append({"id": i, "pass": v2[i]["pass"], "source": q["source"], "headline": q["source"] != "new", "shortcut": q.get("shortcut"), "bridge_tokens": len(tok(" " + q["intermediate"], add_special_tokens=False)["input_ids"]),
                     "reply_first": bool(says(replies[q["model_input"]], forms(q["answer"]), first=True)), "reply_any": bool(says(replies[q["model_input"]], forms(q["answer"]))),
                     "spaced_first": bool(says(replies[spaced[i]], forms(q["answer"]), first=True)), "late_answer": bool(late_answer[a]), "gold_named": bool(late_gold[a]), "reply": replies[q["model_input"]], "spaced_reply": replies[spaced[i]]})
    json.dump(rows, open("runs/lineups/e25_failures.json", "w"), ensure_ascii=False)
    def tab(key, subset=lambda r: True):
        sub = [r for r in rows if subset(r)]
        for val in sorted({r[key] for r in sub}, key=str):
            cell = [r for r in sub if r[key] == val]
            print(f"  {key}={str(val):6s} pass {sum(r['pass'] for r in cell):3d}/{len(cell):<3d} ({np.mean([r['pass'] for r in cell]):.2f})  fails {sum(not r['pass'] for r in cell)}")
    for name, subset in [("all 450", lambda r: True), ("headline half (wsb + fresh, 218)", lambda r: r["headline"])]:
        print(f"{purple}{name}{endc}")
        for key in ["source", "shortcut", "bridge_tokens", "reply_first", "reply_any", "spaced_first", "late_answer", "gold_named"]:
            tab(key, subset)
    fails = [r for r in rows if not r["pass"]]
    print(f"{cyan}{len(fails)} failures: bridge 2+ tokens {sum(r['bridge_tokens'] > 1 for r in fails)}, continuation wrong {sum(not r['reply_first'] for r in fails)}, either {sum(r['bridge_tokens'] > 1 or not r['reply_first'] for r in fails)}; gen2-L-a1 names the answer at 43-47 on {sum(r['late_answer'] for r in fails)}, names the gold at one of the entry's visits on {sum(r['gold_named'] for r in fails)}{endc}")

#%% python e25_controls.py figure: figures/e25_curves.html from runs/lineups/e25_curves.json, a panel per group and a button per lens
if STAGE == "figure":
    C = json.load(open("runs/lineups/e25_curves.json"))
    groups, lenses = list(GROUPS), list(LENSES)
    SERIES_STYLE = [("shuffled", "another question's gold, same kind", "#8a8a85", 4), ("distractor", "strongest distractor", SERIES[2], 3), ("answer", "final answer", SERIES[1], 2), ("gold", "gold (the intermediate)", SERIES[0], 1)]  # gold drawn last, on top
    fig = make_subplots(rows=3, cols=3, subplot_titles=[f"{g} ({GROUPS[g][0]}, n={len(group_ids[g])})" for g in groups], shared_xaxes=True, shared_yaxes=True, vertical_spacing=0.07, horizontal_spacing=0.03)
    owner = []
    for lens in lenses:
        for k, g in enumerate(groups):
            c = C.get(f"{lens}|{g}")
            for key, label, color, rank in SERIES_STYLE:
                y = c[key] if c else [None] * 48
                fig.add_trace(go.Scatter(x=list(range(48)), y=y, mode="lines", name=label, legendgroup=key, legendrank=rank, showlegend=(k == 0 and lens == lenses[0]), visible=(lens == lenses[0]), line=dict(color=color, width=2 if key != "shuffled" else 1.5),
                                         hovertemplate=f"{label}<br>visit %{{x}}: %{{y:.2f}}<extra>{lens}</extra>"), row=k // 3 + 1, col=k % 3 + 1)
                owner.append(lens)
    for x, w in [(6, 0.35), (18, 0.35), (30, 0.35), (42, 0.35), (12, 0.15), (24, 0.15), (36, 0.15)]:
        fig.add_vline(x=x - 0.5, line=dict(color=f"rgba(200,200,190,{w})", width=1))
    buttons = [dict(label=lens, method="update", args=[{"visible": [o == lens for o in owner]}, {"title.text": f"Per-visit curves at the read position: {lens}"}]) for lens in lenses]
    fig.update_layout(**DARK, height=980, width=1500, title=dict(text=f"Per-visit curves at the read position: {lenses[0]}", x=0.01), updatemenus=[dict(buttons=buttons, direction="down", x=1.0, xanchor="right", y=1.07, yanchor="bottom", bgcolor="#2a2a28", font=dict(color="#e0e0dc"))],
                      legend=dict(orientation="h", y=1.035, x=0.0, yanchor="bottom"), hovermode="x unified", margin=dict(t=130, l=50, r=20, b=50))
    fig.update_yaxes(range=[0, 1.02], gridcolor="#333331", zeroline=False)
    fig.update_xaxes(range=[-0.5, 47.5], gridcolor="#333331", dtick=6)
    for c in range(1, 4): fig.update_xaxes(title_text="visit (state entering it)", row=3, col=c)
    for r in range(1, 4): fig.update_yaxes(title_text="share of questions", row=r, col=1)
    note = ("<div style='color:#d8d8d2;font:14px/1.45 sans-serif;max-width:1450px;padding:14px 18px 0'>"
            "<b>E25: what each lens names at each visit.</b> For every question, the lens's top 10 tokens at a visit are checked for four strings (exact match after the scoring code's normalization): "
            "the gold option (the intermediate), the model's final answer, the question's strongest distractor (the one this lens names at the most visits), and, as a baseline, the gold of another question of the same kind "
            "(averaged over those questions; a lens that lists a kind's usual bridges whatever the state scores as high on this as on its own gold). A curve is the share of questions. "
            "Read position: the appended &lt;|content_text|&gt; token for chat prompts (entity, processing, arith chat), the last token for plain text (two-hop, typo, multilingual, the plain arith renders). "
            "Vertical lines: pass boundaries at visits 6, 18, 30, 42 (bright) and the start of core block 3 in each pass at 12, 24, 36 (faint). Prelude is 0-5, coda 42-47. "
            "Where gold and answer are the same word (entity, processing, typo), the two curves coincide. Pick the lens with the menu at the top right. Data: runs/lineups/e25_curves.json, from e25_controls.py.</div>")
    write_dark_html(fig, "figures/e25_curves.html")
    html = open("figures/e25_curves.html").read().replace("<body>", "<body>" + note, 1)
    open("figures/e25_curves.html", "w").write(html)
    print(f"{green}figures/e25_curves.html{endc}")
