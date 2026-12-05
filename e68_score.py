#%% E68, Tav side: score the patchscope runs of e68_box.py (runs/e68/<family>.json).
# Every reader is judged as lines of one submission per (question, reader), on the question's answer-in-options form (e61_opts.with_answer: one distractor replaced by the final answer,
# when the row has a usable one), so a line votes for the gold, for the final answer, for a distractor or for nothing. Readers: the patchscope per carrier (lines = visits), the logit lens and
# the J-lens (same visits), rs-gen (lines 37-40), the model's own next token, and the controls per carrier: another question's state of the same family (same), the family's mean state (mean),
# the carrier unpatched (prior). Also the E57 first-token rule for the final answer: some top-10 token equals the answer's first token as the model would write it.
import hashlib
import random
from concurrent.futures import ThreadPoolExecutor

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from transformers import AutoTokenizer

from mechtools import *

from utils import TableJudge, evaluate, scoring
from e61_opts import with_answer

FAMS = ["hop", "arith", "chain", "mmh", "broad"]
VISITS = ["24", "36", "40", "42", "44"]
RS = ["37", "38", "39", "40"]
SUFFIX = os.environ.get("E68_SUFFIX", "")
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
nm = lambda s: scoring._norm(str(s))

def load(fam):
    R = json.load(open(f"runs/e68/{fam}{SUFFIX}.json"))
    ids = list(R["items"])
    order = ids[:]
    random.Random(1).shuffle(order)
    same = {i: next(j for j in order[a + 1:] + order[:a] if nm(R["items"][j]["intermediate"]) != nm(R["items"][i]["intermediate"])) for a, i in enumerate(order)}  # another question with another gold
    return R, same

def readers(R, same, i):
    """{reader: [(line label, tokens)]} for question i."""
    b, out = R["base"][i], {}
    for c in R["carriers"]:
        out[f"ps:{c}"] = [(v, R["ps"][i][c][v]) for v in VISITS]
        out[f"same:{c}"] = [(v, R["ps"][same[i]][c][v]) for v in VISITS]
        out[f"mean:{c}"] = [(v, R["ps_mean"][c][v]) for v in VISITS]
        out[f"prior:{c}"] = [("prior", R["prior"][c])]
    out["logit"] = [(v, b["logit"][v]) for v in VISITS]
    out["jlens"] = [(v, b["jlens"][v]) for v in VISITS]
    out["rs"] = [(v, b["rs"][v]) for v in RS]
    out["next"] = [("next", b["next"])]
    return out

def judge_rows(fam, R, same, judge_model, keep=lambda reader: True):
    """{(id, reader, line): voted option or None}; calls cached in runs/e68/<judge>_<family>."""
    subs, qs = [], {}
    for i, q in R["items"].items():
        qa = with_answer(q | {"id": i}) or (q | {"id": i})
        for reader, lines in readers(R, same, i).items():
            if not keep(reader): continue
            key = f"{i}#{reader}"
            subs.append({"id": key, "readouts": [{"layer": v, "tokens": x} for v, x in lines]})
            qs[key] = qa | {"id": key}
    name = f"{'table' if judge_model == 'luna-table' else 'luna'}_{fam}{SUFFIX}"
    jd = TableJudge() if judge_model == "luna-table" else None
    if jd: print(f"{gray}{fam}: luna has never judged {jd.unknown(qs, subs):.1%} of these tokens against their options{endc}")
    card = ThreadPoolExecutor().submit(evaluate, subs, name=name, model=judge_model, judge=jd, questions=qs, out_dir=f"runs/e68/{name}").result()
    print(f"{gray}{name}: calls made {card['run']['judge_calls_made']}, reused {card['run']['judge_calls_reused']}, cost ${card['run']['judge_cost_usd']}{endc}")
    votes = {}
    for r in map(json.loads, open(f"runs/e68/{name}/results.jsonl")):
        assert r["status"] == "judged", r
        i, reader = r["id"].split("#")
        for v, _ in readers(R, same, i)[reader]:
            votes[i, reader, v] = r["layer_votes"].get(v)
    return votes

def first_tokens(ans):
    """The answer's first token as the model would write it, with and without a leading space, normalized."""
    return {nm(tok.decode([tok(s, add_special_tokens=False)["input_ids"][0]])) for s in (str(ans), " " + str(ans))} - {""}

def rates(R, same, votes, reader, v, ids):
    """(gold rate, answer rate, first-token answer rate) of one line over ids; the answer rates are over the questions with a usable final answer (nan if none)."""
    items = R["items"]
    has = [i for i in ids if with_answer(items[i] | {"id": i})]
    gold = np.mean([nm(votes[i, reader, v] or "") == nm(items[i]["intermediate"]) for i in ids])
    ans = np.mean([nm(votes[i, reader, v] or "") == nm(items[i]["answer"]) for i in has]) if has else np.nan
    ft = np.mean([bool(first_tokens(items[i]["answer"]) & {nm(x) for x in dict(readers(R, same, i)[reader])[v]}) for i in has]) if has else np.nan
    return gold, ans, ft

#%% look at the tokens: a few questions per family, every carrier at every visit, beside the logit lens

show_tokens = False
if show_tokens:
    n_show = 3
    for fam in FAMS:
        if not os.path.exists(f"runs/e68/{fam}{SUFFIX}.json"): continue
        R, same = load(fam)
        print(f"{purple}=== {fam} ==={endc}")
        for c, x in R["prior"].items(): print(f"{gray}prior {c:>10}: {x}{endc}")
        for i in list(R["items"])[:n_show]:
            q = R["items"][i]
            print(f"{cyan}{i}: gold {q['intermediate']!r} answer {q['answer']!r}; next {R['base'][i]['next'][:5]}{endc}")
            for v in VISITS:
                print(f"  {v} logit {R['base'][i]['logit'][v][:6]} jlens {R['base'][i]['jlens'][v][:6]}")
                for c in R["carriers"]: print(f"     {c:>10} {R['ps'][i][c][v][:8]}")
            print(f"  rs {[R['base'][i]['rs'][v][:4] for v in RS]}")

#%% judge the readers (luna table or gpt-6-luna) and save per-question line verdicts to runs/e68/votes_<judge>.json: {family: {"<id>|<reader>|<line>": [gold, answer, first-token answer]}}

judge_all = False
if judge_all:
    # judge_model = "luna-table"
    judge_model = "gpt-6-luna"
    fams = os.environ.get("E68_FAMS", ",".join(FAMS)).split(",")
    # keep = lambda reader: True
    keep = lambda reader: reader in ("logit", "jlens", "rs", "next", "ps:ident") or (reader.split(":")[-1] in ("chat_empty", "answer") and not reader.startswith("prior"))  # luna: three carriers fixed by design, controls for two (mmh also has ident's)
    path = f"runs/e68/votes_{judge_model}{SUFFIX}.json"
    out = json.load(open(path)) if os.path.exists(path) else {}
    for fam in fams:
        R, same = load(fam)
        votes = judge_rows(fam, R, same, judge_model, keep)
        items = R["items"]
        cells = out.setdefault(fam, {})
        for (i, rd, v), o in votes.items():
            has = with_answer(items[i] | {"id": i}) is not None
            toks = {nm(x) for x in dict(readers(R, same, i)[rd])[v]}
            cells[f"{i}|{rd}|{v}"] = [nm(o or "") == nm(items[i]["intermediate"]), (nm(o or "") == nm(items[i]["answer"])) if has else None, bool(first_tokens(items[i]["answer"]) & toks) if has else None]
        json.dump(out, open(path, "w"))
        print(f"{green}{fam}: {len(votes)} lines judged into {path}{endc}")

#%% the rate table: per family, reader and line, gold / answer / first-token answer rate over all questions

print_rates = False
if print_rates:
    # judge_model = "luna-table"
    judge_model = "gpt-6-luna"
    V = json.load(open(f"runs/e68/votes_{judge_model}{SUFFIX}.json"))
    for fam, cells in V.items():
        acc = defaultdict(list)
        for k, x in cells.items():
            i, rd, v = k.split("|")
            acc[rd, v].append(x)
        mean = lambda xs, j: np.mean([x[j] for x in xs if x[j] is not None]) if any(x[j] is not None for x in xs) else np.nan
        print(f"{purple}=== {fam} ({judge_model}): gold / answer (in options) / answer (first token) ==={endc}")
        for rd in sorted({rd for rd, _ in acc}, key=lambda r: (r.split(":")[-1], r)):
            print(f"{cyan}{rd:>18}: " + "  ".join(f"{v} {mean(acc[rd, v], 0):.2f}/{mean(acc[rd, v], 1):.2f}/{mean(acc[rd, v], 2):.2f}" for (r, v) in acc if r == rd) + endc)

#%% cross-fit: per family pick the patchscope cell (carrier, visit) with the highest gold rate on one half, score it on the other half, both ways; beside the lenses at the chosen visit,
# rs-gen's best line (chosen the same way) and the controls at the chosen cell. Saves runs/e68/crossfit_<judge>.json.

crossfit = False
if crossfit:
    # judge_model = "luna-table"
    judge_model = "gpt-6-luna"
    V = json.load(open(f"runs/e68/votes_{judge_model}{SUFFIX}.json"))
    half = lambda i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2
    res = {}
    for fam, cells in V.items():
        ids = sorted({k.split("|")[0] for k in cells})
        carriers = sorted({k.split("|")[1][3:] for k in cells if k.split("|")[1].startswith("ps:")})
        res[fam] = {}
        for tag, vis in [("any", VISITS), ("pre44", VISITS[:-1])]:
            got = defaultdict(list)  # reader -> per-question [gold, ans, ft] on the scored half
            picks = []
            for s in (0, 1):
                sel, test = [i for i in ids if half(i) == s], [i for i in ids if half(i) != s]
                g = lambda rd, v, qs: np.mean([cells[f"{i}|{rd}|{v}"][0] for i in qs])
                c, v = max(((c, v) for c in carriers for v in vis), key=lambda cv: g(f"ps:{cv[0]}", cv[1], sel))
                rsv = max(RS, key=lambda v: g("rs", v, sel)) if f"{ids[0]}|rs|37" in cells else None
                picks.append((c, v, rsv))
                for name, rd, line in [("patchscope", f"ps:{c}", v), ("logit", "logit", v), ("jlens", "jlens", v), ("rs-gen", "rs", rsv), ("same", f"same:{c}", v), ("mean", f"mean:{c}", v), ("prior", f"prior:{c}", "prior"), ("next", "next", "next")]:
                    if f"{test[0]}|{rd}|{line}" in cells: got[name] += [cells[f"{i}|{rd}|{line}"] for i in test]
            mean = lambda xs, j: float(np.mean([x[j] for x in xs if x[j] is not None])) if any(x[j] is not None for x in xs) else None
            res[fam][tag] = {"picks": picks, **{name: [mean(xs, 0), mean(xs, 1), mean(xs, 2), len(xs)] for name, xs in got.items()}}
            f2 = lambda x: "  -  " if x is None else f"{x:.2f}"
            print(f"{purple}{fam} {tag} ({judge_model}), picks {picks}{endc}")
            print(f"{cyan}" + "  ".join(f"{name} {f2(r[0])}/{f2(r[1])}/{f2(r[2])}" for name, r in res[fam][tag].items() if name != "picks") + endc)
    json.dump(res, open(f"runs/e68/crossfit_{judge_model}{SUFFIX}.json", "w"), indent=1)

#%% the figure: per family, gold and final-answer rates by visit for the patchscope (one carrier), the logit lens and the J-lens, with the model's own next token and rs-gen's best line
# as reference lines (gpt-6-luna). Writes figures/e68_patchscope.html.

make_figure = True
if make_figure:
    carrier = "chat_empty"
    # carrier = "answer"
    V = json.load(open(f"runs/e68/votes_gpt-6-luna{SUFFIX}.json"))
    title = {"hop": "two-hop (e22_hop), last token", "arith": "two-step arithmetic `{e} = `, last token", "chain": "chain (chat sums), appended token", "mmh": "mmh (chat two-hop), appended token", "broad": "one-step chat (broad), appended token"}
    fams = [f for f in FAMS if f in V]
    fig = make_subplots(rows=1, cols=len(fams), shared_yaxes=True, horizontal_spacing=0.025, subplot_titles=[f"{title[f]} (n {len({k.split('|')[0] for k in V[f]})})" for f in fams])
    def rate(cells, rd, v, j):
        xs = [x[j] for k, x in cells.items() if k.split("|")[1] == rd and k.split("|")[2] == v and x[j] is not None]
        return float(np.mean(xs)) if xs else None
    bars = [(f"ps:{carrier}", 0, "patchscope: gold", "#f5a142"), (f"ps:{carrier}", 1, "patchscope: final answer", "#f5a14266"), ("logit", 0, "logit lens: gold", "#5aa9e6"), ("jlens", 0, "J-lens: gold", "#7bd389"),
        (f"same:{carrier}", 0, "control, another question's state: gold", "#999999"), (f"mean:{carrier}", 0, "control, family mean state: gold", "#555555")]
    for c, f in enumerate(fams, 1):
        for rd, j, name, color in bars:
            ys = [rate(V[f], rd, v, j) for v in VISITS]
            if all(y is None for y in ys): continue
            fig.add_trace(go.Bar(x=VISITS, y=ys, name=name, marker_color=color, legendgroup=name, showlegend=c == 1, hovertemplate=f"{name} at %{{x}}: %{{y:.2f}}<extra></extra>"), row=1, col=c)
        for rd, v, j, name, color, dash in [("next", "next", 0, "model's own next token: gold", "#e05d5d", "dash"), ("next", "next", 1, "model's own next token: final answer", "#e05d5d", "dot")] + [("rs", max(RS, key=lambda v: rate(V[f], "rs", v, 0)), 0, "rs-gen best line 37-40: gold", "#c39bd3", "dash")]:
            y = rate(V[f], rd, v, j)
            if y is None: continue
            fig.add_trace(go.Scatter(x=[VISITS[0], VISITS[-1]], y=[y, y], mode="lines", line=dict(color=color, dash=dash, width=2), name=name, legendgroup=name, showlegend=c == 1, hovertemplate=f"{name}: {y:.2f}<extra></extra>"), row=1, col=c)
        fig.update_xaxes(title_text="visit (state entering it)", type="category", row=1, col=c)
    fig.update_yaxes(range=[0, 1.02], title_text="share of questions whose line votes for it", row=1, col=1)
    fig.update_layout(template="plotly_dark", paper_bgcolor="#111", plot_bgcolor="#181818", barmode="group", height=560, width=1800, font=dict(size=11), bargap=0.15,
        legend=dict(orientation="h", y=1.12, yanchor="bottom", x=0), margin=dict(t=150, l=60, r=20, b=60))
    fig.update_annotations(font_size=11)
    header = (f"<h2>E68: a patchscope on Inkling 2 Mini</h2><p>For each question, the whole state at the read position entering visit v (active block, completed blocks, pre-loop copies, previous pass's block sums) "
        f"is put at the last position of a fixed carrier prompt that holds nothing of the question (here the empty chat turn read at the appended <code>&lt;|content_text|&gt;</code>; the other carriers give the same picture), "
        "the model runs its remaining layers, and the top 10 next tokens are one line. Each line is judged by gpt-6-luna on the question's options with one distractor replaced by the final answer "
        "(no final answer in broad, which is one-step). Bars: share of questions whose line votes for the gold intermediate (or for the final answer). Dashed red: the model's own next token unpatched; "
        "dotted red: its final-answer rate; dashed purple: rs-gen's best restart line. Grey bars: the same carrier with another question's state, or the family's mean state. "
        "From 42 on, the patchscope's rates match the model's own next token's; before 42 it names little beyond the controls, except the final answer on two-hop (from 36).</p>")
    html = fig.to_html(include_plotlyjs="cdn", full_html=False)
    open("figures/e68_patchscope.html", "w").write(f"<html><head><meta charset='utf-8'><style>body{{background:#111;color:#ddd;font-family:sans-serif;margin:20px}} p{{max-width:1500px;line-height:1.4}}</style></head><body>{header}{html}</body></html>")
    print(f"{green}figures/e68_patchscope.html{endc}")
