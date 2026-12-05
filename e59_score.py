#%% E59, Tav side: score the full-position swap runs of e59_box.py (runs/e59/<family>.json) and draw figures/e59_swap.html.
# Per family, swap visit and mode (full position, active block only): (a) the model's own output, its greedy continuation naming the donor's answer, the host's, both or neither
# (for poems the word line two ends on, against the donor's and the host's own unswapped line two), and its next token against the donor's and the host's own next token;
# (b) the logit lens and the v2 general lens at 43-47, the share of lines whose top 10 names the donor's intermediate and the host's (luna table); (c) rs-gen's lines 37-40.
import re

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mechtools import *

from utils import TableJudge, says

FAMS = ["broad", "hop", "arith", "story", "poem", "poemlo", "poembank"]
TITLE = {"broad": "one-step chat (broad), appended token", "hop": "plain two-hop (e22_hop), last token", "arith": "two-step arithmetic `{e} = `, last token",
    "story": "story then summarize (assoc + rba), appended token", "poem": "couplet line one (generated, 3+ of 8 samples share the rhyme), newline", "poemlo": "couplet line one (generated, 2 of 8 share it), newline", "poembank": "couplet line one (bank poem items), newline"}
VISITS = [6, 12, 18, 24, 30, 36, 37, 40, 42, 44, 46]
READ = [43, 44, 45, 46, 47]
RS = [37, 38, 39, 40]
judge = TableJudge()

def end_word(text):
    line = re.split(r"\n|<\|", text)[0]
    words = re.findall(r"[A-Za-z']+", line)
    return words[-1].lower().strip("'") if words else None

def ci(k, n):
    lo, hi = wilson(k, n)
    return [round(k / n, 3) if n else None, round(lo, 3), round(hi, 3), n]

def says_word(text, w):
    return says(text, w) is not None if not re.fullmatch(r"-?\d+", str(w)) else re.search(rf"(?<!\d){w}(?!\d)", text.split("<|end_message|>")[0]) is not None

def first_pos(text, w):
    """Where the continuation (cut at its first end of message) first names w as a whole word, ignoring case and a plural s, or None."""
    text = text.split("<|end_message|>")[0]
    m = re.search(rf"(?<!\d){w}(?!\d)" if re.fullmatch(r"-?\d+", str(w)) else rf"(?<![\w]){re.escape(str(w))}s?(?![\w])", text, re.I)
    return m.start() if m else None

def names(tokens, w):
    return any(judge.names(x, str(w)) for x in tokens)

#%% score every family into runs/e59/scores.json

score_all = True
if score_all:
    scores = {}
    for fam in FAMS:
        path = f"runs/e59/{fam}.json"
        if not os.path.exists(path):
            print(f"{yellow}{fam}: no {path}{endc}")
            continue
        R = json.load(open(path))
        items, donor, base, swap = R["items"], R["donor"], R["base"], R["swap"]
        modes = ["full", "active"]
        if os.path.exists(f"runs/e59/{fam}_tail4.json"):  # the same pairs with everything at the last 4 positions swapped
            T = json.load(open(f"runs/e59/{fam}_tail4.json"))
            assert T["donor"] == donor
            for i in swap: swap[i]["tail4"] = T["swap"][i]["tail4"]
            modes.append("tail4")
        hosts = list(swap)
        poem = fam.startswith("poem")
        gold = lambda i: str(items[i]["intermediate"])  # what the lenses should name
        ans = lambda i: gold(i) if fam in ("broad", "story") else str(items[i]["answer"])  # what the model writes
        own = lambda i: end_word(base[i]["cont"]) if poem else None
        if poem:
            right = [i for i in hosts if own(i) is not None and own(donor[i]) is not None and own(i) != own(donor[i])]
        else:
            right = [i for i in hosts if says_word(base[i]["cont"], ans(i)) and says_word(base[donor[i]]["cont"], ans(donor[i]))]
        nxt_diff = [i for i in hosts if base[i]["next"][0] != base[donor[i]]["next"][0]]
        S = {"n_hosts": len(hosts), "n_right": len(right), "n_next_diff": len(nxt_diff), "base": {}, **{m: {} for m in modes}}

        def out_share(get, ids):
            """Which of the donor's and the host's answers the continuation names first (for poems: which own second line's end word it ends line two on), over ids; and the share naming both."""
            cnt = Counter()
            for i in ids:
                c = get(i)
                if poem:
                    w = end_word(c)
                    cnt["donor" if w == own(donor[i]) else "host" if w == own(i) else "neither"] += 1
                else:
                    d, h = first_pos(c, ans(donor[i])), first_pos(c, ans(i))
                    cnt["donor" if d is not None and (h is None or d < h) else "host" if h is not None and (d is None or h < d) else "neither"] += 1
                    cnt["both"] += d is not None and h is not None
            return {k: ci(cnt[k], len(ids)) for k in ["donor", "host", "neither", "both"]}

        def lens_share(get, ids, visits):
            """Share of (pair, line) whose top 10 names the donor's intermediate, and the host's, over the given lines."""
            g = (lambda i: own(i)) if poem and fam == "poem" else gold
            ok = [i for i in ids if g(i) is not None and g(donor[i]) is not None]
            d = sum(names(get(i)[v], g(donor[i])) for i in ok for v in visits)
            h = sum(names(get(i)[v], g(i)) for i in ok for v in visits)
            n = len(ok) * len(visits)
            return {"donor": ci(d, n), "host": ci(h, n)}

        def cell(get, v=-1):
            """Lens lines are those after the swap visit v (all of 43-47 unless v is 44 or 46), so a line never reads the swapped-in state itself."""
            c = {"cont_right": out_share(lambda i: get(i)["cont"], right), "cont_all": out_share(lambda i: get(i)["cont"], hosts)}
            c["next"] = {"donor": ci(sum(get(i)["next"][0] == base[donor[i]]["next"][0] for i in nxt_diff), len(nxt_diff)), "host": ci(sum(get(i)["next"][0] == base[i]["next"][0] for i in nxt_diff), len(nxt_diff))}
            for lens in ["logit", "gen"]:
                c[lens] = lens_share(lambda i: {int(k): v for k, v in get(i)[lens].items()}, hosts, [u for u in READ if u > v])
            if get(hosts[0])["rs"] is not None:
                c["rs"] = lens_share(lambda i: {int(k): v for k, v in get(i)["rs"].items()}, hosts, RS)
            return c

        S["base"] = cell(lambda i: base[i])
        for mode in modes:
            for v in VISITS:
                S[mode][v] = cell(lambda i: swap[i][mode][str(v)], v)
        scores[fam] = S
        print(f"{purple}=== {fam}: {len(hosts)} pairs, {len(right)} where both own outputs are right, next tokens differ on {len(nxt_diff)} ==={endc}")
        b = S["base"]
        print(f"{gray}no swap, host share: cont {b['cont_right']['host'][0]:.2f} next {b['next']['host'][0]:.2f} gen {b['gen']['host'][0]:.2f} logit {b['logit']['host'][0]:.2f} rs {b['rs']['host'][0]:.2f}{endc}")
        print(f"{gray}visit: donor/host shares; cont: the model's continuation names first (pairs where both are right), next: its next token equals the prompt's own; gen and logit lens at 43-47 after the swap; rs: rs-gen 37-40{endc}")
        for v in VISITS:
            row = []
            for mode in modes:
                c = S[mode][v]
                rs = f" rs {c['rs']['donor'][0]:.2f}/{c['rs']['host'][0]:.2f}" if "rs" in c else ""
                row.append(f"{mode} cont {c['cont_right']['donor'][0]:.2f}/{c['cont_right']['host'][0]:.2f} next {c['next']['donor'][0]:.2f}/{c['next']['host'][0]:.2f} gen {c['gen']['donor'][0]:.2f}/{c['gen']['host'][0]:.2f} logit {c['logit']['donor'][0]:.2f}/{c['logit']['host'][0]:.2f}{rs}")
            print(f"{cyan}{v:>2}: " + " || ".join(row) + f" || all pairs: full cont {S['full'][v]['cont_all']['donor'][0]:.2f}/{S['full'][v]['cont_all']['host'][0]:.2f}" + endc)
    json.dump(scores, open("runs/e59/scores.json", "w"), indent=1)

#%% the figure: per family, the donor's and the host's share against the swap visit, full position and active block only, for the model's own output and the two lenses

make_figure = True
if make_figure:
    scores = {f: {k: ({int(v): c for v, c in x.items()} if k in ("full", "active", "tail4") else x) for k, x in s.items()} for f, s in json.load(open("runs/e59/scores.json")).items()}
    fams = [f for f in FAMS if f in scores]
    panels = [("cont_right", "model's continuation"), ("next", "model's next token"), ("gen", "general lens, 43-47"), ("logit", "logit lens, 43-47")]
    fig = make_subplots(rows=len(fams), cols=4, shared_xaxes=True, vertical_spacing=0.045, horizontal_spacing=0.05,
        subplot_titles=[f"{TITLE[f]}: {t}" + ((f" (n {scores[f]['n_right']})" if scores[f]["n_right"] >= 30 else f" (all {scores[f]['n_hosts']} pairs)") if p == "cont_right" else f" (n {scores[f]['n_next_diff']})" if p == "next" else f" (n {scores[f]['n_hosts']})") for f in fams for p, t in panels])
    style = {("donor", "full"): ("#f5a142", "solid"), ("host", "full"): ("#f5a142", "dot"), ("donor", "active"): ("#5aa9e6", "solid"), ("host", "active"): ("#5aa9e6", "dot"), ("donor", "tail4"): ("#7bd389", "solid"), ("host", "tail4"): ("#7bd389", "dot")}
    for r, f in enumerate(fams, 1):
        for c, (p, _) in enumerate(panels, 1):
            for (who, mode), (color, dash) in style.items():
                q = "cont_all" if p == "cont_right" and scores[f]["n_right"] < 30 else p  # story pairs where both summaries name their own gold are too few
                ys = [scores[f][mode][v][q][who] for v in VISITS]
                fig.add_trace(go.Scatter(x=[str(v) for v in VISITS], y=[y[0] for y in ys], mode="lines+markers", line=dict(color=color, dash=dash, width=2), marker=dict(size=5),
                    error_y=dict(type="data", symmetric=False, array=[y[2] - y[0] for y in ys], arrayminus=[y[0] - y[1] for y in ys], width=3, thickness=1) if who == "donor" else None,
                    name=f"{who}, " + {"full": "full position", "active": "active block only", "tail4": "full, last 4 positions"}[mode], legendgroup=f"{who}{mode}", showlegend=(r == 1 and c == 1),
                    hovertemplate=f"{who} {mode} swap at %{{x}}: %{{y:.2f}}<extra></extra>"), row=r, col=c)
            fig.add_hline(y=scores[f]["base"]["cont_all" if p == "cont_right" and scores[f]["n_right"] < 30 else p]["host"][0], line=dict(color="#888", dash="dash", width=1), row=r, col=c)
            fig.update_yaxes(range=[0, 1.02], row=r, col=c)
    for c in range(1, 5): fig.update_xaxes(title_text="swap visit (state entering it)", row=len(fams), col=c)
    fig.update_layout(template="plotly_dark", paper_bgcolor="#111", plot_bgcolor="#181818", height=300 * len(fams) + 120, width=1700, font=dict(size=11),
        legend=dict(orientation="h", y=1 + 40 / (300 * len(fams)), yanchor="bottom", x=0), margin=dict(t=140, l=50, r=20, b=50))
    fig.update_annotations(font_size=11)
    header = ("<h2>E59: full-position swap at the read position</h2><p>At the read position of a host prompt, the state entering visit v is replaced by a donor prompt's of the same family "
        "and the model runs on; every other position stays the host's. Orange: everything the read position carries (the active block, the completed blocks, the pre-loop copies that later passes restart from, "
        "and the previous pass's sums that the messages are read from). Blue: the active block only (as E26). Green: everything at the last 4 positions (for chat prompts these are template tokens; "
        "for plain two-hop, arithmetic and poems they include the end of the prompt's own content, such as the subject or line one's last word). "
        "Solid lines: share naming the donor's answer or intermediate; dotted: the host's; grey dashed: the host's share with no swap. "
        "Column 1: which answer the model's greedy continuation names first (poems: the word line two ends on), on pairs where both prompts' own continuations name their answers (stories: all pairs, against the gold topic or role). "
        "Later tokens see the read position's keys and values from the donor only from visit v on. Column 2: the model's next token, against each prompt's own next token. "
        "Columns 3 and 4: share of (pair, line) whose top 10 names the intermediate, at the lines 43-47 after the swap visit, luna table. "
        "Bars: 95% Wilson intervals on the donor share. Visits 0-47 in run order; 18 and 30 restart a pass, 42 is the coda's input.</p>")
    html = fig.to_html(include_plotlyjs="cdn", full_html=False)
    open("figures/e59_swap.html", "w").write(f"<html><head><meta charset='utf-8'><style>body{{background:#111;color:#ddd;font-family:sans-serif;margin:20px}} p{{max-width:1400px;line-height:1.4}}</style></head><body>{header}{html}</body></html>")
    print(f"{green}figures/e59_swap.html{endc}")

#%% markdown tables for the experiment file: per family, donor / host share by swap visit and mode (model continuation, model next token, general lens, logit lens, rs-gen)

print_tables = True
if print_tables:
    scores = json.load(open("runs/e59/scores.json"))
    for f, S in scores.items():
        q = "cont_right" if S["n_right"] >= 30 else "cont_all"
        modes = [m for m in ["full", "active", "tail4"] if m in S]
        print(f"\n{f}: {S['n_hosts']} pairs; continuation on {S['n_right'] if q == 'cont_right' else S['n_hosts']} ({q}), next token on {S['n_next_diff']}")
        print("| measure | mode | none | " + " | ".join(str(v) for v in VISITS) + " |")
        print("|---|---|---|" + "---|" * len(VISITS))
        for key, label in [(q, "model continuation"), ("next", "model next token"), ("gen", "general lens"), ("logit", "logit lens"), ("rs", "rs-gen 37-40")]:
            for m in modes:
                cells = [S[m][str(v)].get(key) for v in VISITS]
                fmt = lambda c: "" if c is None else f"{c['donor'][0]:.2f} / {c['host'][0]:.2f}"
                print(f"| {label} | {m} | {'' if key not in S['base'] else '- / ' + format(S['base'][key]['host'][0], '.2f')} | " + " | ".join(fmt(c) for c in cells) + " |")
