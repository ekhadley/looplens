#%% E61 report: pass rates with the original options against the answer-in-options form, per entry and family, and what each line votes for. Reads runs/e61_*_swap (e61_judge.py)
# and the original verdicts of the same readouts. Writes runs/e61_report.json and figures/e61_ansopt.html.
import json
import os
from collections import Counter, defaultdict

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mechtools import *

SETS = ["abc", "shift", "cand", "cand2"]
ENTRIES = ["v10", "v8", "v8_plain", "base-logit", "base-jlens"]
DRAW1 = {"v10": "s4_v9_{}", "v8": "s4_v8_{}", "v8_plain": "e60_v8p_{}", "base-logit": "{}_base_logit-app", "base-jlens": "{}_base_jlens-app"}  # the first judge draw of the original options
DRAW2 = {"v10": "e52_draw2_s4_v9_{}", "v8": "e52_draw2_s4_v8_{}"}  # a second draw of the same readouts, where one exists (v8: cand only)
LENS = {  # entry -> route -> {visit: lens}, from each entry's ROUTES
    "v10": {"chat": {37: "rsg", 38: "rsg", 39: "rsg", 40: "rsg", 44: "gen", 45: "gen", 46: "gen", 47: "gen"},
            "plain": {12: "gen", 24: "gen", 36: "gen", 37: "rsg", 38: "rsg", 39: "rsg", 40: "rsg", 44: "gen", 45: "gen", 46: "gen"},
            "sum": {37: "rsg", 38: "rsg", 39: "rsg", 40: "rsg", 44: "a2"}},
    "v8": {"chat": {44: "gen", 45: "gen", 46: "gen", 47: "gen"},
           "plain": {12: "gen", 24: "gen", 36: "gen", 37: "rs", 38: "rs", 39: "rs", 40: "rs", 44: "gen", 45: "gen", 46: "gen"},
           "sum": {37: "rsa", 38: "rsa", 39: "rsa", 40: "rsa", 44: "a2"}},
    "v8_plain": {"chat": {v: "gen" for v in (44, 45, 46, 47)}, "plain": {v: "gen" for v in (12, 24, 36, 43, 44, 45, 46, 47)}, "sum": {v: "a2" for v in (42, 43, 44, 45, 46, 47)}},
}
SAME = ["abc:arith2-eq", "cand:chain", "shift:sh-achat", "shift:sh-aword"]  # arithmetic: gold and final answer are both numbers
TRANS = ["cand:mlh", "cand:mlt"]  # the final answer is the gold in another language, so the swap gives two options that name one thing
G_ARITH, G_SAME, G_TRANS, G_DIFF = "numbers, sum route", "same type, other route", "answer translates gold", "different type"
GROUPS = [G_ARITH, G_SAME, G_DIFF, G_TRANS]
NAMES = {"abc:arith2-eq": "A stand-in", "abc:multihop": "C stand-in"}
B = 2000

def jl(path: str) -> list[dict]: return [json.loads(l) for l in open(path)]

def results(run: str, s: str | None = None) -> dict:
    """{key: results row}; s is the set to prefix a plain id with, None when the ids are keys already."""
    return {(f"{s}|{r['id']}" if s else r["id"]): r for r in jl(f"runs/{run}/results.jsonl")}

#%% load: per entry, the swapped rows and verdicts, and the original verdicts (one or two draws)
rows, swap, orig1, orig2 = {}, {}, {}, {}
for e in ENTRIES:
    rows[e] = {r["id"]: r for r in jl(f"runs/e61_{e}_swap/rows.jsonl")}
    swap[e] = results(f"e61_{e}_swap")
    orig1[e], orig2[e] = {}, {}
    for s in SETS:
        if os.path.exists(f"runs/{DRAW1[e].format(s)}"): orig1[e] |= results(DRAW1[e].format(s), s)
        if e in DRAW2 and os.path.exists(f"runs/{DRAW2[e].format(s)}"): orig2[e] |= results(DRAW2[e].format(s), s)
chat_keys = {k for k, r in rows["v10"].items() if r["src"] == "s4_v9c_chat"}  # v10 reads these with restart lines on the chat route
c1, c2 = results("s4_v9c_chat"), results("e52_draw2_s4_v9c_chat")
for k in chat_keys:
    orig1["v10"][k], orig2["v10"][k] = c1[k.split("|", 1)[1]], c2[k.split("|", 1)[1]]
if os.path.exists("runs/e61_v8_plain_orig2/results.jsonl"): orig2["v8_plain"] = results("e61_v8_plain_orig2")
for e in ENTRIES:
    assert set(swap[e]) == set(rows[e]) <= set(orig1[e]), e
    assert all(r["status"] == "judged" for r in swap[e].values()), f"{e}: a judge call failed"
    orig2[e] = {k: v for k, v in orig2[e].items() if k in rows[e]}
    print(f"{gray}{e}: {len(rows[e])} questions, second original draw on {len(orig2[e])}{endc}")

def fam(r: dict) -> str: return f"{r['set']}:{r['family']}"
FAMS = [f for f, n in Counter(fam(r) for r in rows["v10"].values()).items() if n >= 10]
V10ROUTE = {k: r["route"] for k, r in rows["v10"].items()}  # the untrained lenses have one lineup; their questions are grouped by the route v10 reads them on

def group(e: str, k: str) -> str:
    """Which kind of question: arithmetic read on the sum route, gold and answer of one type read on another route (arithmetic the gate missed, and sh-num's
    month-to-month and day-to-day questions), a final answer that translates the gold, or gold and answer of different types."""
    r = rows[e][k]
    route = r["route"] if e in LENS else V10ROUTE[k]
    if fam(r) in TRANS: return G_TRANS
    if fam(r) in SAME: return G_ARITH if route == "sum" else G_SAME
    if fam(r) == "shift:sh-num" and r["groups"]["kind"] in ("month", "day"): return G_SAME
    return G_DIFF

def boot(a: np.ndarray, b: np.ndarray) -> list[float]:
    """95% bootstrap interval of mean(a - b) over questions."""
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(a), (B, len(a)))
    return np.percentile((a - b)[idx].mean(1), [2.5, 97.5]).round(4).tolist()

#%% pass rates: original options (mean of the draws there are) against the answer-in-options form
out = {"entries": {}, "lines": {}, "families": FAMS, "groups": GROUPS}
for e in ENTRIES:
    cells = {}
    groups = {f: [k for k, r in rows[e].items() if fam(r) == f] for f in FAMS}
    groups["all"] = [k for k, r in rows[e].items() if fam(r) in FAMS]
    for g in GROUPS: groups[g] = [k for k in groups["all"] if group(e, k) == g]
    for route in ("chat", "plain"): groups[f"{G_DIFF}, {route}"] = [k for k in groups[G_DIFF] if (rows[e][k]["route"] if e in LENS else V10ROUTE[k]) == route]
    for g, keys in groups.items():
        if not keys: continue
        o = np.array([np.mean([d[k]["pass"] for d in (orig1[e], orig2[e]) if k in d]) for k in keys])
        w = np.array([float(swap[e][k]["pass"]) for k in keys])
        two = [k for k in keys if k in orig2[e]]
        flips = sum(orig1[e][k]["pass"] != orig2[e][k]["pass"] for k in two)
        changed = sum(orig1[e][k]["pass"] != swap[e][k]["pass"] for k in keys)
        lost = sum(orig1[e][k]["pass"] and not swap[e][k]["pass"] for k in keys)
        gained = sum(not orig1[e][k]["pass"] and swap[e][k]["pass"] for k in keys)
        # of the questions that fail with the answer among the options: does the answer have at least as many votes as the gold?
        fails = [k for k in keys if not swap[e][k]["pass"]]
        beaten = sum(swap[e][k]["votes"].get(str(rows[e][k]["answer"]).strip(), 0) >= max(1, swap[e][k]["votes"].get(rows[e][k]["intermediate"], 0)) for k in fails)
        cells[g] = {"n": len(keys), "orig": round(o.mean(), 4), "swap": round(w.mean(), 4), "drop": round(o.mean() - w.mean(), 4), "ci": boot(o, w), "n_two": len(two), "flips": flips,
                    "changed": changed, "lost": lost, "gained": gained, "fails": len(fails), "fails_answer_ge_gold": beaten}
    out["entries"][e] = cells

print(f"\n{bold}pass rate, original options -> final answer among the options (drop, 95% interval); flips = verdicts that differ between two draws of the original options{endc}")
TOP = ["all"] + GROUPS + [f"{G_DIFF}, chat", f"{G_DIFF}, plain"]
for g in TOP + FAMS:
    line = f"{NAMES.get(g, g):22.22s}"
    for e in ENTRIES:
        c = out["entries"][e].get(g)
        line += f" | {e[:8]:8s} " + (f"{c['n']:4d} {c['orig']:.2f}->{c['swap']:.2f} {c['drop']:+.2f} [{c['ci'][0]:+.2f},{c['ci'][1]:+.2f}] fl {c['flips']}/{c['n_two']}" if c else " " * 40)
    print(line)

#%% per line: what each line votes for, by entry, route, lens and visit. Under the swapped options: gold, final answer, another distractor, nothing.
# Under the original options (first draw): gold, the distractor that the swap removes, another distractor, nothing.
READOUTS = {e: {r["id"]: [x["layer"] for x in r["readouts"]] for r in jl(f"runs/e61_{e}_swap/readouts.jsonl")} for e in ENTRIES}
for e in ENTRIES:
    tally = defaultdict(Counter)  # (group, route, lens, visit) -> Counter of votes
    for k, r in rows[e].items():
        if fam(r) not in FAMS: continue
        route = r["route"] if e in LENS else V10ROUTE[k]  # an entry's own route; the untrained lenses have one lineup, so their questions are grouped by v10's route
        gold, ans, gone = r["intermediate"], str(r["answer"]).strip(), r["swapped_out"]
        sv, ov = swap[e][k].get("layer_votes", {}), orig1[e][k].get("layer_votes", {})
        for v in READOUTS[e][k]:
            lens = LENS[e][route][v] if e in LENS else e.split("-")[1]
            s = sv.get(str(v))
            o = ov.get(str(v))
            what = "gold" if s == gold else "answer" if s == ans else "distractor" if s else "none"
            was = "o_gold" if o == gold else "o_removed" if o == gone else "o_distractor" if o else "o_none"
            for g in ("all", group(e, k), fam(r)):
                for key in [(g, route, lens, v), (g, route, lens, "all"), (g, "all", lens, "all")]:
                    tally[key][what] += 1
                    tally[key][was] += 1
    out["lines"][e] = {"|".join(map(str, key)): dict(c) for key, c in tally.items()}
    print(f"\n{bold}{e}: share of lines voting gold / final answer / another distractor / nothing with the answer among the options (and gold / the removed distractor with the original options){endc}")
    for g in ["all"] + GROUPS:
        for key in sorted((k for k in tally if k[0] == g), key=lambda k: (k[1], str(k[3]) == "all", str(k[3]))):
            c = tally[key]
            n = c["gold"] + c["answer"] + c["distractor"] + c["none"]
            print(f"  {g:24.24s} {key[1]:6s} {key[2]:6s} v{key[3]!s:4s} n {n:5d}  gold {c['gold'] / n:.2f}  answer {c['answer'] / n:.2f}  distr {c['distractor'] / n:.2f}  none {c['none'] / n:.2f}   (orig: gold {c['o_gold'] / n:.2f} removed {c['o_removed'] / n:.2f} distr {c['o_distractor'] / n:.2f})")

#%% lineups: v10's stored lines scored again with some of its lines left out, under both sets of options. The judge's line-by-line citations are reused, so no judge call.
# Every v10 question is scored with the original options (the questions with no usable final answer too, where leaving lines out can only cost), and the eligible ones with the answer among the options.
LINEUPS = {  # name -> {route: visits kept}; the sum route is v10's in all of them
    "v10": {"chat": {37, 38, 39, 40, 44, 45, 46, 47}, "plain": {12, 24, 36, 37, 38, 39, 40, 44, 45, 46}},
    "restart lines only": {"chat": {37, 38, 39, 40}, "plain": {37, 38, 39, 40}},
    "restart lines + gen 44": {"chat": {37, 38, 39, 40, 44}, "plain": {37, 38, 39, 40, 44}},
    "no gen line after 44": {"chat": {37, 38, 39, 40, 44}, "plain": {12, 24, 36, 37, 38, 39, 40, 44}},
    "gen lines only": {"chat": {44, 45, 46, 47}, "plain": {12, 24, 36, 44, 45, 46}},
}

def passes(row: dict, keep: set | None) -> bool:
    """Plurality over the lines whose visit is in keep (all lines when keep is None)."""
    votes = Counter(o for v, o in row.get("layer_votes", {}).items() if keep is None or int(v) in keep)
    gold = row["correct_option"]
    return votes[gold] > max((n for o, n in votes.items() if o != gold), default=0)

full, route_of, fam_of = {}, {}, {}  # every v10 question under the original options, first judge draw
for s in SETS + ["broad"]:
    table = {x["id"]: x for x in jl(f"runs/s4_v9_{s}/table.jsonl")}
    for i, r in results(f"s4_v9_{s}").items():
        full[f"{s}|{i}"], route_of[f"{s}|{i}"], fam_of[f"{s}|{i}"] = r, table[i]["route"], f"{s}:{r['family']}"
table = {x["id"]: x for x in jl("runs/s4_v9c_chat/table.jsonl")}
for i, r in c1.items():
    k = f"{r['family'].split(':')[0]}|{i}"
    assert k in full, k
    full[k], route_of[k] = r, table[i]["route"]
assert all(passes(r, None) == r["pass"] for r in full.values()) and all(passes(r, None) == r["pass"] for r in swap["v10"].values())
elig = set(rows["v10"])
parts = {"not eligible, chat": [k for k in full if k not in elig and route_of[k] == "chat"], "not eligible, plain": [k for k in full if k not in elig and route_of[k] == "plain"]}
for g in GROUPS: parts[f"eligible: {g}"] = [k for k in elig if fam(rows["v10"][k]) in FAMS and group("v10", k) == g]
out["lineups"] = {}
print(f"\n{bold}v10's lines with some left out: pass rate with the original options, and -> with the final answer among the options{endc}")
for name, keep in LINEUPS.items():
    cells = {}
    for part, keys in parts.items():
        o = np.mean([passes(full[k], keep.get(route_of[k])) for k in keys])
        w = np.mean([passes(swap["v10"][k], keep.get(route_of[k])) for k in keys]) if part.startswith("eligible") else None
        cells[part] = {"n": len(keys), "orig": round(float(o), 4), "swap": None if w is None else round(float(w), 4)}
    out["lineups"][name] = cells
    print(f"  {name:24s} " + " | ".join(f"{part} (n {c['n']}) {c['orig']:.3f}" + (f" -> {c['swap']:.3f}" if c["swap"] is not None else "") for part, c in cells.items()))
for name in ("restart lines only", "no gen line after 44"):  # what the two shorter lineups cost on the questions with no usable final answer, family by family
    keep = LINEUPS[name]
    cost = {f: (sum(passes(full[k], None) for k in ks), sum(passes(full[k], keep.get(route_of[k])) for k in ks), len(ks)) for f in sorted(set(fam_of.values())) if len(ks := [k for k in full if k not in elig and fam_of[k] == f]) >= 10}
    out["lineups"][name]["not_eligible_by_family"] = cost
    print(f"{gray}  {name}, questions with no usable final answer, passes v10 -> this lineup of n: " + ", ".join(f"{f} {a}->{b}/{n}" for f, (a, b, n) in cost.items()) + endc)

json.dump(out, open("runs/e61_report.json", "w"), indent=1)

#%% figure
BG, INK, INK2, GRID = "#191919", "#efefef", "#9c9c9c", "#303030"
VOTE = {"gold": "#00a888", "answer": "#e76624", "distractor": "#9887ef", "none": "#474747"}
panels = [("v10", "chat"), ("v10", "plain"), ("v10", "sum"), ("v8", "plain"), ("v8", "sum"), ("v8_plain", "chat"), ("v8_plain", "plain"), ("v8_plain", "sum"), ("base-logit", "chat"), ("base-logit", "plain"), ("base-logit", "sum"), ("base-jlens", "plain")]
titles = [f"{e}: pass rate per family, original options (grey) and final answer among the options (colour); whiskers = 95% interval of the drop" for e in ENTRIES]
titles += [f"{e}, {route} route, {'arithmetic' if route == 'sum' else 'different-type'} questions: each line's vote" for e, route in panels]
titles += ["v10's own lines with some left out (no new judge calls): pass rate with the original options (hatched) and with the final answer among the options (solid), by kind of question"]
specs = [[{"colspan": 4}, None, None, None]] * len(ENTRIES) + [[{}] * 4] * 3 + [[{"colspan": 4}, None, None, None]]
fig = make_subplots(rows=len(ENTRIES) + 4, cols=4, specs=specs, subplot_titles=titles, vertical_spacing=0.04, horizontal_spacing=0.04)
EC = {"v10": "#338ced", "v8": "#d28e05", "v8_plain": "#00a888", "base-logit": "#9887ef", "base-jlens": "#e76624"}
xs = TOP + FAMS
for i, e in enumerate(ENTRIES):
    gs = [g for g in xs if g in out["entries"][e]]
    cs = [out["entries"][e][g] for g in gs]
    lab = [NAMES.get(g, g.split(":")[-1]) + f"<br>n {c['n']}" for g, c in zip(gs, cs)]
    fig.add_bar(x=lab, y=[c["orig"] for c in cs], name="original options", marker_color="#6b6b6b", text=[f"{c['orig']:.2f}" for c in cs], textposition="outside", textfont=dict(size=9), showlegend=i == 0, legendgroup="orig", row=i + 1, col=1)
    fig.add_bar(x=lab, y=[c["swap"] for c in cs], name=f"{e}, answer among the options", marker_color=EC[e], text=[f"{c['swap']:.2f}" for c in cs], textposition="outside", textfont=dict(size=9),
                error_y=dict(type="data", symmetric=False, array=[c["drop"] - c["ci"][0] for c in cs], arrayminus=[c["ci"][1] - c["drop"] for c in cs], color=INK2, thickness=1, width=3),
                hovertext=[f"{e} {g}: {c['orig']:.3f} -> {c['swap']:.3f}, drop {c['drop']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}], lost {c['lost']}, gained {c['gained']}, original-draw flips {c['flips']}/{c['n_two']}" for g, c in zip(gs, cs)],
                hoverinfo="text", row=i + 1, col=1)
for j, (e, route) in enumerate(panels):
    r, c = len(ENTRIES) + 1 + j // 4, 1 + j % 4
    keys = sorted((k.split("|") for k in out["lines"][e] if k.startswith(f"{G_ARITH if route == 'sum' else G_DIFF}|{route}|") and not k.endswith("|all")), key=lambda k: int(k[3]))
    lab = [f"{k[2]} {k[3]}" for k in keys]
    for what in ("gold", "answer", "distractor", "none"):
        ys = []
        for k in keys:
            t = out["lines"][e]["|".join(k)]
            ys.append(t.get(what, 0) / sum(t.get(w, 0) for w in VOTE))
        fig.add_bar(x=lab, y=ys, name={"gold": "votes gold", "answer": "votes the final answer", "distractor": "votes another distractor", "none": "no vote"}[what], marker_color=VOTE[what], legendgroup=what, showlegend=j == 0,
                    text=[f"{y:.2f}" if what in ("gold", "answer") and y >= 0.04 else "" for y in ys], textposition="inside", textfont=dict(size=9), row=r, col=c)
        fig.update_xaxes(type="category", row=r, col=c)
LC = {"v10": "#338ced", "restart lines only": "#e76624", "restart lines + gen 44": "#00a888", "no gen line after 44": "#d28e05", "gen lines only": "#9887ef"}
for name, cells in out["lineups"].items():
    ps = [p for p in parts]
    lab = [p.replace("eligible: ", "") + f"<br>n {cells[p]['n']}" for p in ps]
    fig.add_bar(x=lab, y=[cells[p]["orig"] for p in ps], name=f"{name}, original options", marker_color=LC[name], marker_pattern_shape="/", opacity=0.55, text=[f"{cells[p]['orig']:.2f}" for p in ps], textposition="outside", textfont=dict(size=9),
                legendgroup="l" + name, showlegend=False, offsetgroup=name + "o", row=len(ENTRIES) + 4, col=1)
    fig.add_bar(x=lab, y=[cells[p]["swap"] for p in ps], name=f"lineup: {name} (hatched = original options)", marker_color=LC[name], text=[f"{cells[p]['swap']:.2f}" if cells[p]["swap"] is not None else "" for p in ps], textposition="outside", textfont=dict(size=9),
                legendgroup="l" + name, offsetgroup=name + "s", row=len(ENTRIES) + 4, col=1)
fig.update_yaxes(range=[0, 1.12], row=len(ENTRIES) + 4, col=1)
fig.update_layout(template="plotly_dark", paper_bgcolor="#0b0b0b", plot_bgcolor=BG, font=dict(color=INK, size=11), barmode="group", bargap=0.2, bargroupgap=0.04, height=420 * (len(ENTRIES) + 4), width=1800,
                  title="E61: the vote when the model's final answer is one of the five options (stored readouts judged again with gpt-6-luna; one distractor replaced by the final answer)", legend=dict(orientation="h", y=-0.012, yanchor="top"), margin=dict(t=90, b=150))
for j in range(len(panels)):
    r, c = len(ENTRIES) + 1 + j // 4, 1 + j % 4
    fig.update_yaxes(range=[0, 1.0], row=r, col=c)
for i in range(len(ENTRIES)): fig.update_yaxes(range=[0, 1.12], row=i + 1, col=1)
fig.update_yaxes(gridcolor=GRID, zerolinecolor="#474747")
fig.update_xaxes(tickfont=dict(size=9, color=INK2))
for a in fig.layout.annotations: a.font.size = 12
os.makedirs("figures", exist_ok=True)
fig.write_html("figures/e61_ansopt.html", include_plotlyjs="cdn")
print("figures/e61_ansopt.html")
