#%% E46: where is the hidden intermediate readable with a plain lens (one that reads only the state at its position)? The gold's hit rate over (token, visit) for
# plain-text two-hop (the bridge) and two-step arithmetic in the `{e} = ` render (the first step), then a position rule scored as an entry.
#   python e46_position.py top <lens>     top 10 token ids at every (visit, token) of every question -> runs/e46/<set>_<lens>.pt  (states read one question at a time)
#   python e46_position.py maps           hit rates per landmark, the tables of the write-up, figures/e46_position.html
#   python e46_position.py entry <judge> [regex]  position rules and last-token baselines scored as submissions (luna-table or gpt-6-luna), the rows whose '<set> <name>' matches regex
import re
import sys
import unicodedata
from concurrent.futures import ThreadPoolExecutor

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mechtools import *

from utils import tok, local, logit_lens, fitted_jlens, TableJudge, split_of, data, scoring
from lens_eval.run import evaluate
from lineups import sup_lens, VOCAB

LENSES = {"logit": lambda: logit_lens, "jmean": lambda: fitted_jlens(range(48), "J_mean"), "jlast": lambda: fitted_jlens(range(48), "J_last"), "gen": lambda: sup_lens("gen2-L-a1")[0], "a2": lambda: sup_lens("e31w-c")[0]}
os.makedirs("runs/e46", exist_ok=True)

def load_sets():
    """set -> (questions, acts dir). hop: the 450 two-hop questions of clean.jsonl. a2: the 402 bank items in `{e} = `. a2x: the bank's 49 items with a two-token first step (48 negative), same render."""
    hop = {i: q for i, q in data.read_questions("data/clean.jsonl").items() if q["family"] == "multihop"}
    a2 = {i: q | {"split": split_of(i)} for i, q in data.read_questions("data/arith2.jsonl").items() if i.startswith("arith2-eq-")}
    a2x = {i: q | {"split": split_of(i)} for i, q in data.read_questions("data/arith2x.jsonl").items() if i.startswith("arith2x-eq-")}
    return {"hop": (hop, "acts/local"), "a2": (a2, "acts/cand"), "a2x": (a2x, "acts/arith2x")}
SETS = load_sets()

#%% top 10 ids at every (visit, token)
if __name__ == "__main__" and sys.argv[1] == "top":
    name = sys.argv[2]
    lens = LENSES[name]()
    for s, (qs, acts) in SETS.items():
        out = {}
        for i in pbar(qs, desc=f"{s} {name}"):
            h = t.load(f"{acts}/{i}.pt", mmap=True)
            with t.no_grad():
                out[i] = t.stack([lens(local, h[:, p].cuda()).topk(10).indices.int().cpu() for p in range(h.shape[1])], 1)  # [48, T, 10]
        t.save(out, f"runs/e46/{s}_{name}.pt")

#%% landmarks, found from the prompt's tokens alone
def toks_of(q):
    return [tok.decode([j]) for j in tok(q["model_input"], add_special_tokens=False)["input_ids"]]

def fold(text):
    """Lowercase, accents dropped, every other non-alphanumeric char as '-', one char per char so offsets carry over."""
    return "".join(c if c.isalnum() else "-" for c in (unicodedata.normalize("NFKD", ch)[0].lower() for ch in text))

def landmarks(q):
    """{landmark: token index or None}. verb: the last ' is'/' was'/' are'/' were' token (hop); pre: the token before it, where the phrase describing the bridge ends;
    subj: the last token of the subject (fresh questions, from the id's slug); rp: the first token holding ')' (arithmetic); last: the last token."""
    ts = toks_of(q)
    verbs = [k for k, x in enumerate(ts) if x in (" is", " was", " are", " were")]
    rps = [k for k, x in enumerate(ts) if ")" in x]
    L = {"last": len(ts) - 1, "verb": verbs[-1] if verbs else None, "pre": verbs[-1] - 1 if verbs else None, "rp": rps[0] if rps else None, "subj": None}
    if q.get("source") == "fresh":
        slug = q["id"].split("-", 2)[2]
        text = "".join(ts)
        m = list(re.finditer(re.escape(slug), fold(text)))
        if m:
            end = m[-1].end()
            while end < len(text) and text[end].isalnum(): end += 1  # the slug can stop inside a word (nestl for Nestlé)
            ends = np.cumsum([len(x) for x in ts])
            L["subj"] = int(np.searchsorted(ends, end))
    return L

#%% hits
NV = None
def names_fn(judge):
    """(ids [n] -> bool [n, 5]) per question, under the luna table and under the string criterion (equal to the option or a 3+ char prefix of it, case, a leading space and an option's minus sign ignored)."""
    global NV
    NV = NV or [scoring._norm(x) for x in VOCAB]
    def f(q, ids):
        uniq = np.unique(ids)
        ops = [scoring._norm(o) for o in q["options"]]
        tab = np.array([[NV[j] == o or (NV[j], o) in judge.table for o in ops] for j in uniq])
        st = np.array([[(s := VOCAB[j].strip().lower()) == o or (len(s) >= 3 and o.startswith(s)) for o in [o.lower().removeprefix("-") for o in q["options"]]] for j in uniq])
        unk = np.array([[NV[j] not in judge.seen[o] for o in ops] for j in uniq])
        idx = np.searchsorted(uniq, ids)
        return tab[idx], st[idx], unk[idx]
    return f

def hits(s, name, judge):
    """{id: (tab [48, T, 10, 5], str [48, T, 10, 5], unknown [48, T, 10, 5])} booleans: whether the token at that rank names each option."""
    f, top = names_fn(judge), t.load(f"runs/e46/{s}_{name}.pt")
    return {i: f(SETS[s][0][i], top[i].numpy()) for i in top}

def gold_ix(q):
    return q["options"].index(q["intermediate"])

def cell_rates(qs, H, pos_of):
    """Over the questions that have the position, per visit [48]: gold named in the top 10 (table), the mean over the four distractors (table), gold under the string
    criterion, distractors under it, and the share of the cell's tokens luna has never judged against the options. Also n."""
    rows = []
    for i, q in qs.items():
        p = pos_of(q)
        if p is None or not 0 <= p < H[i][0].shape[1]: continue
        tab, st, unk = (x[:, p] for x in H[i])  # [48, 10, 5]
        gi, nt, ns = gold_ix(q), tab.any(1), st.any(1)
        rows.append(np.stack([nt[:, gi], np.delete(nt, gi, 1).mean(1), ns[:, gi], np.delete(ns, gi, 1).mean(1), unk.mean((1, 2))]))
    if not rows: return None, 0
    return np.array(rows, float).mean(0), len(rows)  # [5, 48]

def vote(H, i, q, visits_pos, crit=0):
    """Pass or not under the vote rule, from top-10 ids: each line votes for the option its highest-ranked naming token names."""
    count = np.zeros(5)
    for v, p in visits_pos:
        named = H[i][crit][v, p]  # [10, 5]
        r = np.flatnonzero(named.any(1))
        if len(r): count[np.flatnonzero(named[r[0]])[0]] += 1
    gi = gold_ix(q)
    return count[gi] > np.delete(count, gi).max()

LM = {}  # id -> landmarks, filled once per set
def at(base, k):
    return lambda q: None if LM[q["id"]][base] is None else LM[q["id"]][base] + k
POS = {"hop": {**{f"end-{k}": at("last", -k) for k in range(12)}, **{f"pre{k:+d}": at("pre", k) for k in range(-4, 4)}, **{f"subj{k:+d}": at("subj", k) for k in range(-1, 3)}},
       "a2": {**{f"end-{k}": at("last", -k) for k in range(12)}, **{f"rp{k:+d}": at("rp", k) for k in range(-3, 5)}}}
POS["a2x"] = POS["a2"]
def groups(s):
    qs = SETS[s][0]
    one = lambda q: len(tok(" " + q["intermediate"], add_special_tokens=False)["input_ids"]) == 1 if s == "hop" else q["single_token"] if "single_token" in q else True
    G = {"hop": {"dev": lambda q: q["source"] != "new" and q["split"] == "dev", "holdout": lambda q: q["source"] != "new" and q["split"] == "holdout", "new": lambda q: q["source"] == "new"},
         "a2": {"dev": lambda q: q["split"] == "dev", "holdout": lambda q: q["split"] == "holdout"}, "a2x": {"all": lambda q: True}}[s]
    out = {}
    for g, f in G.items():
        out[g] = {i: q for i, q in qs.items() if f(q)}
        out[g + "/1tok"] = {i: q for i, q in out[g].items() if one(q)}
        out[g + "/multi"] = {i: q for i, q in out[g].items() if not one(q)}
        if s == "hop": out[g + "/vnl"] = {i: q for i, q in out[g].items() if LM[i]["verb"] not in (None, LM[i]["last"])}  # the verb is not the last token
    return out

#%% python e46_position.py maps: rates per (set, group, lens, position), the summary tables, and the echo check
if __name__ == "__main__" and sys.argv[1] == "maps":
    judge, R = TableJudge(), {}
    for s, (qs, _) in SETS.items():
        LM.update({i: landmarks(q) for i, q in qs.items()})
        G = groups(s)
        for name in LENSES:
            if not os.path.exists(f"runs/e46/{s}_{name}.pt"): continue
            H = hits(s, name, judge)
            for g, gq in G.items():
                for pn, f in POS[s].items():
                    r, n = cell_rates(gq, H, f)
                    if n: R[f"{s}|{g}|{name}|{pn}"] = {"n": n, "rates": r.tolist()}
            del H
    json.dump(R, open("runs/e46/maps.json", "w"))
    # echo: is the gold, or a word of it of 4+ chars, literally in the prompt?
    for s, (qs, _) in SETS.items():
        lit = [i for i, q in qs.items() if f"-{fold(q['intermediate'])}-" in f"-{fold(q['model_input'])}-" or any(len(w) >= 4 and w in fold(q["model_input"]).split("-") for w in fold(q["intermediate"]).split("-"))]
        print(f"{s}: gold or a 4+ char word of it in the prompt on {len(lit)} of {len(qs)}: {lit[:12]}")

#%% python e46_position.py entry <judge>: a position rule and at most 10 lines (lens, visit), chosen on dev by the vote rule under the luna table, scored as a submission
def rule_pos(q, pos_of):
    """The rule's token, or the last token where the prompt has no such landmark or the offset runs past the end."""
    p = pos_of(q)
    return p if p is not None and 0 <= p <= LM[q["id"]]["last"] else LM[q["id"]]["last"]

def greedy(H, qs, pos_of, pool, k=10):
    """Forward selection of up to k lines with distinct visits from pool [(lens, visit)], by passes on qs under the vote rule; returns the shortest lineup with the most passes seen."""
    ids = list(qs)
    P = [rule_pos(qs[i], pos_of) for i in ids]
    def first_vote(named):  # [10, 5] -> option of the highest-ranked naming token, or -1
        r = np.flatnonzero(named.any(1))
        return np.flatnonzero(named[r[0]])[0] if len(r) else -1
    V = np.array([[first_vote(H[n][i][0][v, p]) for n, v in pool] for i, p in zip(ids, P)])  # [q, line]
    gold = np.array([gold_ix(qs[i]) for i in ids])
    onehot = (V[:, :, None] == np.arange(5)).astype(int)  # [q, line, 5]
    count, lineup, used, best = np.zeros((len(ids), 5), int), [], set(), (-1, [])
    for _ in range(k):
        new = count[:, None] + onehot  # [q, line, 5]
        g = np.take_along_axis(new, gold[:, None, None].repeat(new.shape[1], 1), 2)[..., 0]
        new[np.arange(len(ids)), :, gold] = -1
        n = (g > new.max(2)).sum(0).astype(float)
        n[[c for c, (_, v) in enumerate(pool) if v in used]] = -1
        c = int(n.argmax())
        count, lineup = count + onehot[:, c], lineup + [pool[c]]
        used.add(pool[c][1])
        if n[c] > best[0]: best = (n[c], lineup)
    return best[1]

def vote_lines(H, i, q, lineup, p):
    count = np.zeros(5)
    for name, v in lineup:
        named = H[name][i][0][v, p]
        r = np.flatnonzero(named.any(1))
        if len(r): count[np.flatnonzero(named[r[0]])[0]] += 1
    gi = gold_ix(q)
    return count[gi] > np.delete(count, gi).max()

def submit(s, qs, lineup, pos_of, name, judge_model):
    top = {n: t.load(f"runs/e46/{s}_{n}.pt") for n in {n for n, _ in lineup}}
    subs = []
    for i, q in qs.items():
        p = rule_pos(q, pos_of)
        subs.append({"id": i, "readouts": [{"layer": v, "tokens": [VOCAB[j] for j in top[n][i][v, p].tolist()]} for n, v in lineup]})
    judge = TableJudge() if judge_model == "luna-table" else None
    unk = judge.unknown(qs, subs) if judge else float("nan")
    card = ThreadPoolExecutor().submit(evaluate, subs, name=name, model=judge_model, judge=judge, questions=qs, out_dir=f"runs/{name}").result()
    res = {r["id"]: r["pass"] for r in map(json.loads, open(f"runs/{name}/results.jsonl"))}
    return res, unk, card["run"].get("judge_cost_usd", 0)

if __name__ == "__main__" and sys.argv[1] == "entry":
    judge_model, judge = sys.argv[2], TableJudge()
    RULES = {"hop": ["end-0", "pre+0", "pre+1", "end-1", "end-2", "subj+0"], "a2": ["end-0", "rp+0", "rp+1", "rp+2", "rp+3"]}
    FIXED = {"hop": {"logit 43-47": [("logit", v) for v in range(43, 48)], "gen 43-47": [("gen", v) for v in range(43, 48)], "v2 plain: gen 12,24,36,43-47": [("gen", v) for v in [12, 24, 36, 43, 44, 45, 46, 47]]},
             "a2": {"logit 43-47": [("logit", v) for v in range(43, 48)], "gen 43-47": [("gen", v) for v in range(43, 48)], "a2 42-47": [("a2", v) for v in range(42, 48)]}}
    out = json.load(open("runs/e46/entries.json")) if os.path.exists("runs/e46/entries.json") else {}
    for s in ["hop", "a2"]:
        qs = SETS[s][0]
        LM.update({i: landmarks(q) for i, q in qs.items()})
        G = groups(s)
        lenses = [n for n in LENSES if os.path.exists(f"runs/e46/{s}_{n}.pt") and (n != "a2" or s == "a2")]
        H = {n: hits(s, n, judge) for n in lenses}
        entries = [(f"{rule} {name} 6-47 greedy", rule, [(name, v) for v in range(6, 48)]) for rule in RULES[s] for name in lenses] + [(f"{rule} pooled greedy", rule, [(n, v) for n in lenses for v in range(6, 48)]) for rule in RULES[s]]
        rows = []
        for ename, rule, pool in entries:
            key = f"{s}|{ename}"
            if key not in out: out[key] = {"rule": rule, "lineup": greedy(H, G["dev"], POS[s][rule], pool)}
            rows.append((ename, rule, out[key]["lineup"]))
        rows += [(f"end-0 {k}", "end-0", L) for k, L in FIXED[s].items()]
        json.dump(out, open("runs/e46/entries.json", "w"))
        for ename, rule, L in [r for r in rows if re.search(sys.argv[3] if len(sys.argv) > 3 else "", f"{s} {r[0]}")]:
            line = f"{s} {ename:34s} {','.join(f'{n}{v}' for n, v in L)}"
            for split in ["dev", "holdout"]:
                if judge_model != "luna-table" and split == "dev": continue
                qd = G[split]
                res, unk, cost = submit(s, qd, L, POS[s][rule], f"e46_{judge_model}_{s}_{split}_{ename.replace(' ', '_').replace(',', '_')}", judge_model)
                one = [res[i] for i in G[split + "/1tok"]]; multi = [res[i] for i in G[split + "/multi"]]
                out.setdefault(f"{s}|{ename}", {"rule": rule, "lineup": L})[f"{split}|{judge_model}"] = {"pass": sum(res.values()), "n": len(res), "1tok": [sum(one), len(one)], "multi": [sum(multi), len(multi)], "unknown": unk, "cost": cost}
                line += f" | {split} {sum(res.values())}/{len(res)} ({np.mean(list(res.values())):.3f}) 1tok {sum(one)}/{len(one)} multi {sum(multi)}/{len(multi)} unk {unk:.1%}"
            print(line, flush=True)
        json.dump(out, open("runs/e46/entries.json", "w"))
        del H

#%% python e46_position.py figure: figures/e46_position.html from runs/e46/maps.json
if __name__ == "__main__" and sys.argv[1] == "figure":
    R = json.load(open("runs/e46/maps.json"))
    COLS = {"hop": [f"pre{k:+d}" for k in range(-4, 4)] + ["end-0"], "a2": [f"rp{k:+d}" for k in range(-3, 5)] + ["end-0"]}
    XL = {"hop": ["desc-4", "desc-3", "desc-2", "desc-1", "desc end", "verb", "verb+1", "verb+2", "last"], "a2": [")-3", ")-2", ")-1", "first )", ")+1 op", ")+2", ")+3", ")+4", "last"]}
    names = [n for n in LENSES if f"hop|dev|{n}|end-0" in R or f"a2|dev|{n}|end-0" in R]
    titles = [f"{n}: {what}" for n in names for what in ["two-hop, gold bridge", "two-hop, mean distractor", "arithmetic, gold first step", "arithmetic, mean distractor"]]
    fig = make_subplots(rows=len(names), cols=4, subplot_titles=titles, horizontal_spacing=0.04, vertical_spacing=0.035)
    for r, n in enumerate(names, 1):
        for c, (s, k) in enumerate([("hop", 0), ("hop", 1), ("a2", 0), ("a2", 1)], 1):
            z = np.array([R[f"{s}|dev|{n}|{p}"]["rates"][k] if f"{s}|dev|{n}|{p}" in R else [np.nan] * 48 for p in COLS[s]]).T
            fig.add_trace(go.Heatmap(z=z, x=XL[s], y=list(range(48)), zmin=0, zmax=1, colorscale="Viridis", showscale=(r == 1 and c == 1), colorbar=dict(title="share", len=0.3, y=1, yanchor="top"),
                                     hovertemplate=f"{n} {s}<br>%{{x}}, visit %{{y}}: %{{z:.2f}}<extra></extra>"), row=r, col=c)
    fig.update_yaxes(autorange="reversed", dtick=6, title_text="visit")
    fig.update_layout(**DARK, height=430 * len(names), width=1500, margin=dict(t=60, l=50, r=20, b=40))
    note = ("<div style='color:#d8d8d2;font:14px/1.45 sans-serif;max-width:1450px;padding:14px 18px 0'>"
            "<b>E46: where a plain lens names the hidden intermediate, by token and visit.</b> Each cell: the share of dev questions whose lens readout (top 10 tokens of the state entering that visit, at that token) "
            "names the gold option under the luna table; the distractor panels show the mean over the four distractors, the chance level for one option. "
            "Two-hop (left pair): the 162 dev questions of workspace-bench and the fresh set, plain text; tokens aligned on 'desc end', the token before the prompt's last ' is'/' was'/' are'/' were' (where the phrase that "
            "describes the bridge ends, e.g. 'Paris' in '...whose capital is Paris is the'), and 'verb', that ' is'/' was' token; 10 of the 162 have no such verb and are left out. "
            "On 89 of 152 of them the verb is also the last token, so the 'verb' and 'last' columns overlap. Arithmetic (right pair): 275 dev items of workspace-bench's two-step bank in the `{e} = ` render, "
            "aligned on the first token holding ')' (for 9 of 10 shapes the ')' that closes the first step; ')+1' is the operator after it). 'last' is the last token, where the current entry reads. "
            "Lenses: logit (untrained), jmean/jlast (jlens-final-fw160, mean and same-position estimators), gen (gen2-L-a1, the v2 general sup lens, trained at the last/appended token) and a2 (e31w-c, the two-step arithmetic "
            "sup lens, trained at the last token); off their training position the trained lenses are off-distribution. Visits 0-5 are the prelude: a hit there is the lens map or the token, not the model's work. "
            "Data: runs/e46/maps.json, from e46_position.py.</div>")
    write_dark_html(fig, "figures/e46_position.html")
    html = open("figures/e46_position.html").read().replace("<body>", "<body>" + note, 1)
    open("figures/e46_position.html", "w").write(html)
    print(f"{green}figures/e46_position.html{endc}")
