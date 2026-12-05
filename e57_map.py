#%% E57: the depth map. For every family, at the entry's read position (and for chat also the last token), for each lens and visit: the share of questions whose top 10 names
# (a) the gold, (b) the final answer where it differs from the gold, (c) the question's best distractor. Then fixed visit sets against per-family sets, cross-fit.
#   python e57_map.py      tables in runs/e57/, figures/e57_depth_map.html
# Judging, from e57_tops.py's ids. A top-10 token that is a token of the prompt (or the appended <|content_text|>) never counts: it echoes the prompt.
#   tab: the luna table (utils.TableJudge): the token equals the option after normalizing, or the pair is in the table. Used for gold, distractors and votes.
#   str: the token, stripped and lowercased, is the first token of the target as the model would write it (the target with or without a leading space, as written, capitalized
#        or lowercased; a minus sign dropped), or the whole target. The final answer is not an option, so the table knows nothing about it; gold against answer is compared under
#        str for both. Answer control: another question's answer of the same family, under str: the chance rate of naming an answer of that type.
# Half-max and peak visits are taken over visits 6-47: a hit in the prelude is the lens map or the token itself, not the model's work.
# A final answer counts when it differs from the gold, has at most 3 words, and does not contain the gold (dm, rba, assoc have none).
# Best distractor: per question and lens, the distractor named at the most visits 6-47 at that position (chosen on the same data, so slightly optimistic).
import hashlib
import re
import sys
from types import SimpleNamespace

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mechtools import *

from utils import tok, TableJudge, data, scoring
from lineups import VOCAB
from e57_tops import LENSES, questions, is_chat

SETS = ["clean", "broad", "cand", "cand2", "shift", "arith2", "arith2b", "arith2x"]
LN = list(LENSES)
TEXT_ID = tok.convert_tokens_to_ids("<|content_text|>")
JUDGE = TableJudge()
NV = [scoring._norm(x) for x in VOCAB]
LOW = [x.strip().lower() for x in VOCAB]
NSPLIT, NBOOT = 5, 1000
os.makedirs("runs/e57", exist_ok=True)

def first_toks(x):
    """The stripped lowercase forms that count as naming x under str."""
    if not x: return set()
    x = x.strip().removeprefix("-")
    ids = [tok(pre + f, add_special_tokens=False)["input_ids"][0] for f in {x, x.capitalize(), x.lower()} for pre in ("", " ")]
    return {LOW[i] for i in ids if LOW[i]} | {x.lower()}

def final_answer(q):
    a, g = (q.get("answer") or "").strip(), q["intermediate"]
    return a if a and scoring._norm(a) != scoring._norm(g) and len(a.split()) <= 3 and g.lower() not in a.lower() else None

def family(s, q):
    f = q["family"]
    if f == "readout": f = "readout-ent" if q["groups"]["kind"] in ("athlete", "landmark", "musician") else "readout-proc"
    if f == "poem": f += "-chat" if is_chat(q) else "-plain"
    return f

def key(i):
    return re.sub(r"^arith2x?-[a-z]+-", "", i)  # one arithmetic item in all its renders lands in the same half

def judge_q(i, q, top, ans, ctrl):
    """top [lens, 48, 2, 10] ids -> rank [lens, 48, 2, 5] (10 = not named, table), gold/answer/control str hits [lens, 48, 2], unknown share [lens, 48, 2]."""
    echo = set(tok(q["model_input"], add_special_tokens=False)["input_ids"]) | {TEXT_ID}
    uniq = np.unique(top)
    ops = [scoring._norm(o) for o in q["options"]]
    keep = np.array([j not in echo for j in uniq])
    tab = np.array([[NV[j] == o or (NV[j], o) in JUDGE.table for o in ops] for j in uniq]) & keep[:, None]
    unk = np.array([np.mean([NV[j] not in JUDGE.seen[o] for o in ops]) for j in uniq])
    T = [first_toks(x) for x in (q["intermediate"], ans, ctrl)]
    st = np.array([[LOW[j] in T[k] for k in range(3)] for j in uniq]) & keep[:, None]
    ix = np.searchsorted(uniq, top)
    M = tab[ix]  # [lens, 48, 2, 10, 5]
    rank = np.where(M.any(3), M.argmax(3), 10).astype(np.uint8)
    S = st[ix].any(3)  # [lens, 48, 2, 3]
    return rank, S[..., 0], S[..., 1], S[..., 2], unk[ix].mean(3)

def load():
    Q = []
    for s in SETS:
        if not all(os.path.exists(f"runs/e57/tops/{s}_{l}.pt") for l in LN):
            print(f"{yellow}{s}: no tops, left out{endc}")
            continue
        qs, tops = questions(s), [t.load(f"runs/e57/tops/{s}_{l}.pt") for l in LN]
        fams = {i: family(s, q) for i, q in qs.items()}
        answers = {i: final_answer(q) for i, q in qs.items()}
        by_fam = defaultdict(list)
        for i in qs: by_fam[fams[i]].append(i)
        for i, q in pbar(qs.items(), desc=f"judge {s}"):
            peers = [answers[j] for j in by_fam[fams[i]] if answers[j] and scoring._norm(answers[j]) not in {scoring._norm(answers[i] or ""), scoring._norm(q["intermediate"])}]
            ctrl = peers[int(hashlib.md5(i.encode()).hexdigest(), 16) % len(peers)] if answers[i] and peers else None
            top = t.stack([x[i] for x in tops]).numpy()
            rank, gs, as_, ac, unk = judge_q(i, q, top, answers[i], ctrl)
            Q.append(SimpleNamespace(id=i, set=s, fam=fams[i], chat=is_chat(q), key=key(i), gi=q["options"].index(q["intermediate"]), ans=answers[i], ctrl=ctrl, rank=rank, gs=gs, as_=as_, ac=ac, unk=unk))
    return Q

def best_distractor(x):
    """[lens, 48, 2] bool: the question's most-named distractor (per lens and position, over visits 6-47) is named."""
    named = x.rank < 10  # [lens, 48, 2, 5]
    cnt = named[:, 6:].sum(1)  # [lens, 2, 5]
    cnt[:, :, x.gi] = -1
    b = cnt.argmax(-1)  # [lens, 2]
    return np.take_along_axis(named, b[:, None, :, None].repeat(48, 1), 3)[..., 0]

def curves(X):
    """Per family: rate curves [lens, 48, 2] for gold (tab, str), answer (str), answer control (str), best distractor, mean distractor, unknown share; and counts."""
    gt = np.array([(x.rank[..., x.gi] < 10) for x in X], float)
    gs = np.array([x.gs for x in X], float)
    db = np.array([best_distractor(x) for x in X], float)
    dm = np.array([np.delete(x.rank < 10, x.gi, -1).mean(-1) for x in X], float)
    unk = np.array([x.unk for x in X])
    A = [x for x in X if x.ans]
    out = dict(n=len(X), n_ans=len(A), gold=gt.mean(0), gold_str=gs.mean(0), dbest=db.mean(0), dmean=dm.mean(0), unk=unk.mean(0))
    if A:
        out |= dict(ans=np.array([x.as_ for x in A], float).mean(0), ans_ctrl=np.array([x.ac for x in A if x.ctrl], float).mean(0) if any(x.ctrl for x in A) else None,
                    gold_str_a=np.array([x.gs for x in A], float).mean(0))
    return out

def halfmax(c):
    """First visit where the curve reaches half its maximum; None if the maximum is under 0.1."""
    c = c[6:]
    return None if c.max() < 0.1 else 6 + int(np.argmax(c >= c.max() / 2))

def boot_order(A, l, p, rng):
    """Bootstrap over questions with a final answer: half-max visit of the answer minus that of the gold (both str). Returns (point, lo, hi, share of draws with both defined)."""
    G, An = np.array([x.gs[l, :, p] for x in A], float), np.array([x.as_[l, :, p] for x in A], float)
    pt = (lambda a, b: None if a is None or b is None else b - a)(halfmax(G.mean(0)), halfmax(An.mean(0)))
    d = []
    for _ in range(NBOOT):
        k = rng.integers(0, len(A), len(A))
        a, b = halfmax(G[k].mean(0)), halfmax(An[k].mean(0))
        if a is not None and b is not None: d.append(b - a)
    return pt, *(np.percentile(d, [2.5, 97.5]) if d else (np.nan, np.nan)), len(d) / NBOOT

#%% votes and lineups (read position only)
def vote_table(X):
    """[q, lens, 48]: the option each line votes for (its highest-ranked named option), -1 for none, at the read position."""
    r = np.array([x.rank[:, :, 0] for x in X]).astype(int)  # [q, lens, 48, 5]
    return np.where(r.min(-1) < 10, r.argmin(-1), -1)

def passes(V, gold, lineup):
    count = np.zeros((len(V), 5), int)
    for l, v in lineup:
        vv = V[:, l, v]
        count[np.arange(len(V))[vv >= 0], vv[vv >= 0]] += 1
    g = count[np.arange(len(V)), gold]
    count[np.arange(len(V)), gold] = -1
    return g > count.max(1)

def greedy(V, gold, famix, pool, k=10):
    """Forward selection of at most k lines (distinct visits) maximizing the mean over families of the pass rate; returns the prefix with the best objective."""
    fams = np.unique(famix)
    obj = lambda p: np.mean([p[famix == f].mean() for f in fams])
    line, best, best_line = [], -1, []
    for _ in range(k):
        cands = [(l, v) for l, v in pool if v not in {v for _, v in line}]
        sc = [obj(passes(V, gold, line + [c])) for c in cands]
        line = line + [cands[int(np.argmax(sc))]]
        if max(sc) > best: best, best_line = max(sc), list(line)
    return best_line, best

def crossfit(X, V, gold, famix, pool, per_family):
    """Pass vector [q] averaged over NSPLIT random halvings, each half scored by the set chosen on the other half. per_family: choose within each family alone."""
    P = np.zeros(len(X))
    for seed in range(NSPLIT):
        half = np.array([int(hashlib.md5(f"{seed}{x.key}".encode()).hexdigest(), 16) % 2 for x in X])
        for h in (0, 1):
            tr, te = half == h, half != h
            groups = [famix == f for f in np.unique(famix)] if per_family else [np.ones(len(X), bool)]
            for g in groups:
                L, _ = greedy(V[tr & g], gold[tr & g], famix[tr & g], pool)
                P[te & g] += passes(V[te & g], gold[te & g], L) / NSPLIT
    return P

#%% run
if __name__ == "__main__" and sys.argv[1:] != ["figure"]:
    Q = load()
    FAMS = list(dict.fromkeys(x.fam for x in Q))
    BY = {f: [x for x in Q if x.fam == f] for f in FAMS}
    SETOF = {f: BY[f][0].set for f in FAMS}
    CHAT = {f: np.mean([x.chat for x in BY[f]]) > 0.5 for f in FAMS}
    C = {f: curves(BY[f]) for f in FAMS}
    rng = np.random.default_rng(0)

    #%% per-family table: half-max visits, peak, lead visits, unknown share
    rows = []
    for f in FAMS:
        c, A = C[f], [x for x in BY[f] if x.ans]
        for l, ln in enumerate(LN):
            for p in ((0, 1) if CHAT[f] else (0,)):
                r = dict(family=f, set=SETOF[f], chat=bool(CHAT[f]), lens=ln, pos=["read", "last"][p], n=c["n"], n_ans=c["n_ans"])
                g, gs, db = c["gold"][l, :, p], c["gold_str"][l, :, p], c["dbest"][l, :, p]
                r |= dict(gold_max=round(g[6:].max(), 3), gold_peak=6 + int(g[6:].argmax()), gold_half=halfmax(g), gold_str_half=halfmax(gs), dbest_at_peak=round(db[6 + g[6:].argmax()], 3), unk_36_47=round(c["unk"][l, 36:, p].mean(), 3), unk_at_peak=round(c["unk"][l, 6 + g[6:].argmax(), p], 3), prelude_gold_max=round(g[:6].max(), 3))
                lead = g - db
                if c["n_ans"] >= 5:
                    an, gsa = c["ans"][l, :, p], c["gold_str_a"][l, :, p]
                    pt, lo, hi, ok = boot_order(A, l, p, rng)
                    lead = np.minimum(lead, gsa - an)
                    r |= dict(ans_max=round(an[6:].max(), 3), ans_peak=6 + int(an[6:].argmax()), ans_half=halfmax(an), ctrl_max=round(c["ans_ctrl"][l, 6:, p].max(), 3) if c["ans_ctrl"] is not None else None,
                              gold_str_a_max=round(gsa[6:].max(), 3), gold_str_a_peak=6 + int(gsa[6:].argmax()), gold_str_a_half=halfmax(gsa), order=pt, order_lo=lo, order_hi=hi, order_defined=ok, ans_at_gold_peak=round(an[6 + gsa[6:].argmax()], 3))
                top3 = np.argsort(-lead)[:3]
                r |= dict(lead_visits=[int(v) for v in top3], lead_vals=[round(lead[v], 3) for v in top3])
                rows.append(r)
    json.dump(rows, open("runs/e57/families.json", "w"), default=float)
    for r in rows:
        flag = " UNK>10%" if r["unk_at_peak"] > 0.1 else ""
        s = f"{r['family']:14s} {r['pos']:4s} {r['lens']:5s} n {r['n']:4d} gold max {r['gold_max']:.2f} @v{r['gold_peak']:2d} half v{r['gold_half']} | dbest@peak {r['dbest_at_peak']:.2f} unk {r['unk_at_peak']:.2f}{flag}"
        if "ans_max" in r: s += f" | ans(n {r['n_ans']}) max {r['ans_max']:.2f} @v{r['ans_peak']} half v{r['ans_half']} ctrl {r['ctrl_max']} goldstr half v{r['gold_str_a_half']} order {r['order']} [{r['order_lo']:.0f},{r['order_hi']:.0f}] def {r['order_defined']:.2f}"
        print(s + f" | lead {r['lead_visits']} {r['lead_vals']}")

    #%% cross-family: visits where gold leads answer and best distractor in every family (families whose gold max >= 0.1 at the read position)
    lead_counts = {}
    for grp, want in (("chat", [True]), ("plain", [False]), ("both", [True, False])):
        fs = [f for f in FAMS if CHAT[f] in want and C[f]["n"] >= 10]
        for l, ln in enumerate(LN):
            ok = [f for f in fs if C[f]["gold"][l, :, 0].max() >= 0.1]
            for crit in ("distractor", "distractor+answer"):
                L = []
                for f in ok:
                    c = C[f]
                    lead = c["gold"][l, :, 0] - c["dbest"][l, :, 0]
                    if crit != "distractor" and c["n_ans"] >= 5: lead = np.minimum(lead, c["gold_str_a"][l, :, 0] - c["ans"][l, :, 0])
                    L.append(lead > 0)
                L = np.array(L)
                every, vb = [int(v) for v in np.flatnonzero(L.all(0))], int(L.sum(0).argmax())
                lead_counts[grp, ln, crit] = dict(fams=ok, unreadable=[f for f in fs if f not in ok], count=L.sum(0).tolist(), every=every, best_visit=vb, fail_at_best=[f for f, x in zip(ok, L[:, vb]) if not x])
                print(f"{grp:5s} {ln:5s} vs {crit:17s}: {len(ok)} readable families ({len(fs) - len(ok)} unreadable: {[f for f in fs if f not in ok]}); gold leads in every one at visits {every}; best visit v{vb} leads in {L[:, vb].sum()}, fails {lead_counts[grp, ln, crit]['fail_at_best']}")
    json.dump({"|".join(k): v for k, v in lead_counts.items()}, open("runs/e57/lead_counts.json", "w"))

    #%% fixed sets against per-family sets, cross-fit, at the read position
    POOLS = {"pooled": [(l, v) for l in range(3) for v in range(48)], **{ln: [(l, v) for v in range(48)] for l, ln in enumerate(LN)}}
    CF = {}
    for grp, want in (("chat", [True]), ("plain", [False]), ("both", [True, False]), ("both-a1", [True, False])):  # both-a1: the arithmetic renders as one family, for objective and report
        X = [x for x in Q if CHAT[x.fam] in want and C[x.fam]["n"] >= 10]
        V, gold, famix = vote_table(X), np.array([x.gi for x in X]), np.array([("arith" if grp == "both-a1" and x.set.startswith("arith") else x.fam) for x in X])
        for pn, pool in POOLS.items():
            fixed, own = crossfit(X, V, gold, famix, pool, False), crossfit(X, V, gold, famix, pool, True)
            full, insample = greedy(V, gold, famix, pool)
            fs = list(dict.fromkeys(famix))
            fam = {f: dict(n=int((famix == f).sum()), fixed=float(fixed[famix == f].mean()), own=float(own[famix == f].mean())) | dict(zip(("own_lines", "own_insample"), greedy(V[famix == f], gold[famix == f], famix[famix == f], pool))) for f in fs}
            idx = {f: np.flatnonzero(famix == f) for f in fs}
            boot = [np.mean([(own[k] - fixed[k]).mean() for k in (rng.choice(idx[f], len(idx[f])) for f in fs)]) for _ in range(NBOOT)]
            CF[grp, pn] = dict(fixed_lines=full, fixed_insample=float(insample), fixed=float(np.mean([v["fixed"] for v in fam.values()])), own=float(np.mean([v["own"] for v in fam.values()])),
                               loss_ci=np.percentile(boot, [2.5, 97.5]).tolist(), fam=fam)
            r = CF[grp, pn]
            print(f"{grp:5s} {pn:6s}: fixed {r['fixed']:.3f} own {r['own']:.3f} loss {r['own'] - r['fixed']:+.3f} [{r['loss_ci'][0]:+.3f}, {r['loss_ci'][1]:+.3f}] (fixed in-sample {r['fixed_insample']:.3f}); fixed lines on all: {[(LN[l], v) for l, v in full]}")
    json.dump({f"{g}|{p}": v for (g, p), v in CF.items()}, open("runs/e57/crossfit.json", "w"), default=lambda o: o.tolist() if hasattr(o, "tolist") else int(o))
    for (grp, pn), r in CF.items():
        if pn != "pooled": continue
        for f, v in r["fam"].items():
            print(f"  {grp:7s} {f:14s} n {v['n']:4d} fixed {v['fixed']:.3f} own {v['own']:.3f} diff {v['own'] - v['fixed']:+.3f} own in-sample {v['own_insample']:.3f}  own lines (all) {[(LN[l], w) for l, w in v['own_lines']]}")

    #%% curves for the figure
    json.dump({f: {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in c.items()} | dict(set=SETOF[f], chat=bool(CHAT[f])) for f, c in C.items()}, open("runs/e57/curves.json", "w"))

#%% figure, from the json files: python e57_map.py figure (also run at the end of the main run)
ORDER_CHAT = ["readout-ent", "readout-proc", "broad", "kc", "kcd", "mmh", "chain", "sh-chat", "sh-achat", "assoc", "rba", "poem-chat", "brmt", "arith2-wsb", "arith2-cc", "arith2-what"]
ORDER_PLAIN = ["multihop", "mlh", "mlt", "mhmt", "wi", "wid", "mlmh", "sh-3hop", "sh-desc", "sh-lang", "sh-qa", "sh-num", "sh-aword", "sh-noturn", "multilingual", "typo", "typoh", "poem-plain", "dm",
               "arith2-eq", "arith2-ceq", "arith2-tight", "arith2-c", "arith2-eqn", "arith2-ceqn", "arith2x-eq", "arith2x-tight"]
COL = dict(gold="#3987e5", ans="#d95926", ctrl="#8a5a44", dist="#9a9a92", last="#7fb0f0")

def figure(path="figures/e57_depth_map.html", ncol=6):
    Cj, LC, CF = (json.load(open(f"runs/e57/{n}.json")) for n in ("curves", "lead_counts", "crossfit"))
    fams = [f for f in ORDER_CHAT + ORDER_PLAIN if f in Cj] + [f for f in Cj if f not in ORDER_CHAT + ORDER_PLAIN]
    nr = -(-len(fams) // ncol)
    titles = [f"{f} ({'chat' if Cj[f]['chat'] else 'plain'}, n {Cj[f]['n']}{', ans ' + str(Cj[f]['n_ans']) if Cj[f]['n_ans'] else ''})" for f in fams] + [""] * (nr * ncol - len(fams))
    titles += ["Summary 1: in how many readable families the gold is named more often than the best distractor (solid) and also more often than the final answer (dotted), per visit",
               "Summary 2: pass rate under the vote rule, cross-fit (chosen on one half, scored on the other, 5 halvings), lines pooled over the three lenses"]
    specs = [[{}] * ncol for _ in range(nr)] + [[{"colspan": ncol}] + [None] * (ncol - 1)] * 2
    fig = make_subplots(rows=nr + 2, cols=ncol, subplot_titles=titles, specs=specs, vertical_spacing=0.022, horizontal_spacing=0.035, row_heights=[1] * nr + [1.6, 1.8])
    vis = {ln: [] for ln in LN}
    def add(tr, r, c, ln=None):
        fig.add_trace(tr, row=r, col=c)
        for k in vis: vis[k].append(ln is None or ln == k)
    x = list(range(48))
    for k, f in enumerate(fams):
        r, c, d = k // ncol + 1, k % ncol + 1, Cj[f]
        for l, ln in enumerate(LN):
            show = k == 0
            g = lambda name: np.array(d[name])[l, :, 0] if d.get(name) is not None else None
            add(go.Scatter(x=x, y=g("gold"), name="gold (luna table)", line=dict(color=COL["gold"], width=2), legendgroup="gold", showlegend=show, hovertemplate=f"{f} {ln} gold v%{{x}}: %{{y:.2f}}<extra></extra>"), r, c, ln)
            add(go.Scatter(x=x, y=g("dbest"), name="best distractor (table)", line=dict(color=COL["dist"], width=1.5), legendgroup="dist", showlegend=show, hovertemplate=f"{f} {ln} best distractor v%{{x}}: %{{y:.2f}}<extra></extra>"), r, c, ln)
            if d["chat"]:
                add(go.Scatter(x=x, y=np.array(d["gold"])[l, :, 1], name="gold at the last token (chat)", line=dict(color=COL["last"], width=1, dash="dash"), legendgroup="last", showlegend=f == "readout-ent",
                               hovertemplate=f"{f} {ln} gold at <|message_model|> v%{{x}}: %{{y:.2f}}<extra></extra>"), r, c, ln)
            if d.get("ans") is not None and d["n_ans"] >= 5:
                add(go.Scatter(x=x, y=g("ans"), name="final answer (first token)", line=dict(color=COL["ans"], width=2), legendgroup="ans", showlegend=f == "multihop", hovertemplate=f"{f} {ln} answer v%{{x}}: %{{y:.2f}}<extra></extra>"), r, c, ln)
                add(go.Scatter(x=x, y=g("gold_str_a"), name="gold (first token, same questions)", line=dict(color=COL["gold"], width=1, dash="dot"), legendgroup="gstr", showlegend=f == "multihop", hovertemplate=f"{f} {ln} gold first-token v%{{x}}: %{{y:.2f}}<extra></extra>"), r, c, ln)
                if d.get("ans_ctrl") is not None:
                    add(go.Scatter(x=x, y=g("ans_ctrl"), name="answer control (another question's answer)", line=dict(color=COL["ctrl"], width=1, dash="dot"), legendgroup="ctrl", showlegend=f == "multihop", hovertemplate=f"{f} {ln} answer control v%{{x}}: %{{y:.2f}}<extra></extra>"), r, c, ln)
        for v in (6, 18, 30, 42): fig.add_vline(x=v - 0.5, line=dict(color="#444", width=1), row=r, col=c)
        fig.update_yaxes(range=[0, 1.02], dtick=0.5, row=r, col=c)
        fig.update_xaxes(dtick=6, row=r, col=c)
    for l, ln in enumerate(LN):
        for grp, color in (("chat", "#c98500"), ("plain", "#199e70")):
            for crit, dash in (("distractor", "solid"), ("distractor+answer", "dot")):
                e = LC[f"{grp}|{ln}|{crit}"]
                add(go.Scatter(x=x, y=e["count"], name=f"{grp}: of {len(e['fams'])} readable families", line=dict(color=color, width=2, dash=dash), legendgroup=f"s{grp}{crit}", showlegend=crit == "distractor",
                               hovertemplate=f"{grp} {ln} {crit}: v%{{x}} %{{y}} of {len(e['fams'])}<extra></extra>"), nr + 1, 1, ln)
    bars = [(g, CF[f"{g}|pooled"]) for g in ("chat", "plain")]
    fx = [f for f in fams if any(f in b["fam"] for _, b in bars)]
    get = lambda f, key: next(b["fam"][f][key] for _, b in bars if f in b["fam"])
    both = CF["both|pooled"]["fam"]
    for name, ys, color in (("fixed set for the format (chat or plain)", [get(f, "fixed") for f in fx], "#3987e5"), ("one fixed set for both formats", [both[f]["fixed"] for f in fx], "#7f6fd0"),
                            ("family's own set (cross-fit)", [get(f, "own") for f in fx], "#d95926"), ("family's own set, chosen and scored on all its questions (optimistic)", [get(f, "own_insample") for f in fx], "#5a5a55")):
        add(go.Bar(x=fx, y=ys, name=name, marker_color=color, hovertemplate="%{x}: %{y:.3f}<extra>" + name + "</extra>"), nr + 2, 1)
    fig.update_xaxes(dtick=6, row=nr + 1, col=1)
    fig.update_yaxes(title_text="families", row=nr + 1, col=1)
    fig.update_yaxes(title_text="pass rate", range=[0, 1], row=nr + 2, col=1)
    fig.update_layout(barmode="group")
    buttons = [dict(label=ln, method="update", args=[{"visible": vis[ln]}]) for ln in ("logit", "jmean", "gen")]
    fig.update_layout(**DARK, height=210 * nr + 720, width=1380, margin=dict(t=150, l=50, r=20, b=60), legend=dict(orientation="h", y=1.004, yanchor="bottom", x=0.08),
                      updatemenus=[dict(buttons=buttons, direction="right", x=0, y=1.004, xanchor="right", yanchor="bottom", bgcolor="#333", font=dict(color="#ddd"))])
    for tr, v in zip(fig.data, vis["logit"]): tr.visible = v
    fig.update_annotations(font_size=11)
    s = {g: CF[f"{g}|pooled"] for g in ("chat", "plain", "both")}
    lines = "; ".join(f"{g} {s[g]['fixed']:.3f} against {s[g]['own']:.3f} (own minus fixed {s[g]['own'] - s[g]['fixed']:+.3f}, 95% interval {s[g]['loss_ci'][0]:+.3f} to {s[g]['loss_ci'][1]:+.3f})" for g in s)
    note = ("<div style='color:#d8d8d2;font:14px/1.45 sans-serif;max-width:1550px;padding:14px 18px 0'>"
            "<b>E57: at which visit does a lens name the gold, the final answer and the best distractor, family by family?</b> "
            "Each small panel is one family of questions. x: the visit (the model's 48 layer applications; the state entering that visit; grey lines mark the prelude 0-5, the three passes of the looped core 6-17, 18-29, 30-41, and the coda 42-47). "
            "y: the share of the family's questions whose lens readout (top 10 tokens) names the target, read at the entry's position: the <|content_text|> token appended after <|message_model|> for chat prompts, the last token for plain text. "
            "<b>Blue</b>: the gold option, under the luna table. <b>Grey</b>: the question's most-named distractor (same type as the gold). <b>Orange</b>: the final answer, where the question has one that differs from the gold "
            "(two-hop: the property of the bridge; arithmetic: the full result; multilingual: the word in the prompt's language); it is not an option, so it is matched by its first token, and the dotted blue line is the gold under the same "
            "first-token rule on the same questions. Dotted brown: the chance level for the answer (another question's answer of the same family). Dashed light blue: the gold at the prompt's last token, for chat. "
            "A prompt token in the top 10 never counts. The buttons switch the lens: logit (untrained, shown first), gen (gen2-L-a1, the v2 general trained lens, which also names golds at early visits from the map itself, T3), jmean (jlens-final-fw160, mean estimator). "
            "The tested rule: on a multi-step question the gold (the intermediate) should rise at earlier visits than the final answer. "
            f"Summary 2 compares a fixed set of up to 10 lines (distinct visits) chosen for all families of a format at once with each family's own set, both chosen on half the questions and scored on the other half; mean over families: {lines}. "
            "Data: runs/e57/*.json, from e57_tops.py and e57_map.py.</div>")
    write_dark_html(fig, path)
    html = open(path).read().replace("<body>", "<body>" + note, 1)
    open(path, "w").write(html)
    print(f"{green}{path}{endc}")

if __name__ == "__main__":
    figure()
