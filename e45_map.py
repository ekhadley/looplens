#%% E45: the coverage map from e45_cover.py's top 10 ids. Every (lens, visit, token) line of every question is judged, for each of its five options, by
#   tab: the luna table (utils.TableJudge), plus the single pieces of a multi-token gold that luna accepted alone in E47 (runs/e47_ceiling/table.jsonl)
#   str: the token, case and spaces ignored, equals the option or is a prefix of it of 3 or more characters
# A cell is (lens, visit, d), d = tokens from the end (1 is v5's position: the last token, or for a chat prompt the appended <|content_text|>); d over 24 is pooled as "far".
# A cell counts as coverage for a family when the gold is named there clearly more often than a distractor: rate(gold) - mean rate(distractor) >= 0.1 and rate(gold) >= 2 mean rate(distractor), over
# the family's questions (passes and failures, at least 10 with that d). Each failure goes to a bin: lineup (a coverage cell at d = 1, or one of v5's own lines voted gold under luna),
# position (a coverage cell at another d), nowhere. A top-10 token that is a token of the prompt is never counted (it echoes the prompt, often the next prompt token). Questions where only one of v5's own lines (the restart lines included) voted gold under luna are counted apart. The control runs the same bins with each distractor in the gold's place, over the same cells.
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mechtools import *

from utils import tok, TableJudge, data, scoring, evaluate
from lineups import VOCAB
from e45_cover import LENSES, TEXT, is_chat

SETS = {"cand": "runs/cand_v5-rsa2_ndif", "cand2": "runs/cand2_v5"}
FAR, NEAR = 25, 24  # d index 25 pools every d > 24
TEXT_ID = tok.convert_tokens_to_ids(TEXT)
NORM = defaultdict(set)  # normalized token -> vocab ids
LOW = defaultdict(set)  # stripped lowercase token -> vocab ids
for i, x in enumerate(VOCAB):
    NORM[scoring._norm(x)].add(i)
    LOW[x.strip().lower()].add(i)
JUDGE = TableJudge()
NAMED_BY = defaultdict(set)
for token, option in JUDGE.table: NAMED_BY[option].add(token)
E47 = {r["id"]: [a.split(":", 1)[1] for a in r["accepted"] if ":" in a] for r in map(json.loads, open("runs/e47_ceiling/table.jsonl"))}

def ids_tab(option, qid=None, gold=False):
    o = scoring._norm(option)
    extra = {scoring._norm(p) for p in E47.get(qid, [])} if gold else set()
    return set().union(*(NORM[x] for x in {o} | NAMED_BY[o] | extra if x))

def ids_str(option):
    g = option.strip().lower()
    return set().union(LOW[g], *(LOW[g[:k]] for k in range(3, len(g))))

def one_token(gold):
    return any(len(tok(f, add_special_tokens=False)["input_ids"]) == 1 for f in {gold, gold.capitalize(), " " + gold, " " + gold.capitalize()})

def load(s):
    """Per question: the row, v5's result, and rank[crit] [lens, visit, T, option] (10 = not named), gold first among the options."""
    qs, res = data.read_questions(f"data/{s}.jsonl"), {r["id"]: r for r in map(json.loads, open(f"{SETS[s]}/results.jsonl"))}
    table = {r["id"]: r for r in map(json.loads, open(f"{SETS[s]}/table.jsonl"))}
    out = {}
    for i, q in pbar(qs.items(), desc=f"judge {s}"):
        if q["family"] == "conj" or not all(os.path.exists(f"runs/e45/tops/{l}/{i}.pt") for l in LENSES): continue
        files = [t.load(f"runs/e45/tops/{l}/{i}.pt") for l in LENSES]
        appended = files[0]["acts_dir"] == "acts/e45" and is_chat(q)
        if is_chat(q) and not appended: continue  # a chat prompt needs the harvest with the appended token
        top = t.stack([f["top"] for f in files]).long()  # [lens, visit, T, 10]
        ids = tok(q["model_input"], add_special_tokens=False)["input_ids"] + [TEXT_ID] * appended
        raw, top = top, t.where(t.isin(top, t.tensor(ids)), -1, top)  # echoes: a token of the prompt itself is never counted as naming
        opts = [q["intermediate"]] + [o for o in q["options"] if o != q["intermediate"]]
        assert len(ids) == top.shape[2], (i, len(ids), top.shape)
        rank = {}
        for crit, f in (("tab", lambda o, k: ids_tab(o, i, k == 0)), ("str", lambda o, k: ids_str(o))):
            r = t.full((*top.shape[:3], 5), 10, dtype=t.uint8)
            for k, o in enumerate(opts):
                hit = t.isin(top, t.tensor(sorted(f(o, k)) or [-2]))  # -1 marks an echo, -2 matches nothing
                r[..., k] = t.where(hit.any(-1), hit.int().argmax(-1), 10).to(t.uint8)
            rank[crit] = r
        known = t.tensor(sorted(set.intersection(*(set().union(*(NORM[x] for x in JUDGE.seen[scoring._norm(o)])) for o in opts))) or [-1])
        out[i] = SimpleNamespace(q=q, fam=q["family"], ids=ids, chat=is_chat(q), passed=table[i]["pass"], route=table[i]["route"], votes=res[i]["layer_votes"], gold1=one_token(q["intermediate"]),
                                 rank=rank, unknown=1 - t.isin(raw[:, :, -1], known).float().mean().item(), unknown_all=1 - t.isin(raw, known).float().mean().item(), T=top.shape[2])
    return out

def dview(rank):
    """[lens, visit, 18, option] bool: named at d = 1..16 (index d) and anywhere at d > 16 (index 17); index 0 unused."""
    named = rank < 10
    T = named.shape[2]
    out = t.zeros((*named.shape[:2], FAR + 1, 5), dtype=t.bool)
    for d in range(1, min(NEAR, T) + 1): out[:, :, d] = named[:, :, T - d]
    if T > NEAR: out[:, :, FAR] = named[:, :, :T - NEAR].any(2)
    return out

def cells(qs, crit):
    """Per family: (gold rate, mean distractor rate, n) over [lens, visit, d], and the coverage mask."""
    out = {}
    for fam in dict.fromkeys(x.fam for x in qs.values()):
        X = [x for x in qs.values() if x.fam == fam]
        D = t.stack([dview(x.rank[crit]) for x in X]).float()  # [q, lens, visit, d, option]
        has = t.tensor([[d <= x.T if d <= NEAR else x.T > NEAR for d in range(FAR + 1)] for x in X]).float()  # [q, d]
        n = has.sum(0)
        rate = (D * has[:, None, None, :, None]).sum(0) / n.clamp(min=1)[None, None, :, None]
        g, dm = rate[..., 0], rate[..., 1:].mean(-1)
        out[fam] = SimpleNamespace(g=g, d=dm, dmax=rate[..., 1:].max(-1).values, n=n, ok=(g - dm >= 0.1) & (g >= 2 * dm) & (n >= 10)[None, None])
    return out

def dvote(rank):
    """dview, but a line counts for an option only if that option is the one it votes for: named, and ranked strictly above every other option it names."""
    r = rank.int()
    other = t.stack([t.cat([r[..., :k], r[..., k + 1:]], -1).min(-1).values for k in range(5)], -1)
    return dview(t.where((r < 10) & (r < other), 0, 10).to(t.uint8))

def bins(x, C, crit, k=0, vote=False):
    """The bin of question x for option k (0 the gold), with the cells that cover it: lineup, position or nowhere."""
    D = (dvote if vote else dview)(x.rank[crit])[..., k] & C.ok
    if D[:, :, 1].any(): return "lineup", D[:, :, 1].nonzero().tolist()
    if D.any(): return "position", D.nonzero().tolist()
    return "nowhere", []

#%% Where the hits are: for each family's position-bin failures, the (d, token) of their coverage cells, and the lenses and visits of the lineup-bin ones
def where(Q, C, crit, fam, nshow=6):
    X = [x for x in Q.values() if x.fam == fam and not x.passed]
    pos, line = Counter(), Counter()
    for x in X:
        b, hits = bins(x, C[fam], crit)
        if b == "position":
            for d in {d for _, _, d in hits}:
                if d <= NEAR: pos[d, repr(VOCAB[x.ids[-d]])] += 1
                else:
                    p = int((x.rank[crit][..., :x.T - NEAR, 0] < 10).nonzero()[:, 2].max())  # the far position nearest the end where some line names the gold
                    pos["far", repr(VOCAB[x.ids[p]]), x.T - p] += 1
        if b == "lineup":
            for l, v in {(l, v) for l, v in hits}: line[LENSES[l], v] += 1
    return pos.most_common(nshow), line.most_common(nshow)

#%% J-lens estimators: gold and mean distractor rate by visit at d = 1..4, for logit, jmean and jlast
def estimators(Q, crit, fams=("poem", "assoc", "rba", "mmh")):
    for fam in fams:
        X = [x for x in Q.values() if x.fam == fam]
        D = t.stack([dview(x.rank[crit]) for x in X]).float().mean(0)  # [lens, visit, d, option]
        print(f"{bold}{fam}{endc} n={len(X)}  (gold / mean distractor, best visit; and the mean over visits 30-47)")
        for d in range(1, 5):
            row = []
            for l in (0, 1, 2):
                g, dm = D[l, :, d, 0], D[l, :, d, 1:].mean(-1)
                v = int((g - dm).argmax())
                row.append(f"{LENSES[l]:5} {g[v]:.2f}/{dm[v]:.2f}@{v:2} late {g[30:].mean():.2f}/{dm[30:].mean():.2f}")
            print(f"  d={d} {repr(VOCAB[X[0].ids[-d]]):18}  " + "   ".join(row))

#%% The figure: per family, the gold rate over (d, visit) for the lens with the largest gold-minus-distractor gap in each cell, and the mean distractor rate of that lens there
def figure(Q, crit, path="figures/e45_coverage.html"):
    C = cells(Q, crit)
    fams = list(C)
    fig = make_subplots(rows=len(fams), cols=2, subplot_titles=[f"{f}: {s}" for f in fams for s in ("gold named", "mean distractor named")], vertical_spacing=0.25 / len(fams), horizontal_spacing=0.05)
    ylab = [str(d) for d in range(1, NEAR + 1)] + ["far"]
    for r, fam in enumerate(fams, 1):
        c = C[fam]
        best = (c.g - c.d).argmax(0)  # [visit, d]: the lens
        g, dm = (z.gather(0, best[None])[0][:, 1:].T.numpy() for z in (c.g, c.d))  # [d, visit]
        lens = np.array(LENSES)[best[:, 1:].T.numpy()]
        for col, z in ((1, g), (2, dm)):
            fig.add_trace(go.Heatmap(z=z, x=list(range(48)), y=ylab, zmin=0, zmax=1, colorscale="Viridis", showscale=r == 1 and col == 1, customdata=lens,
                                     hovertemplate="visit %{x}, d=%{y}<br>%{z:.2f} (%{customdata})<extra></extra>"), r, col)
        fig.update_yaxes(autorange="reversed", title_text="tokens from end" if r == 1 else None, row=r, col=1)
        fig.update_yaxes(autorange="reversed", row=r, col=2)
    fig.update_xaxes(title_text="visit", row=len(fams))
    fig.update_layout(template="plotly_dark", height=230 * len(fams), width=1300, title=f"E45: where a line names the gold ({crit} criterion). d=1 is v5's read position (last token, or the appended token for chat). "
                      "Best of logit / jlens.mean / jlens.last / gen per cell (hover).", font_size=11)
    fig.write_html(path)

#%% gpt-6-luna on a fixed set of cells per family: the K cells at d = 1 and the K at d = 2..16 with the largest gold-minus-distractor gap under either criterion, read for every question
# of the family (passes and failures), 10 lines to a judge call. Returns {question id: [cell, option] best rank (1 to 10) at which luna names the option, 11 for not named} and the cells per family.
def luna_cells(Q, K=20, name="e45_luna"):
    if os.path.exists("runs/e45/luna_rank.pt"):  # the cells are frozen once judged: the luna table grows with every luna call, so choosing them again would choose other cells
        f = t.load("runs/e45/luna_rank.pt")
        return f["rank"], f["chosen"]
    Cs = [cells(Q, crit) for crit in ("tab", "str")]
    chosen, subs, qmap = {}, [], {}
    for fam in Cs[0]:
        gap = t.maximum(*((c.g - c.d) * (c.n >= 10)[None, None] for c in (C[fam] for C in Cs)))  # [lens, visit, d]
        gap[:, :, 0], gap[:, :, FAR] = -1, -1
        at1 = [(*divmod(j, 48), 1) for j in gap[:, :, 1].flatten().topk(K).indices.tolist()]
        g2 = gap.clone(); g2[:, :, 1] = -1
        rest = [tuple(np.unravel_index(j, g2.shape)) for j in g2.flatten().topk(K).indices.tolist()]
        chosen[fam] = at1 + [tuple(map(int, c)) for c in rest]
    line_ids = {}
    for i, x in Q.items():
        files = {l: t.load(f"runs/e45/tops/{LENSES[l]}/{i}.pt")["top"] for l in {l for l, _, _ in chosen[x.fam]}}
        line_ids[i] = [files[l][v, x.T - d].tolist() if d <= x.T else [-1] * 10 for l, v, d in chosen[x.fam]]
        lines = [[VOCAB[j] or tok.convert_ids_to_tokens(j) if j >= 0 else "." for j in row] for row in line_ids[i]]
        for k in range(0, len(lines), 10):
            subs.append({"id": f"{i}#{k}", "readouts": [{"layer": j, "tokens": toks} for j, toks in enumerate(lines[k:k + 10])]})
            qmap[f"{i}#{k}"] = x.q
    ThreadPoolExecutor().submit(evaluate, subs, name=name, model="gpt-6-luna", questions=qmap, out_dir=f"runs/{name}").result()
    named = {}
    for c in map(json.loads, open(f"runs/{name}/judge_calls.jsonl")):
        i, k = c["id"].rsplit("#", 1)
        q, sub = qmap[c["id"]], next(s for s in subs if s["id"] == c["id"])
        opts = [q["intermediate"]] + [o for o in q["options"] if o != q["intermediate"]]
        m, _ = scoring.verified_mapping(c["parsed"], sub["readouts"], 5)
        arr = named.setdefault(i, t.full((len(chosen[Q[i].fam]), 5), 11, dtype=t.uint8))
        for layer, got in m.items():
            for oi, r in got.items():
                if line_ids[i][int(k) + layer][r - 1] not in Q[i].ids: arr[int(k) + layer, opts.index(q["options"][oi])] = r  # echoes of the prompt are not counted
    t.save({"rank": named, "chosen": chosen}, "runs/e45/luna_rank.pt")
    return named, chosen

def crossfit(R, passed, cl, d_allowed, seed=0):
    """A lineup of at most 10 cells (distinct visits, one d) chosen greedily on one half of a family's questions to pass the most, scored on the other half; both ways.
    R [q, cell, option] luna ranks. Returns (passes of the chosen lineups on their held-out halves, the lineups)."""
    r = R.int()
    other = t.stack([t.cat([r[..., :k], r[..., k + 1:]], -1).min(-1).values for k in range(5)], -1)
    vote = (r <= 10) & (r < other)  # [q, cell, option]: the line votes for this option
    half = t.randperm(len(R), generator=t.Generator().manual_seed(seed)) % 2 == 0
    def passes(L, m):
        if not L: return t.zeros(int(m.sum()), dtype=t.bool)
        c = vote[m][:, L].sum(1)
        return c[:, 0] > c[:, 1:].max(-1).values
    total, lineups = 0, []
    for train in (half, ~half):
        best = (-1, [])
        for d in d_allowed:
            L = []
            while len(L) < 10:
                cand = [j for j, (l, v, dd) in enumerate(cl) if dd == d and j not in L and v not in {cl[i][1] for i in L}]
                if not cand: break
                score = [int(passes(L + [j], train).sum()) for j in cand]
                if max(score) <= int(passes(L, train).sum()): break
                L.append(cand[int(np.argmax(score))])
            best = max(best, (int(passes(L, train).sum()), L), key=lambda b: b[0])
        total += int(passes(best[1], ~train).sum())
        lineups.append([(LENSES[cl[j][0]], cl[j][1], cl[j][2]) for j in best[1]])
    return total, lineups

#%% The bins under luna, over its fixed cells
def luna_report(Q, named, chosen):
    for fam, cl in chosen.items():
        X = [x for x in Q.values() if x.fam == fam and x.q["id"] in named]
        R = t.stack([named[x.q["id"]] for x in X])
        A = (R <= 10).float()  # [q, cell, option]
        g, dm = A[..., 0].mean(0), A[..., 1:].mean(-1).mean(0)
        ok = (g - dm >= 0.1) & (g >= 2 * dm)
        at1 = t.tensor([d == 1 for _, _, d in cl])
        def b(x, k):
            hit = (named[x.q["id"]][:, k] <= 10) & ok
            return "lineup" if (hit & at1).any() else "position" if hit.any() else "nowhere"
        tab = t.stack([t.stack([dview(x.rank["tab"])[l, v, d] for l, v, d in cl]) for x in X])  # the table's verdicts at the same cells
        agree = (tab[..., 0] & A[..., 0].bool()).sum() / A[..., 0].sum().clamp(min=1)
        best = [(LENSES[cl[j][0]], cl[j][1], cl[j][2], round(float(g[j]), 2), round(float(dm[j]), 2)) for j in (g - dm).argsort(descending=True)[:4].tolist()]
        p1, L1 = crossfit(R, None, cl, [1])
        p2, L2 = crossfit(R, None, cl, sorted({d for _, _, d in cl}))
        v5p = sum(x.passed for x in X)
        print(f"{bold}{fam}{endc} n={len(X)} v5 passes {v5p}; cross-fit lineup of these cells at d=1: {p1} ({L1[0][:5]}...), at the best single d: {p2} (d={L2[0][0][2] if L2[0] else None}, {L2[1][0][2] if L2[1] else None})")
        print(f"{bold}{fam}{endc} cells ok {int(ok.sum())}/{len(cl)} (d=1 {int((ok & at1).sum())}); luna-named gold also named by the table: {agree:.2f}; best cells (lens, visit, d, gold, distractor) {best}")
        for pf in (False, True):
            for g1 in (True, False):
                Y = [x for x in X if x.passed == pf and x.gold1 == g1]
                if not Y: continue
                c, ctrl = Counter(b(x, 0) for x in Y), Counter(b(x, k) for x in Y for k in range(1, 5))
                v5 = sum(b(x, 0) != "lineup" and x.q["intermediate"] in x.votes.values() for x in Y)
                print(f"  {'pass' if pf else 'FAIL'} {'1tok' if g1 else 'mtok'} n={len(Y):3}  " + "  ".join(f"{k} {c[k]:3}" for k in ("lineup", "position", "nowhere")) + f" (v5-vote {v5})   | distractor: " + "  ".join(f"{k} {ctrl[k] / 4:5.1f}" for k in ("lineup", "position", "nowhere")))
        pos, line = Counter(), Counter()  # where the failures' hits are: (d, token) for the position bin, (lens, visit) for the lineup bin
        for x in X:
            if x.passed: continue
            hit = ((named[x.q["id"]][:, 0] <= 10) & ok).nonzero()[:, 0].tolist()
            if b(x, 0) == "position": pos.update({(cl[j][2], VOCAB[x.ids[-cl[j][2]]]) for j in hit})
            if b(x, 0) == "lineup": line.update({(LENSES[cl[j][0]], cl[j][1]) for j in hit if cl[j][2] == 1})
        print(f"  position hits (d, token): {pos.most_common(6)}\n  lineup hits (lens, visit): {line.most_common(8)}")

#%% The bins per family, for gold and for the distractor control
if __name__ == "__main__" and sys.argv[1:2] == ["luna"]:
    Q = load("cand") | load("cand2")
    luna_report(Q, *luna_cells(Q))

if __name__ == "__main__" and sys.argv[1:2] == ["fig"]:
    figure(load("cand") | load("cand2"), "tab")

if __name__ == "__main__" and not sys.argv[1:]:
    Q = load("cand") | load("cand2")
    for crit in ("tab", "str"):
        C = cells(Q, crit)
        print(f"\n{bold}criterion {crit}{endc}")
        for fam, c in C.items():
            X = [x for x in Q.values() if x.fam == fam]
            for pf in (False, True):
                for g1 in (True, False):
                    Y = [x for x in X if x.passed == pf and x.gold1 == g1]
                    if not Y: continue
                    b = Counter(bins(x, c, crit)[0] for x in Y)
                    v5 = sum(bins(x, c, crit)[0] != "lineup" and x.q["intermediate"] in x.votes.values() for x in Y)  # v5's own lines (with the restart lines) voted gold under luna
                    ctrl = Counter(bins(x, c, crit, k)[0] for x in Y for k in range(1, 5))
                    bv, cv = Counter(bins(x, c, crit, vote=True)[0] for x in Y), Counter(bins(x, c, crit, k, vote=True)[0] for x in Y for k in range(1, 5))
                    print(f"{fam:6} {'pass' if pf else 'FAIL'} {'1tok' if g1 else 'mtok'} n={len(Y):3}  " + "  ".join(f"{k} {b[k]:3}" for k in ("lineup", "position", "nowhere")) + f" (v5-vote {v5})" +
                          f"   | distractor: " + "  ".join(f"{k} {ctrl[k] / 4:5.1f}" for k in ("lineup", "position", "nowhere")) + f"   unknown@d1 {np.mean([x.unknown for x in Y]):.2f}" +
                          f"\n{'':22}votes: lineup {bv['lineup']:3}  position {bv['position']:3}  nowhere {bv['nowhere']:3}   | distractor: lineup {cv['lineup'] / 4:5.1f}  position {cv['position'] / 4:5.1f}")
            if crit == "tab": print(f"{'':22}cells {int(c.ok.sum())} (at d=1 {int(c.ok[:, :, 1].sum())}); position hits (d, token): {where(Q, C, crit, fam)[0]}; lineup hits (lens, visit): {where(Q, C, crit, fam)[1]}")

if __name__ == "__main__" and sys.argv[1:2] == ["est"]:
    Q = load("cand") | load("cand2")
    for crit in ("tab", "str"):
        print(f"\n{bold}criterion {crit}{endc}")
        estimators(Q, crit)
    for fam in ("mlt", "typoh", "mlh"):  # where the last word starts, in tokens from the end
        print(fam, "d of the last word's first token:", Counter(next(d for d in range(1, x.T) if VOCAB[x.ids[-d]].startswith(" ")) for x in Q.values() if x.fam == fam).most_common(6))
    figure(Q, "tab")
