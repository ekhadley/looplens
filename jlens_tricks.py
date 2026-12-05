#%% E9: inference-time changes to the matrices of jlens-final-fw160 (the J-lens of E4): one matrix read at every visit, means of the matrices over visits,
# the top singular directions of a matrix removed, E5's mean log-probability contrast, and a matrix chosen per line. Every variant reads all 48 visits at
# the four rule positions of search.py. Each line votes under the luna table, and any set of lines is then scored offline from the votes, as search.py does.
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from huggingface_hub import hf_hub_download
from plotly.subplots import make_subplots
from safetensors import safe_open

from mechtools import *

from utils import load_set, headline, compare_lenses, TableJudge, tok, U, norm, scoring, stratum, WEIGHTS, STARTER_VISITS
from lens_eval.run import evaluate

t.set_grad_enabled(False)
D = U.shape[1]
RULES = ["last", "qmark", "before_q", "second_last"]
LINES = [(v, rule) for rule in RULES for v in range(48)]  # the columns of a vote matrix, as in search.py
KS = [0, 1, 2, 5, 10, 20, 50]  # how many of a matrix's top singular directions are removed
OUT = "runs/jlens_tricks.pt"

with safe_open(hf_hub_download("eekay/looplens-jlens", "jlens-final-fw160/jlens.safetensors"), "pt") as f:
    J = t.stack([f.get_slice("J_mean")[6 if u in (18, 30) else u] for u in range(48)]).float()  # [visit, final state, state entering the visit], on the CPU. Visits 18 and 30 enter with the prelude output, as visit 6 does.

def mean(visits):
    """The mean of these visits' matrices, each at Frobenius norm 1. The norms run from 0.04 (visit 12) to 16 (visit 43), and a lens's ranking ignores its matrix's scale."""
    M = J[list(visits)]
    return (M / M.flatten(1).norm(dim=1)[:, None, None]).mean(0, keepdim=True)

def per_visit(window):
    return t.cat([mean(window(v)) for v in range(48)])

def block(v):
    """The visits whose entering state is a sum of the same block as visit v's (the state entering a block's first visit is the finished sum of the block before)."""
    return [u for u in range(48) if u not in (18, 30) and (u - 1) // 6 == ((6 if v in (18, 30) else v) - 1) // 6]

def passes_of(v):
    """The visits whose entering state stands at the same place in another pass."""
    return [7 + (v - 7) % 12 + 12 * p for p in range(3)] if 7 <= v <= 41 and v not in (18, 30) else [v]

BANDS = [(0, 47), (24, 46), (29, 46), (29, 35), (31, 36), (37, 42), (43, 47)]  # 24 and 29 are 50% and 60% of the 48 visits; 31-36, 37-42 and 43-47 are the sums of pass 3's two core blocks and of the coda
FAMILIES = {  # name -> (the matrices, [48, d, d] or [1, d, d] for one matrix read at every visit; the numbers of directions removed)
    "per-visit": (lambda: J, KS),
    "logit lens": (lambda: t.eye(D)[None], [0]),
    **{f"source {s}": (lambda s=s: J[[s]], KS if s in (33, 36, 42) else [0]) for s in range(48)},
    **{f"mean {a}-{b}": (lambda a=a, b=b: mean(range(a, b + 1)), KS) for a, b in BANDS},
    "raw mean 29-46": (lambda: J[29:47].mean(0, keepdim=True), KS),
    "neighbours 1": (lambda: per_visit(lambda v: range(max(v - 1, 0), min(v + 2, 48))), KS),
    "neighbours 2": (lambda: per_visit(lambda v: range(max(v - 2, 0), min(v + 3, 48))), KS),
    "block mean": (lambda: per_visit(block), KS),
    "pass mean": (lambda: per_visit(passes_of), KS),
}

VOCAB = [tok.decode([i]) for i in range(U.shape[0])]
WORD = [scoring._norm(s) for s in VOCAB]  # a token's normal form on its line
SHOWN = [scoring._norm(s.replace("\n", "\\n")) for s in VOCAB]  # the normal form of the token as the judge's prompt shows it, which is what the judge cites
INDEX = {w: n for n, w in enumerate(dict.fromkeys(WORD + SHOWN))}
WG, SG = (t.tensor([INDEX[w] for w in words], device="cuda") for words in (WORD, SHOWN))
BY_SHOWN, NAMED_BY = defaultdict(list), defaultdict(set)
for i, w in enumerate(SHOWN):
    BY_SHOWN[w].append(i)
for w, o in TableJudge().table:
    NAMED_BY[o].add(w)

def rule_positions(text):
    """{rule: token index in text}, as in search.py."""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    qs = [i for i, j in enumerate(ids) if "?" in tok.decode([j])]
    n = len(ids)
    return {"last": n - 1, "qmark": qs[-1] if qs else n - 1, "before_q": qs[-1] - 1 if qs else n - 1, "second_last": n - 2}

def naming(q):
    """[vocab] bitmask: bit k is set for a token whose shown form is option k or is paired with it in the luna table."""
    bits = defaultdict(int)
    for k, o in enumerate(map(scoring._norm, q["options"])):
        for i in (i for w in {o, *NAMED_BY[o]} - {""} for i in BY_SHOWN[w]):
            bits[i] |= 1 << k
    mask = t.zeros(len(VOCAB), dtype=t.uint8)
    mask[t.tensor(list(bits), dtype=t.long)] = t.tensor(list(bits.values()), dtype=t.uint8)
    return mask

def votes(ids, mask):
    """The option each line votes for, or -1, by the leaderboard's rule (lens_eval.scoring). ids: [..., 10] token ids, best first.
    A cited token counts at the first rank where a token with that normal form stands. The line votes for the option with the best rank, and for none if two options share it."""
    bits = (mask[ids].long()[..., None] >> t.arange(5, device="cuda")) & 1 > 0  # [..., token, option]
    same = WG[ids][..., :, None] == SG[ids][..., None, :]  # [..., rank, token]: the token's shown form is the normal form at this rank
    named = (same[..., None] & bits[..., None, :, :]).any(-2)  # [..., rank, option]
    rank = t.where(named.any(-2), named.int().argmax(-2), 10)
    best = rank.min(-1)
    return t.where((best.values < 10) & ((rank == best.values[..., None]).sum(-1) == 1), best.indices, -1)

def top_directions(M, K):
    """(A [n, d, K], B [n, K, d]): A[:, :, :k] @ B[:, :k] is the part of each matrix in its top k singular directions."""
    if not K:
        return M.new_zeros(len(M), D, 0), M.new_zeros(len(M), 0, D)
    A, B = zip(*((u[:, :K].clone(), s[:K, None] * vh[:K]) for u, s, vh in map(t.linalg.svd, M)))
    return t.stack(A), t.stack(B)

def states(questions):
    """[question, rule, visit, d_model]: the state entering every visit at each rule's token."""
    pos = {i: rule_positions(q["model_input"]) for i, q in questions.items()}
    return t.stack([t.load(f"acts/local/{i}.pt")[:, [pos[i][r] for r in RULES]].transpose(0, 1) for i in pbar(questions, desc="load states")])

def sweep(questions):
    """{"family|k": [question, line] votes} for every family and every number of removed directions."""
    H, masks, out = states(questions), [naming(q) for q in questions.values()], {}
    for name, (make, ks) in FAMILIES.items():
        M = A = B = None  # frees the family before this one
        M = make().cuda()
        A, B = (x.expand(48, -1, -1) for x in top_directions(M, max(ks)))
        V = t.full((len(ks), len(questions), len(LINES)), -1, dtype=t.int8)
        for a in pbar(range(len(questions)), desc=name, file=sys.stdout, mininterval=30):
            h, mask = H[a].cuda().float(), masks[a].cuda()
            z, c = t.einsum("vij,rvj->rvi", M.expand(48, -1, -1), h), t.einsum("vkj,rvj->rvk", B, h)
            for b, k in enumerate(ks):
                zk = z - t.einsum("vik,rvk->rvi", A[..., :k], c[..., :k])
                top = (norm(zk.flatten(0, 1).to(t.bfloat16)) @ U.T).float().topk(10).indices  # the readout of utils.read: final norm, unembedding, top 10
                V[b, a] = votes(top, mask)
        out.update({f"{name}|{k}": V[b] for b, k in enumerate(ks)})
    return out

def contrast_sweep(sets):
    """{split: {"family|0c": [question, line] votes}}: every family with nothing removed, read by E5's contrast. A line's score for a token is its log-probability minus the line's mean log-probability over the other split's questions, and the 10 tokens are taken from the line's 50 most probable."""
    H, masks = {split: states(qs) for split, qs in sets.items()}, {split: [naming(q) for q in qs.values()] for split, qs in sets.items()}
    out = {split: {} for split in sets}
    for name, (make, _) in FAMILIES.items():
        M = None
        M = make().cuda().expand(48, -1, -1)
        lp = lambda h: (norm(t.einsum("vij,rvj->rvi", M, h.cuda().float()).flatten(0, 1).to(t.bfloat16)) @ U.T).float().log_softmax(-1)  # [line, vocab]
        mean = {split: sum(lp(h) for h in pbar(H[split], desc=f"{name} mean", file=sys.stdout, mininterval=30)) / len(H[split]) for split in sets}
        for split, other in (("dev", "holdout"), ("holdout", "dev")):
            V = t.full((len(H[split]), len(LINES)), -1, dtype=t.int8)
            for a, h in enumerate(H[split]):
                x = lp(h)
                top = x.topk(50).indices
                V[a] = votes(top.gather(1, (x - mean[other]).gather(1, top).topk(10).indices), masks[split][a].cuda())
            out[split][f"{name}|0c"] = V
    return out

def targets(questions):
    """(gold, w): each question's correct option index and its weight in the headline score."""
    strata = [stratum(q) for q in questions.values()]
    return np.array([q["options"].index(q["intermediate"]) for q in questions.values()]), np.array([WEIGHTS[s] / strata.count(s) if s else 0.0 for s in strata])

def passes(V, gold, cols):
    """Pass per question for the lines in cols: the correct option has strictly more votes than any other."""
    count = (V[:, cols, None] == np.arange(5)).sum(1)
    rows = np.arange(len(gold))
    gold_votes = count[rows, gold]
    count[rows, gold] = -1
    return gold_votes > count.max(1)

def search(V, gold, w, visit, max_lines=10):
    """search.py's hill climb on the headline score over sets of at most max_lines columns of V with distinct visits (visit[c] is column c's). Returns the columns."""
    score = lambda cols: float(w @ passes(V, gold, cols)) if cols else 0.0
    def moves(cols):
        for k in range(len(cols) + 1):
            rest = cols[:k] + cols[k + 1:]
            if k < len(cols):
                yield rest
            if len(rest) < max_lines:
                used = {visit[c] for c in rest}
                yield from (rest + [c] for c in range(V.shape[1]) if visit[c] not in used)
    cols, best = [], 0.0
    while True:
        cand = max(moves(cols), key=score)
        if score(cand) <= best:
            return sorted(cols, key=lambda c: visit[c])
        cols, best = cand, score(cand)

#%% read every variant on dev and holdout

run_sweep = True
if run_sweep:
    SETS = {split: load_set(split) for split in ("dev", "holdout")}
    t.save({split: sweep(qs) for split, qs in SETS.items()}, OUT)

run_contrast = True
if run_contrast:
    t.save(contrast_sweep({split: load_set(split) for split in ("dev", "holdout")}), OUT.replace(".pt", "_contrast.pt"))

#%% check the votes against the leaderboard's code: the searched lines of the per-visit J-lens and of the logit lens, on dev, pass the same questions as their score_lines runs

check = True
if check:
    dev, votes_dev = load_set("dev"), t.load(OUT)["dev"]
    gold, w = targets(dev)
    for family, run in [("per-visit|0", "dev_jlens-final-fw160_mean_search-mixed"), ("logit lens|0", "dev_search_mixed")]:
        cols = [LINES.index((int(v), rule)) for v, rule in (x.split("@") for x in json.load(open(f"runs/{run}/meta.json"))["pos"].split(", "))]
        real = {r["id"]: r["pass"] for r in map(json.loads, open(f"runs/{run}/results.jsonl"))}
        mine = passes(votes_dev[family].numpy(), gold, cols)
        print(f"{family}: headline {w @ mine:.3f}, {sum(bool(real[i]) != bool(p) for i, p in zip(dev, mine))} of {len(dev)} verdicts differ from runs/{run}")

#%% score every variant as a submission: at the starter's visits and the last token, and at its own best 10 lines, chosen on one split and scored on the other

analyse = True
if analyse:
    SETS = {split: load_set(split) for split in ("dev", "holdout")}
    SETS["both"] = {**SETS["dev"], **SETS["holdout"]}
    VOTES = {split: {name: V.numpy() for f in (OUT, OUT.replace(".pt", "_contrast.pt")) for name, V in t.load(f)[split].items()} for split in ("dev", "holdout")}
    TARGETS = {split: targets(SETS[split]) for split in ("dev", "holdout")}
    OTHER = {"dev": "holdout", "holdout": "dev"}
    POOLS = {"": [name for name in VOTES["dev"] if name.endswith("|0")], ", contrast": [name for name in VOTES["dev"] if name.endswith("|0c")]}  # every family with nothing removed, read plainly and with the contrast
    MIXED = [f"{kind} matrix per line{pool}" for pool in POOLS for kind in ("best", "any")]
    VISIT, LABEL = [v for v, _ in LINES], [f"{v}@{rule}" for v, rule in LINES]
    STARTER, BASE = [LINES.index((v, "last")) for v in STARTER_VISITS], "per-visit|0"
    line_rate = lambda split, name: ((VOTES[split][name] == TARGETS[split][0][:, None]) * TARGETS[split][1][:, None]).sum(0)  # per line: the weighted share of the split's questions on which the line votes for the correct option

    def columns(name, fit):
        """({split: [question, column] votes}, each column's visit, each column's label) for a variant. The two mixed variants choose matrices on the fit split."""
        pool = POOLS[name.partition("matrix per line")[2]] if name in MIXED else None
        if name.startswith("best"):  # each of the 192 lines read with the matrix that votes for the correct option most often on the fit split
            best = np.stack([line_rate(fit, n) for n in pool]).argmax(0)
            return {split: np.stack([VOTES[split][pool[f]][:, c] for c, f in enumerate(best)], 1) for split in TARGETS}, VISIT, [f"{l} {pool[f].split('|')[0]}" for l, f in zip(LABEL, best)]
        if name.startswith("any"):  # the search itself picks from every line of every matrix
            return {split: np.concatenate([VOTES[split][n] for n in pool], 1) for split in TARGETS}, VISIT * len(pool), [f"{l} {n.split('|')[0]}" for n in pool for l in LABEL]
        return {split: VOTES[split][name] for split in TARGETS}, VISIT, LABEL

    P, LINES_OF = {}, {}  # variant -> {scoring: {id: {"pass"}}}, the rows that compare_lenses takes; variant -> its best lines on dev
    for name in pbar([*VOTES["dev"], *MIXED], desc="search"):
        p = {}
        for fit in TARGETS:
            V, visit, label = columns(name, fit)
            cols = search(V[fit], *TARGETS[fit], visit)
            verdicts = lambda split, cols: dict(zip(SETS[split], ({"pass": bool(x)} for x in passes(V[split], TARGETS[split][0], cols))))
            p["search", fit, fit], p["search", fit, OTHER[fit]] = verdicts(fit, cols), verdicts(OTHER[fit], cols)
            if len(label) == len(LINES):
                p["starter", OTHER[fit]] = verdicts(OTHER[fit], STARTER)
            if fit == "dev":
                LINES_OF[name] = [label[c] for c in cols]
        P[name] = {"search dev": p["search", "dev", "dev"], "search holdout": p["search", "dev", "holdout"], "search cross": {**p["search", "dev", "holdout"], **p["search", "holdout", "dev"]}}
        if ("starter", "dev") in p:
            P[name]["starter both"] = {**p["starter", "dev"], **p["starter", "holdout"]}

    def against(ref, name):
        """Each scoring of a variant: its headline score, and its difference from the reference variant's with a 95% paired bootstrap interval."""
        cmps = {kind: compare_lenses(SETS["both" if kind.split()[1] in ("both", "cross") else kind.split()[1]], P[ref][kind], P[name][kind], n_boot=2000) for kind in P[name] if kind in P[ref]}
        return {kind: {"score": c["b"], "diff": c["diff"], "ci95": c["ci95"]} for kind, c in cmps.items()}
    saved = {
        "variants": {name: {"lines": LINES_OF[name], "vs base": against(BASE, name), "vs logit": against("logit lens|0", name), "strata": {kind: headline(SETS["both" if kind.split()[1] in ("both", "cross") else kind.split()[1]], rows)[1] for kind, rows in P[name].items()}, **({"vs k=0": against(name.split("|")[0] + "|0", name)} if "|" in name else {})} for name in pbar(P, desc="bootstrap")},
        "line rate": {name[:-2]: line_rate("dev", name).reshape(len(RULES), 48).max(0).tolist() for name in POOLS[""]},  # per visit, at the line's best position
    }
    json.dump(saved, open("runs/jlens_tricks.json", "w"))
    for name, r in saved["variants"].items():
        print(f"{name:22s} " + "   ".join(f"{kind} {x['score']:.3f} ({x['diff']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}])" for kind, x in r["vs base"].items()) + "   " + ", ".join(r["lines"]))

#%% the figure, figures/jlens_tricks.html

saved = json.load(open("runs/jlens_tricks.json"))
INK, INK2, GRID, PAGE = "#f0efec", "#a3a29c", "#2b2b29", "#0d0d0d"
PANELS = [("starter both", "#9b7fe6", "starter visits, last token<br>dev and holdout pooled"), ("search holdout", "#d95926", "own best 10 lines<br>chosen on dev, scored on holdout"), ("search cross", "#199e70", "own best 10 lines, cross-fit<br>chosen on one split, scored on the other, pooled")]
layout = dict(paper_bgcolor=PAGE, plot_bgcolor=PAGE, font=dict(color=INK, family="system-ui, sans-serif", size=12), hoverlabel=dict(bgcolor="#1a1a19", font_color=INK))

# 1: which matrix reads which visit
order = ["per-visit", "logit lens", "neighbours 1", "neighbours 2", "block mean", "pass mean", "raw mean 29-46", *(f"mean {a}-{b}" for a, b in BANDS), *(f"source {s}" for s in range(48))]
rate = np.array([saved["line rate"][name] for name in order])
grid = make_subplots(rows=1, cols=1)
grid.add_heatmap(z=rate, x=list(range(48)), y=order, colorscale=[[0, PAGE], [0.5, "#1f5fb0"], [1, "#b9dcff"]], zmin=0, zmax=float(rate.max()), xgap=1, ygap=1, colorbar=dict(title="share", thickness=12, len=0.5), hovertemplate="matrix: %{y}<br>read at visit %{x}<br>votes for the correct option on %{z:.1%} of dev<extra></extra>")
grid.update_yaxes(autorange="reversed", tickfont_size=10, dtick=1)
grid.update_xaxes(title="visit whose entering state is read", dtick=6, side="top")
grid.update_layout(**layout, height=1050, width=1100, margin=dict(t=60, l=130, r=20, b=20))

# 2: every variant as a submission, as its difference from the per-visit J-lens
families = ["per-visit", "logit lens", None, "pass mean", "block mean", "neighbours 1", "neighbours 2", "raw mean 29-46", *(f"mean {a}-{b}" for a, b in BANDS), "source 33", "source 36", "source 42"]  # None: the variants that choose a matrix per line
ticks, y = {}, 0
bars = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.015, subplot_titles=[title for _, _, title in PANELS])
rows = []
for family in families:
    ticks[y] = f"<b>{family or 'matrix chosen per line'}</b>"
    for name in ("best matrix per line", "any matrix per line", "best matrix per line, contrast", "any matrix per line, contrast") if not family else ():
        y += 1
        ticks[y] = name.replace("contrast", "mean log-prob subtracted")
        rows.append((y, name))
    if not family:
        y += 2
        continue
    for k in FAMILIES[family][1]:
        y += 1
        ticks[y] = "all directions kept" if k == 0 else f"top {k} removed"
        rows.append((y, f"{family}|{k}"))
    y += 1
    ticks[y] = "mean log-prob subtracted"
    rows.append((y, f"{family}|0c"))
    y += 2
title = lambda name: name.replace("|0c", ", mean log-prob subtracted").replace("|0", ", all directions kept").replace("|", ", top ") + " removed" * ("|" in name and "|0" not in name)
for col, (kind, color, _) in enumerate(PANELS, 1):
    here = [(yy, name) for yy, name in rows if kind in saved["variants"][name]["vs base"]]
    r = [saved["variants"][name]["vs base"][kind] for _, name in here]
    d, (lo, hi) = np.array([x["diff"] for x in r]), np.array([x["ci95"] for x in r]).T
    hover = [f"<b>{title(name)}</b><br>score {x['score']:.3f}, {x['diff']:+.3f} from the per-visit J-lens (95% interval {x['ci95'][0]:+.3f} to {x['ci95'][1]:+.3f})<br>lines: {' '.join(saved['variants'][name]['lines']) if kind != 'starter both' else 'starter visits @ last'}" for (_, name), x in zip(here, r)]
    bars.add_bar(orientation="h", y=[yy for yy, _ in here], x=d, width=0.8, marker_color=color, marker_line_width=0, error_x=dict(type="data", symmetric=False, array=hi - d, arrayminus=d - lo, color=INK, thickness=1, width=3), hovertext=hover, hoverinfo="text", showlegend=False, row=1, col=col)
    bars.add_scatter(y=[yy for yy, _ in here], x=np.where(d >= 0, hi, lo), text=[f" {x['score']:.3f} ({x['diff']:+.3f}) " for x in r], mode="text", textposition=["middle right" if v >= 0 else "middle left" for v in d], textfont=dict(size=10, color=INK), showlegend=False, hoverinfo="skip", row=1, col=col)
    bars.update_xaxes(range=[-0.2, 0.15], dtick=0.05, tickformat="+.2f", gridcolor=GRID, zerolinecolor=INK2, row=1, col=col)
bars.update_yaxes(tickvals=list(ticks), ticktext=list(ticks.values()), autorange=False, showgrid=False, tickfont_size=10.5, range=[y - 1, -1])
bars.update_layout(**layout, height=18 * y + 90, width=1500, margin=dict(t=60, l=150, r=20, b=30), bargap=0)

# 3: one matrix read at every visit, by the visit it was fit at
src = make_subplots(rows=1, cols=1)
for s, (kind, color, panel) in enumerate(PANELS):
    r = [saved["variants"][f"source {v}|0"]["vs base"][kind] for v in range(48)]
    d, (lo, hi) = np.array([x["diff"] for x in r]), np.array([x["ci95"] for x in r]).T
    src.add_bar(x=np.arange(48) + 0.28 * (s - 1), y=d, width=0.28, marker_color=color, marker_line_width=0, error_y=dict(type="data", symmetric=False, array=hi - d, arrayminus=d - lo, color=INK, thickness=1, width=2), name=panel.replace("<br>", ", "), hovertext=[f"matrix of visit {v}<br>{panel.replace('<br>', ', ')}<br>{x['score']:.3f}, {x['diff']:+.3f} from the per-visit J-lens" for v, x in enumerate(r)], hoverinfo="text")
src.update_xaxes(title="visit whose matrix reads every visit", tickvals=list(range(48)), tickfont_size=10, showgrid=False)
src.update_yaxes(title="score minus the per-visit J-lens", tickformat="+.2f", gridcolor=GRID, zerolinecolor=INK2)
src.update_layout(**layout, height=420, width=1500, margin=dict(t=30, l=60, r=20, b=40), legend=dict(orientation="h", y=1.08, x=0))

base = saved["variants"]["per-visit|0"]["vs base"]
page = f"""<!doctype html><meta charset="utf-8"><title>looplens: J-lens matrix tricks</title>
<style>body {{ background: {PAGE}; color: {INK}; font: 14px/1.5 system-ui, sans-serif; margin: 0 auto; max-width: 1500px; padding: 16px; }} h1 {{ font-size: 18px; margin: 0 0 6px; }} h2 {{ font-size: 15px; margin: 26px 0 4px; }} p {{ color: {INK2}; max-width: 1150px; margin: 0 0 8px; }} b {{ color: {INK}; }}</style>
<h1>Inference-time changes to the J-lens matrices (E9)</h1>
<p>jlens-final-fw160 has one matrix per visit, which maps the state entering that visit to the final state. Three changes that need no new fit are tried here: <b>one matrix read at every visit</b> ("source 36" is visit 36's matrix), a <b>mean of matrices</b> read at every visit ("mean 29-46") or a smoothed matrix per visit (neighbours, block, pass), and the matrix's <b>top singular directions removed</b>. Every score is the headline score of a whole submission under the free luna-table judge.</p>
<p>The reference is the per-visit J-lens with nothing removed: <b>{base['starter both']['score']:.3f}</b> at the starter's visits and the last token (dev and holdout pooled), and with its own best 10 lines <b>{base['search holdout']['score']:.3f} on holdout</b> (lines chosen on dev) and <b>{base['search cross']['score']:.3f} cross-fit</b> (lines chosen on each split and scored on the other, all {len(load_set("dev")) + len(load_set("holdout")):,} questions pooled). On dev itself those lines score {base['search dev']['score']:.3f}, which is optimistic. The "matrix chosen per line" rows choose a matrix for each line: "best matrix per line" reads each line with the matrix that votes for the correct option most often on the split the lines are chosen on, and "any matrix per line" lets the line search pick from every line of every matrix. "Mean log-prob subtracted" is E5's contrast: a line's 10 tokens are those of its 50 most probable with the highest log-probability minus the line's mean log-probability over the other split's questions. Whiskers are 95% paired bootstrap intervals of the difference from the reference.</p>
<h2>Every variant as a submission: score, and difference from the per-visit J-lens</h2>
{bars.to_html(full_html=False, include_plotlyjs="cdn")}
<h2>One matrix read at every visit, by the visit it was fit at</h2>
{src.to_html(full_html=False, include_plotlyjs=False)}
<h2>Which matrix reads which visit</h2>
<p>Each cell is one line: a matrix (row) reading the state entering a visit (column), at whichever of the four token positions is best for it. The value is the weighted share of dev questions on which that line alone votes for the correct option. For the "source" rows the diagonal is the per-visit J-lens.</p>
{grid.to_html(full_html=False, include_plotlyjs=False)}"""
open("figures/jlens_tricks.html", "w").write(page)

#%% the best matrix per line as a real submission through the leaderboard's evaluate, as search.score_lines scores a set of lines: the lines and matrices chosen on dev, scored on dev and on holdout

submit = True
if submit:
    judge_model = "luna-table"  # "gpt-6-luna" confirms it with the leaderboard's judge, for about $0.5
    chosen = [(int(line.split("@")[0]), line.split("@")[1].split(" ")[0], line.split(" ", 1)[1]) for line in json.load(open("runs/jlens_tricks.json"))["variants"]["best matrix per line"]["lines"]]  # (visit, token rule, matrix)
    M = t.stack([FAMILIES[m][0]().expand(48, -1, -1)[v] for v, _, m in chosen]).cuda()
    for split in ("dev", "holdout"):
        questions, name, subs = load_set(split), f"{split}_jlens-final-fw160_mean_linewise_search-mixed" + "_luna" * (judge_model != "luna-table"), []
        for i, q in pbar(questions.items(), desc=name):
            acts, pos = t.load(f"acts/local/{i}.pt"), rule_positions(q["model_input"])
            h = t.stack([acts[v, pos[rule]] for v, rule, _ in chosen]).cuda().float()
            top = (norm(t.einsum("lij,lj->li", M, h).to(t.bfloat16)) @ U.T).float().topk(10).indices.tolist()
            subs.append({"id": i, "readouts": [{"layer": v, "tokens": [VOCAB[j] for j in ids]} for (v, _, _), ids in zip(chosen, top)]})
        judge = TableJudge() if judge_model == "luna-table" else None
        card = ThreadPoolExecutor().submit(evaluate, subs, name=name, model=judge_model, judge=judge, questions=questions, out_dir=f"runs/{name}").result()  # evaluate starts its own event loop
        json.dump({"label": "jlens-final-fw160.mean.linewise/search-dev@mixed", "visits": [v for v, _, _ in chosen], "pos": ", ".join(f"{v}@{rule}" for v, rule, _ in chosen), "matrices": [m for _, _, m in chosen], "judge": card["run"]["judge_model"], "date": str(date.today())}, open(f"runs/{name}/meta.json", "w"))
        score, by = headline(questions, {r["id"]: r for r in map(json.loads, open(f"runs/{name}/results.jsonl"))})
        print(f"{name}: headline {score:.3f}  " + "  ".join(f"{k} {a}/{b}" for k, (a, b) in by.items()) + (f"  luna has never judged {judge.unknown(questions, subs):.1%} of its tokens" if judge else ""))
