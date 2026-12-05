#%% E73 stage 1 on Tav: the fits of e73_fit.py against jlens-final-fw160's first 32 prompts and the logit lens, at every source state.
#   hf download eekay/looplens-jlens --include "e73/*" --local-dir weights      the arms' chunk sums (weights/e73/<arm>/sums_<chunk>.safetensors)
#   python e73_score.py conv     two fits on disjoint 16-prompt chunks of each arm, per source: shared top-10 tokens and matrix error -> runs/e73/conv.pt
#   python e73_score.py read     each arm's line at each source for every question, voted with the luna table -> runs/e73/sweep.pt
# broad, cand and cand2 (E58's families) are read too, from the states entering the 48 visits (runs/sup/, acts/e45/), which have no source 18, 30 or 48.
# A source s is box_utils.run_visits's index: 0 the embedding, s the active block leaving visit s - 1, which is the state entering visit s (18 and 30 are the finished block-3 sums of passes 1 and 2, which enter no visit).
# An arm fit with p passes has sources 0 to 6 + 12 p, the same states as in the 3-pass model, and its target is the p-pass model's final state.
# Questions: clean (1,318) and arith2's `{e} = ` render (402), at the entry's position, states from runs/e24/<set>_sites.safetensors (all 145 sources). Two-hop and arithmetic questions are judged in their
# answer-in-options form (e61_opts.with_answer), so a line votes for the gold, for the final answer, for another option, or for nothing.
import sys

from safetensors import safe_open

from mechtools import *

from utils import tok, U, norm, TableJudge, data
from lens_eval import scoring
from e61_opts import with_answer

OUT = "runs/e73"
ARMS = {"plain-p3": ("weights/jlens-final-fw160", [0, 1]), "nxgorh-p3": ("weights/e73/nxgorh-p3-fw0-32", [0, 1]), "plain-p1": ("weights/e73/plain-p1-fw0-64", [0, 1, 2, 3]), "plain-p2": ("weights/e73/plain-p2-fw0-32", [0, 1]), "nxgorh-p2": ("weights/e73/nxgorh-p2-fw0-48", [0, 1, 2])}
SOURCES = {arm: range(7 + 12 * int(arm[-1])) if arm[-1] != "3" else range(49) for arm in ARMS}
FAM = json.load(open("runs/e70/unknown.json"))["family"]  # E58's families of clean's questions
if sys.argv[2:]: ARMS = {arm: ARMS[arm] for arm in sys.argv[2:]}  # only these arms

def J(arm, s, chunks=None):
    """[d, d] on the GPU: the arm's mean Jacobian at source s over these chunks (default: all of the arm's)."""
    folder, every = ARMS[arm]
    total, n = 0, 0
    for c in chunks or every:
        with safe_open(f"{folder}/sums_{c:03d}.safetensors", "pt") as f:
            row = f.get_tensor("idx").tolist().index(s) if "idx" in f.keys() else s
            total, n = total + f.get_slice("J_mean")[row], n + (f.get_tensor("count")[row].item() if "count" in f.keys() else 16)
    return (total / n).cuda()

def states(s):
    """({id: question}, [n, 49, d] bf16, the sources that are there): the set's questions and their source states at the entry's position.
    clean and arith2 have every source (runs/e24/). The other sets have the states entering the 48 visits, which leaves out sources 18, 30 and 48."""
    qs = data.read_questions(f"data/{s}.jsonl")
    if s in ("clean", "arith2"):
        with safe_open(f"runs/e24/{s}_sites.safetensors", "pt") as f:
            ids, srcs = json.loads(f.metadata()["ids"]), json.loads(f.metadata()["srcs"])
            assert srcs[:49] == list(range(49)), srcs[:49]
            H = f.get_slice("cstates")[:, :49]
        keep = [k for k, i in enumerate(ids) if s == "clean" or i.startswith("arith2-eq")]
        return {ids[k]: qs[ids[k]] for k in keep}, H[keep], range(49)
    qs = {i: q for i, q in qs.items() if q["family"] != "conj"}
    if s == "cand2": H = t.stack([t.load(f"acts/e45/{i}.pt", mmap=True)[:, -1] for i in qs])
    else:
        with safe_open(f"runs/sup/{s}_states.safetensors", "pt") as f:
            ids = json.loads(f.metadata()["ids"])
            H = f.get_tensor("cstates")[[ids.index(i) for i in qs]]
    return qs, t.cat([H, H[:, :1]], 1), [u for u in range(48) if u not in (18, 30)]

def top10(M, H):
    """[n, 10] token ids of unembed(norm(M h)); with M None the logit lens."""
    read = lambda h: (norm((h.float() if M is None else h.float() @ M.T).bfloat16()) @ U.T).topk(10).indices
    return t.cat([read(H[k:k + 256].cuda()) for k in range(0, len(H), 256)])

if sys.argv[1] == "conv":
    H = states("clean")[1][::6]
    out = {}
    with t.inference_mode():
        for arm in ARMS:
            tokens, matrix = [], []
            for s in pbar(SOURCES[arm], desc=arm):
                a, b = J(arm, s, [0]), J(arm, s, [1])
                ta, tb = top10(a, H[:, s]), top10(b, H[:, s])
                tokens.append((ta[:, :, None] == tb[:, None, :]).any(-1).float().mean().item())
                matrix.append(((a - b).norm() / 2**0.5 / (0.5 * (a + b)).norm()).item())  # the two fits' errors are independent, so their difference is sqrt 2 times one fit's error
            out[arm] = {"tokens": tokens, "matrix": matrix}
            print(f"{cyan}{arm}: shared top-10 tokens by source {' '.join(f'{x:.2f}' for x in tokens)}{endc}", flush=True)
    t.save(out, f"{OUT}/conv.pt")

if sys.argv[1] == "read":
    judge, vocab = TableJudge(), tok.batch_decode([[i] for i in range(len(U))])
    n = scoring._norm
    def vote(tokens, options):
        """The index of the option that the line votes for (the one named at the best rank, if it is alone there), or -1."""
        ranks = {o: min((r for r, x in enumerate(tokens) if x == opt or (x, opt) in judge.table), default=99) for o, opt in enumerate(options)}
        best = min(ranks.values())
        return [o for o, r in ranks.items() if r == best][0] if best < 99 and sum(r == best for r in ranks.values()) == 1 else -1
    out = {"ids": [], "family": [], "votes": {arm: [] for arm in [*ARMS, "logit"]}}  # votes[arm]: [n, 49] with 1 gold, 2 final answer, 3 another option, 0 nothing, -1 no line
    seen = {arm: [0, 0] for arm in out["votes"]}
    for s in ("clean", "arith2", "broad", "cand", "cand2"):
        qs, H, there = states(s)
        rows = [with_answer(q) or q for q in qs.values()]
        opts = [[n(o) for o in q["options"]] for q in rows]
        gold = [o.index(n(q["intermediate"])) for o, q in zip(opts, rows)]
        answer = [o.index(n(q["answer"])) if "swapped_out" in q else -2 for o, q in zip(opts, rows)]
        out["ids"] += list(qs)
        out["family"] += ["arith2-eq" if s == "arith2" else FAM.get(i) or "c-hop-own" for i in qs]
        for arm in out["votes"]:
            V = t.full((len(qs), 49), -1)
            with t.inference_mode():
                for src in pbar([x for x in SOURCES.get(arm, range(49)) if x in there], desc=f"{s} {arm}"):
                    for k, row in enumerate(top10(None if arm == "logit" else J(arm, src), H[:, src]).tolist()):
                        tokens = [n(vocab[j].replace("\n", "\\n")) for j in row]
                        v = vote(tokens, opts[k])
                        V[k, src] = 0 if v < 0 else 1 if v == gold[k] else 2 if v == answer[k] else 3
                        seen[arm][0] += sum(all(x in judge.seen[o] for o in opts[k]) for x in tokens)
                        seen[arm][1] += 10
            out["votes"][arm].append(V)
    out["votes"] = {arm: t.cat(v) for arm, v in out["votes"].items()}
    out["unknown"] = {arm: 1 - a / b for arm, (a, b) in seen.items()}
    t.save(out, f"{OUT}/sweep.pt")
    print(f"{cyan}never judged by luna: " + ", ".join(f"{arm} {x:.1%}" for arm, x in out["unknown"].items()) + endc)
    fams = list(dict.fromkeys(out["family"]))
    for f in fams:
        m = t.tensor([x == f for x in out["family"]])
        print(f"\n{f} ({m.sum().item()}): share of questions whose line votes for the gold" + (" / for the final answer" if f in ("c-hop", "c-hop-own", "arith2-eq") else "") + ", by source")
        for arm, V in out["votes"].items():
            srcs = [s for s in range(49) if (V[:, s] >= 0).any()]
            print(f"  {arm:10s} " + " ".join(f"{(V[m, s] == 1).float().mean().item():.2f}" + (f"/{(V[m, s] == 2).float().mean().item():.2f}" if f in ("c-hop", "c-hop-own", "arith2-eq") else "") for s in srcs))

LINES = {  # lens -> [(arm, source)], fixed before any gpt-6-luna call. "exit" lenses read each state with the fit of the fewest passes that holds it.
    "logit": [("logit", s) for s in (6, 9, 12, 22, 24, 33, 36, 43, 44, 45)],
    "plain-p3": [("plain-p3", s) for s in (6, 9, 12, 22, 24, 33, 36, 43, 44, 45)],
    "nxgorh-p3": [("nxgorh-p3", s) for s in (6, 9, 12, 22, 24, 33, 36, 43, 44, 45)],
    "plain-exit": [("plain-p1", s) for s in (3, 6, 9, 12, 17)] + [("plain-p2", s) for s in (20, 22, 24, 29)],
    "nxgorh-exit": [("nxgorh-p2", s) for s in (3, 6, 12, 20, 22, 24, 29)],
}
LUNA_FAMS = ("c-typo", "c-hop", "c-hop-own", "c-multi", "mlt", "typoh", "mlh")
if sys.argv[1] == "lines":  # the top 10 of every line of LINES on the families of LUNA_FAMS -> runs/e73/lines.json, for e73_luna.py
    vocab = tok.batch_decode([[i] for i in range(len(U))])
    out = {"questions": {}, "family": {}, "tokens": {lens: {} for lens in LINES}}
    with t.inference_mode():
        for s in ("clean", "cand"):
            qs, H, there = states(s)
            keep = [k for k, i in enumerate(qs) if (FAM.get(i) or "c-hop-own") in LUNA_FAMS]
            ids, H = [list(qs)[k] for k in keep], H[keep]
            out["questions"] |= {i: with_answer(qs[i]) or qs[i] for i in ids}
            out["family"] |= {i: FAM.get(i) or "c-hop-own" for i in ids}
            for lens, lines in LINES.items():
                for arm, src in lines:
                    for i, row in zip(ids, top10(None if arm == "logit" else J(arm, src), H[:, src]).tolist()):
                        out["tokens"][lens].setdefault(i, {})[src] = [vocab[j] for j in row]
    json.dump(out, open(f"{OUT}/lines.json", "w"), ensure_ascii=False)
    print({lens: len(v) for lens, v in out["tokens"].items()})
