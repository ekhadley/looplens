#%% E92, Tav side: stored-state readers trained on some kinds of hidden step and scored on kinds left out of training (data/e92.jsonl, states from e92_box.py states).
#   python e92_train.py arms       every arm of ARMS below -> runs/e92/arms/<arm>.pt ({"votes": [n, len(VISITS)] option voted per line, -1 none}), skipping arms already there
#   python e92_train.py report     per arm: the per-line gold rate and lineup pass rates on the held-out kinds (and on the training kinds' val items) -> runs/e92/report.json
# A reader is a sup lens on the logit base at each visit of VISITS: logits = unembed(alpha * norm(h) + B A rms(h) + b), A [rank, d], B [d, rank], as box_sup.py trains, with its
# loss (cross-entropy of the gold's tokens plus lam times the cross-entropy over the five options) and each visit's epoch chosen on the val items of the kinds it is trained on.
# Read at the entries' position (a chat prompt's appended <|content_text|>, plain text's last token). A line votes for the option named by the first of its top 10 tokens that
# names one (string match on the options' tokens, as box_sup.py's selection does); a question passes a lineup when the gold has strictly the most votes.
# Arms: logit (no training); gen (sup-logit-tr21522-r256oa, the general lens of every entry since v2, trained on trainset2.py's kinds); one<k>-<seed> (a reader trained on k of
# the training kinds drawn with the seed); gated (a reader per training kind, chosen per question by a linear gate on the state entering visit 44 that names the training kind).
import random
import sys

import torch as t
from safetensors import safe_open
from safetensors.torch import load_file
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopRMSNorm

from mechtools import *

from e92_data import HELD, KINDS

STAGE = sys.argv[1]
OUT = "runs/e92/arms"
os.makedirs(OUT, exist_ok=True)
VISITS = [24, 30, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46]
TRAIN_KINDS = [k for k in KINDS if k not in HELD]
LINEUPS = {"34-40": [34, 35, 36, 37, 38, 39, 40], "42-46": [42, 43, 44, 45, 46], "34-38,44": [34, 35, 36, 38, 44], "33-40,43-45": [33, 34, 35, 36, 37, 38, 39, 40, 43, 44, 45],
           "38-40": [38, 39, 40], "44": [44]}

rows = [json.loads(l) for l in open("data/e92.jsonl")]
targets = json.load(open("data/e92_targets.json"))
with safe_open("runs/e92/states.safetensors", "pt") as f:
    order = {i: k for k, i in enumerate(json.loads(f.metadata()["ids"]))}
    X = f.get_tensor("states")[:, VISITS]  # [n, V, d] bf16, on the CPU
assert [order[q["id"]] for q in rows] == list(range(len(rows))), "states and rows are in different orders"
kind = [q["groups"]["kind"] for q in rows]
split = [q["split"] for q in rows]
n_opt = max(len(o) for q in rows for o in targets[q["id"]]["options"])
n_gold = max(len(targets[q["id"]]["gold"]) for q in rows)
G = t.tensor([targets[q["id"]]["gold"] + [-1] * (n_gold - len(targets[q["id"]]["gold"])) for q in rows], device="cuda")
O = t.tensor([[o + [-1] * (n_opt - len(o)) for o in targets[q["id"]]["options"]] for q in rows], device="cuda")
g = t.tensor([targets[q["id"]]["gold_index"] for q in rows], device="cuda")
W = load_file("weights/unembed.safetensors", device="cuda")
U = W["model.llm.unembed.weight"][:200058].to(t.bfloat16)
norm = Inkling2LoopRMSNorm(U.shape[1]).cuda()
norm.weight.data = W["model.llm.norm.weight"].to(t.bfloat16)
nV, d = len(VISITS), U.shape[1]

def logits(P, H):
    """[b, V, vocab] for states H [b, V, d]. P None gives the logit lens."""
    H = H.cuda().float()
    base = norm(H.bfloat16()).float()
    if P is None: return base.bfloat16() @ U.T
    rms = H * H.pow(2).mean(-1, keepdim=True).rsqrt()
    return (P["alpha"][:, None] * base + t.einsum("vdr,bvr->bvd", P["B"], t.einsum("vre,bve->bvr", P["A"], rms)) + P["b"]).bfloat16() @ U.T

def pick(L, idx):
    flat = idx.reshape(len(idx), -1)
    got = L.gather(-1, flat.clamp(min=0)[:, None].expand(-1, L.shape[1], -1)).float()
    return got.masked_fill(flat[:, None] < 0, -float("inf")).reshape(*L.shape[:2], *idx.shape[1:])

def votes_of(P, idx):
    """[len(idx), V]: the option each line votes for (-1: none)."""
    out = []
    with t.no_grad():
        for k in range(0, len(idx), 64):
            j = idx[k:k + 64]
            top = logits(P, X[j]).topk(10).indices  # [b, V, 10]
            is_opt = (top[:, :, :, None, None] == O[j][:, None, None]).any(-1)  # [b, V, 10, 5]
            first = is_opt.any(-1).float().argmax(-1)
            out.append(t.where(is_opt.any(-1).any(-1), is_opt.float().argmax(-1).gather(-1, first[..., None])[..., 0], -1))
    return t.cat(out)

def train(kinds, rank=16, epochs=8, lr=1e-3, lam=1.0, batch=32, seed=0):
    """A reader trained on the train items of kinds, each visit's epoch chosen on their val items by the line's gold rate (mean over kinds)."""
    t.manual_seed(seed)
    tr = [k for k in range(len(rows)) if kind[k] in kinds and split[k] == "train"]
    va = [k for k in range(len(rows)) if kind[k] in kinds and split[k] == "val"]
    vk = t.tensor([kinds.index(kind[k]) for k in va], device="cuda")
    score = lambda P: t.stack([(votes_of(P, va) == g[va][:, None])[vk == c].float().mean(0) for c in range(len(kinds)) if (vk == c).any()]).mean(0)  # [V]
    P = {"A": t.randn(nV, rank, d, device="cuda") / d ** 0.5, "B": t.zeros(nV, d, rank, device="cuda"), "b": t.zeros(nV, d, device="cuda"), "alpha": t.ones(nV, device="cuda")}
    opt = t.optim.AdamW([p.requires_grad_(True) for p in P.values()], lr=lr, weight_decay=0.0)
    best, keep = score(None), {k: v.detach().clone() for k, v in P.items()}
    for epoch in range(epochs):
        perm = t.tensor(tr)[t.randperm(len(tr))]
        for j in perm.split(batch):
            L = logits(P, X[j])
            per = L.float().logsumexp(-1) - pick(L, G[j]).logsumexp(-1)
            os_ = pick(L, O[j]).logsumexp(-1)
            per = per + lam * (os_.logsumexp(-1) - os_.gather(-1, g[j, None, None].expand(-1, nV, 1))[..., 0])
            opt.zero_grad(); per.mean().backward(); opt.step()
        s = score(P)
        better = s > best
        for k in P: keep[k][better] = P[k].detach()[better]
        best = t.where(better, s, best)
    print(f"{gray}  trained on {len(tr)} items of {len(kinds)} kinds; val line gold rate {best.mean():.3f}{endc}", flush=True)
    return keep

def gate(kinds, visit=44, epochs=30):
    """A linear gate on rms(h) at visit that names which of kinds a question is, trained on their train items. Returns a function idx -> [len(idx)] kind index."""
    v = VISITS.index(visit)
    tr = [k for k in range(len(rows)) if kind[k] in kinds and split[k] == "train"]
    Z = lambda idx: (lambda H: H * H.pow(2).mean(-1, keepdim=True).rsqrt())(X[idx, v].cuda().float())
    y = t.tensor([kinds.index(kind[k]) for k in tr], device="cuda")
    Wg, c = t.zeros(len(kinds), d, device="cuda", requires_grad=True), t.zeros(len(kinds), device="cuda", requires_grad=True)
    opt = t.optim.Adam([Wg, c], lr=1e-3)
    Ztr = Z(tr)
    for _ in range(epochs):
        for j in t.randperm(len(tr), device="cuda").split(256):
            loss = t.nn.functional.cross_entropy(Ztr[j] @ Wg.T + c, y[j]); opt.zero_grad(); loss.backward(); opt.step()
    return lambda idx: (Z(idx) @ Wg.T + c).argmax(-1)

ALL = list(range(len(rows)))
ARMS = {"logit": None, "gen": "gen"} | {f"one{k}-{s}": (k, s) for k in (1, 2, 4, 8) for s in range(3)} | {"one15-0": (15, 0), "one15r64-0": (15, 0, 64)} | {"gated": "gated"}

if STAGE == "arms":
    for name, spec in ARMS.items():
        if os.path.exists(f"{OUT}/{name}.pt"): continue
        print(f"{cyan}{name}{endc}", flush=True)
        info = {}
        if spec is None:
            votes = votes_of(None, ALL)
        elif spec == "gen":
            Wgen = load_file("weights/e92/sup-logit-tr21522-r256oa/all_visits.safetensors", device="cuda")
            votes = votes_of({k: Wgen[k][VISITS].float() for k in ("A", "B", "b", "alpha")}, ALL)
        elif spec == "gated":  # the per-kind readers are the one1 arms' training, redone here per kind with seed 0
            readers = [train([k]) for k in TRAIN_KINDS]
            route = gate(TRAIN_KINDS)(ALL)
            votes = t.full((len(rows), nV), -1, device="cuda")
            for c, P in enumerate(readers):
                idx = (route == c).nonzero()[:, 0].tolist()
                if idx: votes[idx] = votes_of(P, idx)
            info = {"route": [TRAIN_KINDS[c] for c in route.tolist()]}
        else:
            k, s = spec[:2]
            kinds = sorted(random.Random(f"e92-draw-{k}-{s}").sample(TRAIN_KINDS, k))
            votes = votes_of(train(kinds, rank=spec[2] if len(spec) > 2 else 16, seed=s), ALL)
            info = {"kinds": kinds}
        t.save({"votes": votes.cpu(), **info}, f"{OUT}/{name}.pt")

if STAGE == "report":
    gc = g.cpu()
    def rates(votes, sel):
        """{kind: (per-line gold rate [V], {lineup: pass rate})} over the rows in sel."""
        out = {}
        for kd in sorted({kind[k] for k in sel}):
            idx = [k for k in sel if kind[k] == kd]
            v, gg = votes[idx], gc[idx]
            line = (v == gg[:, None]).float().mean(0)
            lu = {}
            for name, vs in LINEUPS.items():
                c = (v[:, [VISITS.index(x) for x in vs], None] == t.arange(5)).sum(1)
                lu[name] = float((c.gather(1, gg[:, None])[:, 0] > c.scatter(1, gg[:, None], -1).max(1).values).float().mean())
            out[kd] = (line, lu)
        return out
    test = [k for k in ALL if split[k] == "test"]
    report = {}
    print(f"{'arm':12s} " + " ".join(f"{n:>11s}" for n in LINEUPS) + "   best line (visit: gold rate), mean over the 7 held-out kinds")
    for name in ARMS:
        if not os.path.exists(f"{OUT}/{name}.pt"): continue
        a = t.load(f"{OUT}/{name}.pt")
        r = rates(a["votes"], test)
        line = t.stack([x[0] for x in r.values()]).mean(0)
        lu = {n: float(np.mean([x[1][n] for x in r.values()])) for n in LINEUPS}
        report[name] = {"kinds": a.get("kinds"), "line": dict(zip(VISITS, line.tolist())), "lineups": lu, "per_kind": {kd: x[1] for kd, x in r.items()}}
        bv = int(line.argmax())
        print(f"{name:12s} " + " ".join(f"{lu[n]:11.3f}" for n in LINEUPS) + f"   {VISITS[bv]}: {line[bv]:.3f}")
    json.dump(report, open("runs/e92/report.json", "w"), indent=1)
