#%% E98, Tav side: stored-state lines on the delayed-plan bank and the rhyme families, untrained and trained (states from e98_box.py states, in runs/e98/).
#   python e98_train.py base             the logit lens and gen (sup-logit-tr21522-r256oa, the general lens of every entry since v2) at all 48 visits
#   python e98_train.py train <arm>      a sup lens trained on the E98 training kinds' train rows (ARMS below), each visit's epoch chosen on their sel rows by the line's
#                                        gold-vote rate (mean over kinds)
# Each writes runs/e98/lines/<set>_<lens>_tokens.json ({id: {visit: top 10}}) for the sets e98 and e98_rhyme, the form e98_box_restart.py read writes.
# A sup lens is box_sup.py's form on the logit base: logits = unembed(alpha * norm(h) + B A rms(h) + b), with its loss (the gold's tokens' cross-entropy plus lam times the
# cross-entropy over the five options' tokens).
import sys

import torch as t
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopRMSNorm

from mechtools import *

STAGE = sys.argv[1]
OUT = "runs/e98/lines"
os.makedirs(OUT, exist_ok=True)
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
W = load_file("weights/unembed.safetensors", device="cuda")
U = W["model.llm.unembed.weight"][:200058].to(t.bfloat16)
norm = Inkling2LoopRMSNorm(U.shape[1]).cuda()
norm.weight.data = W["model.llm.norm.weight"].to(t.bfloat16)
d = U.shape[1]
# arm: (training file stems, rank, init from gen, lr, epochs)
ARMS = {"sup98-r16": (["e98"], 16, False, 1e-3, 8), "sup98g": (["e98"], 256, True, 2e-4, 6), "sup98e93-r16": (["e98", "e93tr"], 16, False, 1e-3, 8)}

def states(s: str) -> tuple[list[str], t.Tensor]:
    with safe_open(f"runs/e98/{s}_states.safetensors", "pt") as f:
        return json.loads(f.metadata()["ids"]), f.get_tensor("states")  # [n, 48, d] bf16 on the CPU

def logits(P, H):
    """[b, V, vocab] for states H [b, V, d] (P's visits in the same order). P None gives the logit lens."""
    H = H.cuda().float()
    base = norm(H.bfloat16()).float()
    if P is None: return base.bfloat16() @ U.T
    rms = H * H.pow(2).mean(-1, keepdim=True).rsqrt()
    return (P["alpha"][:, None] * base + t.einsum("vdr,bvr->bvd", P["B"], t.einsum("vre,bve->bvr", P["A"], rms)) + P["b"]).bfloat16() @ U.T

def write_tokens(P, name: str):
    for s in ("e98", "e98_rhyme"):
        ids, X = states(s)
        out = {}
        with t.no_grad():
            for k in range(0, len(ids), 16):
                top = logits(P, X[k:k + 16]).topk(10).indices.tolist()
                for j, i in enumerate(ids[k:k + 16]): out[i] = {v: [tok.decode([x]) for x in top[j][v]] for v in range(48)}
        json.dump(out, open(f"{OUT}/{s}_{name}_tokens.json", "w"), ensure_ascii=False)
        print(f"{green}{s}_{name}: {len(out)} questions{endc}", flush=True)

def pick(L, idx):
    flat = idx.reshape(len(idx), -1)
    got = L.gather(-1, flat.clamp(min=0)[:, None].expand(-1, L.shape[1], -1)).float()
    return got.masked_fill(flat[:, None] < 0, -float("inf")).reshape(*L.shape[:2], *idx.shape[1:])

if STAGE == "base":
    write_tokens(None, "logit")
    Wg = load_file("weights/e92/sup-logit-tr21522-r256oa/all_visits.safetensors", device="cuda")
    write_tokens({k: Wg[k].float() for k in ("A", "B", "b", "alpha")}, "gen")

if STAGE == "train":
    arm = sys.argv[2]
    stems, rank, warm, lr, epochs = ARMS[arm]
    rows, X = [], []
    for s in stems:
        qs = {q["id"]: q for q in map(json.loads, open(f"data/{s}.jsonl"))}
        ids, S = states(s)
        keep = [k for k, i in enumerate(ids) if qs[i]["split"] in ("train", "sel")]
        rows += [qs[ids[k]] for k in keep]
        X.append(S[keep])
    X = t.cat(X)
    targets = json.load(open("data/e98_targets.json")) | (json.load(open("data/e93rs_targets.json")) if "e93tr" in stems else {})
    kind = [q["groups"]["kind"] for q in rows]
    kinds = sorted(set(kind))
    tr = [k for k, q in enumerate(rows) if q["split"] == "train"]
    va = [k for k, q in enumerate(rows) if q["split"] == "sel"]
    print(f"{cyan}{arm}: train {len(tr)}, sel {len(va)}, kinds {dict(Counter(kind))}{endc}", flush=True)
    n_opt = max(len(o) for q in rows for o in targets[q["id"]]["options"])
    n_gold = max(len(targets[q["id"]]["gold"]) for q in rows)
    G = t.tensor([targets[q["id"]]["gold"] + [-1] * (n_gold - len(targets[q["id"]]["gold"])) for q in rows], device="cuda")
    O = t.tensor([[o + [-1] * (n_opt - len(o)) for o in targets[q["id"]]["options"]] for q in rows], device="cuda")
    g = t.tensor([targets[q["id"]]["gold_index"] for q in rows], device="cuda")
    vk = t.tensor([kinds.index(kind[k]) for k in va], device="cuda")

    def votes_of(P, idx):
        out = []
        with t.no_grad():
            for k in range(0, len(idx), 16):
                j = idx[k:k + 16]
                top = logits(P, X[j]).topk(10).indices
                is_opt = (top[:, :, :, None, None] == O[j][:, None, None]).any(-1)
                first = is_opt.any(-1).float().argmax(-1)
                out.append(t.where(is_opt.any(-1).any(-1), is_opt.float().argmax(-1).gather(-1, first[..., None])[..., 0], -1))
        return t.cat(out)
    score = lambda P: t.stack([(votes_of(P, va) == g[va][:, None])[vk == c].float().mean(0) for c in range(len(kinds)) if (vk == c).any()]).mean(0)  # [48]

    t.manual_seed(0)
    if warm:
        Wg = load_file("weights/e92/sup-logit-tr21522-r256oa/all_visits.safetensors", device="cuda")
        P = {k: Wg[k].float().clone() for k in ("A", "B", "b", "alpha")}
    else:
        P = {"A": t.randn(48, rank, d, device="cuda") / d ** 0.5, "B": t.zeros(48, d, rank, device="cuda"), "b": t.zeros(48, d, device="cuda"), "alpha": t.ones(48, device="cuda")}
    opt = t.optim.AdamW([p.requires_grad_(True) for p in P.values()], lr=lr, weight_decay=0.0)
    best, keep = score(P), {k: v.detach().clone() for k, v in P.items()}
    print(f"epoch 0: sel gold-vote rate per visit {np.round(best.tolist(), 2).tolist()}", flush=True)
    for epoch in range(1, epochs + 1):
        perm = t.tensor(tr)[t.randperm(len(tr))]
        for j in perm.split(16):
            L = logits(P, X[j])
            per = L.float().logsumexp(-1) - pick(L, G[j]).logsumexp(-1)
            o = pick(L, O[j]).logsumexp(-1)
            per = per + (o.logsumexp(-1) - o.gather(-1, g[j, None, None].expand(-1, 48, 1))[..., 0])
            opt.zero_grad(); per.mean().backward(); opt.step()
        s = score(P)
        better = s > best
        for k in P: keep[k][better] = P[k].detach()[better]
        best = t.where(better, s, best)
        print(f"epoch {epoch}: loss {float(per.mean()):.3f}; sel per visit {np.round(s.tolist(), 2).tolist()}", flush=True)
    print(f"{green}{arm}: kept sel gold-vote rate per visit {np.round(best.tolist(), 2).tolist()}{endc}", flush=True)
    save_file({k: v.contiguous() for k, v in keep.items()}, f"runs/e98/{arm}.safetensors")
    write_tokens(keep, arm)
