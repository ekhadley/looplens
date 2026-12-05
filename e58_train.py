#%% E58: train the later-token reader on FineWeb states (e58_data.py). python e58_train.py <variant> [key=value ...]
# The form is the sup lens's, on the logit lens: logits = unembed(alpha * norm(h) + B A rms(h) + b), A [256, d], B [d, 256], b [d] per visit, B and b from zero and alpha from one.
# Variants, by target at read position p of a FineWeb document (ids[0..127]):
#   new   the content tokens at p+2 to p+12 that do not occur in ids[0..p]          (the main reader, sup-logit-fwlater5632-r256.new)
#   all   the content tokens at p+2 to p+12                                         (repeats of the context allowed)
#   next  the token at p+1, whatever it is                                          (control: a tuned-lens-like reader trained on the same states)
#   emb   as new, but read from source 0, the token embedding at p                  (control: what the current token alone predicts)
# A content token is a word-initial token (it starts with a space, or follows a token that ends in whitespace) whose text without the space is alphabetic, at
# least 3 characters, and not among the 200 most frequent token ids of the downloaded shards. Positions past 115 (fewer than 12 later tokens) are dropped, and so are
# positions with no target. The loss is the mean over the target set of -log p(token) (a uniform multi-label cross-entropy, no weight by distance).
# Held out: the last 512 documents of shard 5, whole documents. Each visit keeps the epoch with the lowest held-out loss.
import sys
from glob import glob

from safetensors import safe_open
from safetensors.torch import load_file, save_file

from mechtools import *

from utils import tok, U, norm

VARIANT = sys.argv[1]
cfg = dict(rank=256, lr=1e-3, epochs=6, batch=64, n_stop=200, lo=2, hi=12, seed=0, shards=6, visits="", name="")  # shards=12 adds runs/e58/data2 (shards 6-11); visits="36,44" trains a subset; name: the output file, default the variant
cfg.update({k: type(cfg[k])(v) for k, v in (a.split("=") for a in sys.argv[2:])})
t.manual_seed(cfg["seed"])
SRC = [0, 24, 36, 40, 41, 42, 43, 44, 45, 46, 47]
VISITS = [0] if VARIANT == "emb" else [int(v) for v in cfg["visits"].split(",")] if cfg["visits"] else SRC[1:]
OUT = "runs/e58"

paths = (sorted(glob(f"{OUT}/data/shard_*.safetensors")) + sorted(glob(f"{OUT}/data2/shard_*.safetensors")))[:cfg["shards"]]
assert len(paths) == cfg["shards"] and paths[5].endswith("shard_005.safetensors"), paths
ids_all = t.cat([safe_open(p, "pt").get_tensor("ids") for p in paths[:6]])  # the stop list is always that of the first 6 shards
freq = t.bincount(ids_all.flatten(), minlength=len(U))
stop = set(freq.topk(cfg["n_stop"]).indices.tolist())
text = tok.batch_decode([[i] for i in range(len(U))])
content = [x.lstrip(" ").isalpha() and len(x.lstrip(" ")) >= 3 and i not in stop for i, x in enumerate(text)]
starts_space = [x.startswith(" ") and len(x) > 1 for x in text]
ends_space = [len(x) > 0 and x[-1].isspace() for x in text]

def targets(ids, p):
    """Target ids for a read at position p of one document (ids a list)."""
    if VARIANT == "next": return [ids[p + 1]]
    seen, out = set(ids[:p + 1]), []
    for k in range(p + cfg["lo"], p + cfg["hi"] + 1):
        j = ids[k]
        if content[j] and (starts_space[j] or ends_space[ids[k - 1]]) and (VARIANT == "all" or j not in seen) and j not in out: out.append(j)
    return out

X, T, is_val = [], [], []
cols = [SRC.index(v) for v in VISITS]
for si, path in enumerate(paths):
    s = load_file(path)
    dk = []
    for d, ids in enumerate(s["ids"].tolist()):
        for k, p in enumerate(s["pos"][d].tolist()):
            tg = targets(ids, p) if p + cfg["hi"] <= 127 else []
            if tg:
                dk.append((d, k))
                T.append(tg)
                is_val.append(si == 5 and d >= 512)
    dd, kk = t.tensor(dk).T
    X.append(s["sources"][dd, kk][:, cols])
    del s
X = t.cat(X)  # [n, V, d] bf16 on the CPU
width = max(map(len, T))
T = t.tensor([x + [-1] * (width - len(x)) for x in T])
is_val = t.tensor(is_val)
tr, va = (~is_val).nonzero()[:, 0], is_val.nonzero()[:, 0]
print(f"{VARIANT}: {len(tr)} train positions, {len(va)} held out, mean targets {(T >= 0).sum(1).float().mean():.2f}, visits {VISITS}", flush=True)

V, d, r = len(VISITS), U.shape[1], cfg["rank"]
P = {"A": t.randn(V, r, d, device="cuda") / d ** 0.5, "B": t.zeros(V, d, r, device="cuda"), "b": t.zeros(V, d, device="cuda"), "alpha": t.ones(V, device="cuda")}
opt = t.optim.AdamW([p.requires_grad_(True) for p in P.values()], lr=cfg["lr"], weight_decay=0.0)

def logits(P, H):
    """[b, V, vocab] for H [b, V, d]. P None gives the logit lens."""
    H = H.float()
    base = norm(H.bfloat16()).float()
    if P is None: return base.bfloat16() @ U.T
    rms = H * H.pow(2).mean(-1, keepdim=True).rsqrt()
    return (P["alpha"][:, None] * base + t.einsum("vdr,vre,bve->bvd", P["B"], P["A"], rms) + P["b"]).bfloat16() @ U.T

def loss_rows(L, tg):
    """[b, V]: mean over each row's targets of -log p."""
    lp = L.float().log_softmax(-1)
    got = lp.gather(-1, tg.clamp(min=0)[:, None].expand(-1, V, -1))
    m = (tg >= 0)[:, None].float()
    return -(got * m).sum(-1) / m.sum(-1)

def evaluate_val(P):
    """Held-out loss [V] and hit@10 [V] (some target in the top 10)."""
    ls, hits = [], []
    with t.no_grad():
        for idx in va.split(32):
            L, tg = logits(P, X[idx].cuda()), T[idx].cuda()
            ls.append(loss_rows(L, tg))
            top = L.topk(10).indices  # [b, V, 10]
            hits.append((top[..., None] == tg[:, None, None]).any(-1).any(-1).float())
    return t.cat(ls).mean(0), t.cat(hits).mean(0)

best, hit = evaluate_val(None)
keep = {k: v.detach().clone() for k, v in P.items()}
log = [{"epoch": 0, "val": best.tolist(), "hit10": hit.tolist()}]
print("epoch 0 (logit lens): val " + " ".join(f"{v}:{x:.2f}" for v, x in zip(VISITS, best.tolist())) + " | hit@10 " + " ".join(f"{x:.3f}" for x in hit.tolist()), flush=True)
for epoch in range(1, cfg["epochs"] + 1):
    total = 0.0
    for idx in tr[t.randperm(len(tr))].split(cfg["batch"]):
        loss = loss_rows(logits(P, X[idx].cuda()), T[idx].cuda()).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += float(loss.detach()) * len(idx)
    vl, hit = evaluate_val(P)
    better = vl < best
    for k in P: keep[k][better] = P[k].detach()[better]
    best = t.where(better, vl, best)
    log.append({"epoch": epoch, "train": total / len(tr), "val": vl.tolist(), "hit10": hit.tolist()})
    print(f"epoch {epoch}: train {total / len(tr):.3f}, val " + " ".join(f"{v}:{x:.2f}" for v, x in zip(VISITS, vl.tolist())) + " | hit@10 " + " ".join(f"{x:.3f}" for x in hit.tolist()), flush=True)
save_file({k: v.contiguous() for k, v in keep.items()}, f"{OUT}/{cfg['name'] or VARIANT}.safetensors", metadata={"cfg": json.dumps(cfg), "visits": json.dumps(VISITS), "n_train": str(len(tr))})
json.dump({"cfg": cfg, "visits": VISITS, "n_train": len(tr), "n_val": len(va), "log": log}, open(f"{OUT}/{cfg['name'] or VARIANT}.json", "w"))
