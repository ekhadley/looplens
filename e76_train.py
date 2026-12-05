#%% E76: E58's later-token reader (`.new` target and loss) trained on two bases at once, on the same batches: python e76_train.py [key=value ...]
#   logit   unembed(alpha * norm(h) + B A rms(h) + b)          -> runs/e76/logit.safetensors  (sup-logit-fwlater19456-r256.new)
#   jlens   unembed(alpha * norm(J_v h) + B A rms(h) + b)      -> runs/e76/jlens.safetensors  (sup-jlens-fwlater19456-r256.new), J_v the J_mean matrix of jlens-final-fw160 at visit v
# Targets (e65_fit.shard_targets, which is E58's `.new` with the stop list of shards 0-18): the distinct content tokens at p+2 to p+12 not in ids[0..p]; positions with none are dropped.
# Loss: the mean over the targets of -log p. Data: runs/e76/data (e76_data.py), shards 0-18 streamed one at a time in a random order each epoch, positions shuffled within a shard.
# Shard 19 is held out: each visit keeps the epoch with the lowest held-out loss.
import sys

from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from mechtools import *

from utils import U, norm
from e65_fit import shard_targets

cfg = dict(rank=256, lr=3e-4, epochs=2, batch=64, seed=0)  # lr 1e-3 (E58's) gave a held-out top-10 rate no better than the base lens after one pass over 19 shards (runs/e76/lr1e-3); 3e-4 is new12's
cfg.update({k: type(cfg[k])(v) for k, v in (a.split("=") for a in sys.argv[1:])})
t.manual_seed(cfg["seed"])
VISITS = [3, 24, 36, 40, 41, 42, 43, 44, 45, 46, 47]
OUT = "runs/e76"
V, d, r = len(VISITS), U.shape[1], cfg["rank"]
with safe_open(hf_hub_download("eekay/looplens-jlens", "jlens-final-fw160/jlens.safetensors"), "pt") as f:
    J = t.stack([f.get_slice("J_mean")[u] for u in VISITS]).cuda().float()  # no visit here is 18 or 30

def shard(s):
    """States [n, V, d] bf16 (CPU) and targets [n, width] (-1 padded) at the positions of shard s that have a target."""
    X = load_file(f"{OUT}/data/shard_{s:03d}.safetensors")["sources"]
    flat = [new for doc in shard_targets(s) for _, new in doc]
    keep = t.tensor([len(x) > 0 for x in flat])
    width = max(map(len, flat))
    return X[keep], t.tensor([x + [-1] * (width - len(x)) for x in flat if x])

def logits(P, H, base):
    """[b, V, vocab] for H [b, V, d] on the GPU. P None gives the base lens."""
    H = H.float()
    x = norm((t.einsum("vij,bvj->bvi", J, H) if base == "jlens" else H).bfloat16()).float()
    if P is None: return x.bfloat16() @ U.T
    rms = H * H.pow(2).mean(-1, keepdim=True).rsqrt()
    return (P["alpha"][:, None] * x + t.einsum("vdr,vre,bve->bvd", P["B"], P["A"], rms) + P["b"]).bfloat16() @ U.T

def loss_rows(L, tg):
    """[b, V]: mean over each row's targets of -log p."""
    lp = L.float().log_softmax(-1)
    got = lp.gather(-1, tg.clamp(min=0)[:, None].expand(-1, V, -1))
    m = (tg >= 0)[:, None].float()
    return -(got * m).sum(-1) / m.sum(-1)

def evaluate_val(P, base, Xv, Tv):
    """Held-out loss [V] and hit@10 [V] (some target in the top 10)."""
    ls, hits = [], []
    with t.no_grad():
        for X, T in zip(Xv.split(32), Tv.split(32)):
            L, tg = logits(P, X.cuda(), base), T.cuda()
            ls.append(loss_rows(L, tg))
            hits.append((L.topk(10).indices[..., None] == tg[:, None, None]).any(-1).any(-1).float())
    return t.cat(ls).mean(0), t.cat(hits).mean(0)

if __name__ == "__main__":
    Xv, Tv = shard(19)
    BASES = ("logit", "jlens")
    P = {k: {"A": t.randn(V, r, d, device="cuda") / d ** 0.5, "B": t.zeros(V, d, r, device="cuda"), "b": t.zeros(V, d, device="cuda"), "alpha": t.ones(V, device="cuda")} for k in BASES}
    opt = {k: t.optim.AdamW([p.requires_grad_(True) for p in P[k].values()], lr=cfg["lr"], weight_decay=0.0) for k in BASES}
    best, keep, log = {}, {}, {k: [] for k in BASES}
    for k in BASES:
        best[k], hit = evaluate_val(None, k, Xv, Tv)
        keep[k] = {n: p.detach().clone() for n, p in P[k].items()}
        log[k].append({"epoch": 0, "val": best[k].tolist(), "hit10": hit.tolist()})
        print(f"{k} epoch 0 (base lens): val " + " ".join(f"{v}:{x:.2f}" for v, x in zip(VISITS, best[k].tolist())) + " | hit@10 " + " ".join(f"{x:.3f}" for x in hit.tolist()), flush=True)
    n = 0
    for epoch in range(1, cfg["epochs"] + 1):
        order = t.randperm(19).tolist()
        for half, shards in enumerate((order[:10], order[10:])):  # a held-out check every half epoch
            total, m = {k: 0.0 for k in BASES}, 0
            for s in shards:
                X, T = shard(s)
                for idx in t.randperm(len(X)).split(cfg["batch"]):
                    H, tg = X[idx].cuda(), T[idx].cuda()
                    for k in BASES:  # the batch in two halves with the gradients summed, to stay under about 3 GB of GPU memory. The loss is summed over the 11 visits (the train loss printed is divided by 11; Adam's step does not depend on the scale)
                        opt[k].zero_grad()
                        for h, g in zip(H.chunk(2), tg.chunk(2)):
                            loss = loss_rows(logits(P[k], h, k), g).sum() / len(idx)
                            loss.backward()
                            total[k] += float(loss.detach()) * len(idx) / V
                        opt[k].step()
                    m += len(idx)
                print(f"epoch {epoch} shard {s}: train " + " ".join(f"{k} {total[k] / m:.3f}" for k in BASES) + f", peak GPU {t.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
            n += m
            for k in BASES:
                vl, hit = evaluate_val(P[k], k, Xv, Tv)
                better = vl < best[k]
                for name in P[k]: keep[k][name][better] = P[k][name].detach()[better]
                best[k] = t.where(better, vl, best[k])
                log[k].append({"epoch": epoch - 0.5 + 0.5 * half, "seen": n, "train": total[k] / m, "val": vl.tolist(), "hit10": hit.tolist()})
                print(f"{k} epoch {epoch - 0.5 + 0.5 * half}: val " + " ".join(f"{v}:{x:.2f}" for v, x in zip(VISITS, vl.tolist())) + " | hit@10 " + " ".join(f"{x:.3f}" for x in hit.tolist()), flush=True)
                save_file({name: p.contiguous() for name, p in keep[k].items()}, f"{OUT}/{k}.safetensors", metadata={"cfg": json.dumps(cfg), "visits": json.dumps(VISITS), "base": k, "n_train": str(n // epoch)})
                json.dump({"cfg": cfg, "visits": VISITS, "base": k, "log": log[k]}, open(f"{OUT}/{k}.json", "w"))
