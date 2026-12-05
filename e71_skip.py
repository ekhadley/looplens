#%% E71 (W5's M2): is the token k ahead linearly readable from a late state, given the token before it? Josh Batson's check on Qwen, on the FineWeb cache.
#   python e71_skip.py <k>     N, S and SN for the token at p+k, all visits at once -> runs/e71/k<k>.json
# N: a counted bigram table, log p(token at p+k | token at p+k-1), smoothed toward the unigram distribution; counts from the documents of shards 0-17, the smoothing weight chosen on shard 18.
# S: logits = unembed(B A rms(h_p) + b), rank 256 per visit, the state at p alone.   SN: the same map's logits added to N's log-probabilities, N fixed.   Loss: cross-entropy to the token at p+k.
# k = 1 has no token in between, so it has S only, as a check of the form against the ceiling.
# Train: cache shards 0-7 (131,072 positions).  Held out: shard 19, whole (as E65).  Each visit keeps its best epoch by held-out loss.
# The ceiling is the model's own next-token accuracy on the held-out positions (the cache's `final` state through the norm and the unembedding).
import sys

from safetensors import safe_open

from mechtools import *

from utils import U, norm

K = int(sys.argv[1])
VISITS = [0, 24, 36, 42, 44, 45, 46, 47]  # 0 is the token embedding at p: what the current token alone gives a state reader
OUT = "runs/e71"
os.makedirs(OUT, exist_ok=True)
shard = lambda s: f"acts/fwcache/cache/shard_{s:03d}_out.safetensors"
t.manual_seed(0)
d, V, R, NV = U.shape[1], len(VISITS), 256, len(U)

def positions(s):
    """For shard s: (doc index, slot index, token at p+K-1, token at p+K) of the cached positions that have a token K ahead."""
    with safe_open(shard(s), "pt") as f: ids, pos = f.get_tensor("ids"), f.get_tensor("pos")
    ok = pos + K <= 127
    dd, kk = ok.nonzero().T
    return dd, kk, ids[dd, pos[ok] + K - 1].cuda(), ids[dd, pos[ok] + K].cuda()

# the counted bigram table, as CSR on the GPU
ids = t.cat([safe_open(shard(s), "pt").get_tensor("ids") for s in range(18)]).cuda()
pair, count = (ids[:, :-1] * NV + ids[:, 1:]).flatten().unique(return_counts=True)  # sorted by previous token, then next
col, val = pair % NV, count.float()
ptr = t.searchsorted(pair // NV, t.arange(NV + 1, device="cuda"))
uni = t.bincount(ids.flatten(), minlength=NV).float() + 1
uni = uni / uni.sum()

def ngram_lp(prev, alpha):
    """[b, vocab] log p(next | prev) = log((count(prev, next) + alpha * unigram) / (count(prev) + alpha))."""
    n = ptr[prev + 1] - ptr[prev]
    rows = t.arange(len(prev), device="cuda").repeat_interleave(n)
    at = t.arange(int(n.sum()), device="cuda") - (n.cumsum(0) - n).repeat_interleave(n) + ptr[prev].repeat_interleave(n)
    dense = (alpha * uni).repeat(len(prev), 1)
    dense[rows, col[at]] += val[at]
    return (dense / dense.sum(-1, keepdim=True)).log()

def acc(L, tg):
    """(loss, top-1, top-10), each [b, ...] for logits L [b, ..., vocab] and targets tg [b]."""
    tg = tg.view(-1, *[1] * (L.dim() - 2))
    top = L.topk(10).indices
    return -L.float().log_softmax(-1).gather(-1, tg[..., None].expand(*L.shape[:-1], 1))[..., 0], (top[..., 0] == tg).float(), (top == tg[..., None]).any(-1).float()

def over(n, f, b=256):
    """The mean over n rows of f(index batch) -> tuple of [b, ...]."""
    return tuple(t.cat(x).mean(0) for x in zip(*[f(i) for i in t.arange(n).split(b)]))

_, _, sel_prev, sel_tg = positions(18)
alpha = min((0.1, 0.3, 1.0, 3.0, 10.0), key=lambda a: over(len(sel_tg), lambda i: acc(ngram_lp(sel_prev[i], a), sel_tg[i]))[0].item())
va_doc, va_k, va_prev, va_tg = positions(19)
with safe_open(shard(19), "pt") as f:
    va_X = f.get_slice("sources")[:][va_doc, va_k][:, VISITS]
    final = f.get_tensor("final")[va_doc, va_k]
    nxt = f.get_tensor("ids")[va_doc, f.get_tensor("pos")[va_doc, va_k] + 1].cuda()
with t.no_grad():
    ceiling = over(len(nxt), lambda i: acc(norm(final[i].cuda().bfloat16()) @ U.T, nxt[i]))[1].item()
    N = [x.item() for x in over(len(va_tg), lambda i: acc(ngram_lp(va_prev[i], alpha), va_tg[i]))]
out = {"k": K, "visits": VISITS, "n_val": len(va_tg), "ceiling_top1": ceiling, "alpha": alpha, "N": dict(zip(("loss", "top1", "top10"), N))}
print(f"k={K}: held out {len(va_tg)}, the model's own next-token top-1 {ceiling:.3f}, N (alpha {alpha}) loss {N[0]:.3f} top-1 {N[1]:.3f} top-10 {N[2]:.3f}", flush=True)

X, prev, tg = [], [], []
for s in range(8):
    dd, kk, a, b = positions(s)
    with safe_open(shard(s), "pt") as f: X.append(f.get_slice("sources")[:][dd, kk][:, VISITS])
    prev.append(a)
    tg.append(b)
X, prev, tg = t.cat(X), t.cat(prev), t.cat(tg)

for arm in ("S", "SN")[:1 + (K > 1)]:
    P = {"A": t.randn(V, R, d, device="cuda") / d ** 0.5, "B": t.zeros(V, d, R, device="cuda"), "b": t.zeros(V, d, device="cuda")}
    opt = t.optim.AdamW([p.requires_grad_(True) for p in P.values()], lr=1e-3, weight_decay=0.0)
    def logits(H, pv):
        H = H.cuda().float()
        L = ((t.einsum("vdr,vre,bve->bvd", P["B"], P["A"], H * H.pow(2).mean(-1, keepdim=True).rsqrt()) + P["b"]).bfloat16() @ U.T).float()
        return L + ngram_lp(pv, alpha)[:, None] if arm == "SN" else L
    best = None
    for epoch in range(2):
        for i in pbar(t.randperm(len(tg), device="cuda").split(64), desc=f"k={K} {arm} epoch {epoch + 1}"):
            loss = acc(logits(X[i.cpu()], prev[i]), tg[i])[0].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with t.no_grad(): now = over(len(va_tg), lambda i: acc(logits(va_X[i], va_prev[i]), va_tg[i]), b=64)
        best = now if best is None else tuple(t.where(now[0] < best[0], n, b) for n, b in zip(now, best))
        print(f"k={K} {arm} epoch {epoch + 1}: loss {[round(x, 3) for x in now[0].tolist()]} top1 {[round(x, 3) for x in now[1].tolist()]}", flush=True)
    out[arm] = dict(zip(("loss", "top1", "top10"), (x.tolist() for x in best)))
    json.dump(out, open(f"{OUT}/k{K}.json", "w"), indent=1)
