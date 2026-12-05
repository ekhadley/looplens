#%% E65: sums for future-token templates, from the _out shards of the FineWeb cache (acts/fwcache/cache, downloaded from eekay/looplens-acts). python e65_fit.py
# For each read visit, over the positions of shards 0 to 18: the mean and covariance of the state, and for each token the sum of the states at the positions where
# the token is (a) the next token, or (b) one of E58's `.new` targets: a content token at p+2 to p+12 that does not occur in ids[0..p].
# The state is the active block entering the visit, divided by its RMS (every sublayer of the model RMS-normalises a block before reading it).
# Shard 19 is held out whole: its states at the read visits go to runs/e65/heldout.safetensors, for choosing a template's settings without the test families.
# Cache source u is the active block entering visit u; 18 and 30 are not read, so the exceptions there do not arise.
from glob import glob

from safetensors import safe_open
from safetensors.torch import save_file

from mechtools import *

from utils import tok, U

VISITS = [3, 12, 24, 36, 40, 41, 42, 43, 44, 45, 46, 47]  # 3 is the prelude control
MINC, N_STOP, LO, HI, HELD = 10, 200, 2, 12, 19  # a token gets a row with MINC or more positions on the fit shards
OUT = "runs/e65"
os.makedirs(OUT, exist_ok=True)
paths = sorted(glob("acts/fwcache/cache/shard_*_out.safetensors"))
assert len(paths) == 20, paths

ids_all = t.stack([safe_open(p, "pt").get_tensor("ids") for p in paths])  # [20, 1024, 128]
pos_all = t.stack([safe_open(p, "pt").get_tensor("pos") for p in paths])  # [20, 1024, 16]
freq = t.bincount(ids_all[:HELD].flatten(), minlength=len(U))
stop = set(freq.topk(N_STOP).indices.tolist())
text = tok.batch_decode([[i] for i in range(len(U))])
content = [x.lstrip(" ").isalpha() and len(x.lstrip(" ")) >= 3 and i not in stop for i, x in enumerate(text)]
starts_space = [x.startswith(" ") and len(x) > 1 for x in text]
ends_space = [len(x) > 0 and x[-1].isspace() for x in text]

def targets(ids, p):
    """(next token or None, E58's `.new` targets) for a read at position p of one document (ids a list)."""
    nxt = ids[p + 1] if p + 1 <= 127 else None
    seen, out = set(ids[:p + 1]), []
    if p + HI <= 127:
        for k in range(p + LO, p + HI + 1):
            j = ids[k]
            if content[j] and (starts_space[j] or ends_space[ids[k - 1]]) and j not in seen and j not in out: out.append(j)
    return nxt, out

def shard_targets(s):
    """[doc][k] -> (next, new) for shard s."""
    return [[targets(ids, p) for p in ps] for ids, ps in zip(ids_all[s].tolist(), pos_all[s].tolist())]

if __name__ == "__main__":
    T = [shard_targets(s) for s in range(20)]
    count = {"a": t.zeros(len(U), dtype=t.long), "b": t.zeros(len(U), dtype=t.long)}
    for s in range(HELD):
        for doc in T[s]:
            for nxt, new in doc:
                if nxt is not None: count["a"][nxt] += 1
                for j in new: count["b"][j] += 1
    rows = {w: (count[w] >= MINC).nonzero()[:, 0] for w in "ab"}  # token ids with a row
    row_of = {w: t.full((len(U),), -1, dtype=t.long).scatter_(0, rows[w], t.arange(len(rows[w]))) for w in "ab"}
    print({w: (len(rows[w]), int(count[w].sum())) for w in "ab"}, flush=True)

    V, d = len(VISITS), U.shape[1]
    sum_x, xtx, n = t.zeros(V, d, dtype=t.float64, device="cuda"), t.zeros(V, d, d, dtype=t.float64, device="cuda"), 0
    S = {w: t.zeros(V, len(rows[w]), d, device="cuda") for w in "ab"}
    for s, path in enumerate(paths):
        with safe_open(path, "pt") as f: X = f.get_tensor("sources")[:, :, VISITS].flatten(0, 1)  # [16384, V, d] bf16
        if s == HELD:
            save_file({"sources": X.contiguous(), "ids": ids_all[s], "pos": pos_all[s]}, f"{OUT}/heldout.safetensors", metadata={"visits": json.dumps(VISITS)})
            continue
        flat = [x for doc in T[s] for x in doc]  # in the order of X's rows
        idx = {"a": [(i, int(row_of["a"][nxt])) for i, (nxt, _) in enumerate(flat) if nxt is not None], "b": [(i, int(row_of["b"][j])) for i, (_, new) in enumerate(flat) for j in new]}
        idx = {w: t.tensor([p for p in idx[w] if p[1] >= 0], device="cuda").T for w in "ab"}
        for v in range(V):
            x = X[:, v].cuda().float()
            x = x * x.pow(2).mean(-1, keepdim=True).rsqrt()
            sum_x[v] += x.double().sum(0)
            xtx[v] += x.double().T @ x.double()
            for w in "ab": S[w][v].index_add_(0, idx[w][1], x[idx[w][0]])
        n += len(X)
        print(f"shard {s} done, {n} positions", flush=True)

    mu = sum_x / n
    cov = xtx / n - mu[:, :, None] * mu[:, None, :]
    save_file({"mu": mu.cpu(), "cov": cov.cpu(), **{f"S_{w}": S[w].cpu() for w in "ab"}, **{f"n_{w}": count[w][rows[w]] for w in "ab"}, **{f"tok_{w}": rows[w] for w in "ab"}},
              f"{OUT}/sums.safetensors", metadata={"visits": json.dumps(VISITS), "n": str(n), "stop": json.dumps(sorted(stop))})
