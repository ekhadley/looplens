#%% E74: cosine between a token's AR row and its E65 template direction (mu_w - mu), raw and whitened, by the template's count n_w. CPU only. python e74_tplcheck.py
# The `next` dictionaries are compared with window (a) templates, the `gap` ones with window (b). -> runs/e74/tplcheck.json
import torch as t
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from mechtools import *

S = load_file("runs/e65/sums.safetensors")
EV = json.loads(safe_open("runs/e65/sums.safetensors", "pt").metadata()["visits"])
EIG = {v: t.linalg.eigh(S['cov'][v]) for v in range(len(EV))}
BINS = [(10, 30), (30, 100), (100, 300), (300, 10**9)]
out = {}
for arm, w in (("aff", "a"), ("gapaff", "b")):
    f = safe_open(f"runs/e74/dict_{arm}.safetensors", "pt")
    visits = json.loads(f.metadata()["visits"])
    ids, n = S[f"tok_{w}"], S[f"n_{w}"]
    for u in visits:
        v = EV.index(u)
        mu = S["mu"][v].double()
        ev, Q = EIG[v]
        W = Q * ev.clamp(min=1e-12).rsqrt()
        T = S[f"S_{w}"][v].double() / n[:, None] - mu
        R = f.get_slice("rows")[visits.index(u)][ids].double() - mu
        raw, wh = F.cosine_similarity(R, T), F.cosine_similarity(R @ W, T @ W)
        out.setdefault(arm, {})[u] = {f"{lo}-{hi if hi < 10**9 else ''}": {"n": int(((n >= lo) & (n < hi)).sum()), "raw": round(float(raw[(n >= lo) & (n < hi)].median()), 3), "whitened": round(float(wh[(n >= lo) & (n < hi)].median()), 3)} for lo, hi in BINS}
        print(arm, u, out[arm][u], flush=True)
json.dump(out, open("runs/e74/tplcheck.json", "w"), indent=1)
