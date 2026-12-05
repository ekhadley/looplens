#%% E77 checks on Tav. python e77_check.py ceiling | template | passes
#   ceiling   the one-token ceiling on held-out FineWeb (E65's shard 19 states): predict the state before token w by E65's window (a) template mu_w (the mean state before w on shards 0-18),
#             or by mu where w has no template; whitened and centered-raw cosine and FVE, as e77_box.py reports them -> runs/e77/ceiling.json
#   passes    gpt-6-luna passes per family of the lineups that e74_score.py luna judged (lora, lora_rr, E74's aff and gapaff_rr) beside the logit lens, E58's reader and E65's templates, with paired bootstrap differences -> runs/e77/luna_passes.json
#   template  the cosine between the AR's one-token row and the window (a) template direction (mu_w - mu), raw and whitened, by the template's position count -> runs/e77/tplcheck.json
import sys
from glob import glob

import numpy as np
import torch as t
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from mechtools import *

import e58_test as E

STAGE = sys.argv[1]
S = load_file("runs/e65/sums.safetensors")
EV = json.loads(safe_open("runs/e65/sums.safetensors", "pt").metadata()["visits"])
WH = safe_open("runs/e77/whiten.safetensors", "pt")
WV = json.loads(WH.metadata()["visits"])
W = dict(zip(WV, WH.get_tensor("W")))
BINS = [(10, 30), (30, 100), (100, 300), (300, 10**9), (1000, 10**9)]  # E74's bins, and the top of the last
rms = lambda h: h.float() * h.float().pow(2).mean(-1, keepdim=True).rsqrt()

def metrics(a, b):
    """Prediction a and target b, both centered [n, d]: mean cosine and FVE with one scale fit on the set."""
    s = (a * b).sum() / (a * a).sum()
    return {"cos": F.cosine_similarity(a, b).mean().item(), "fve": 1 - ((b - s * a).pow(2).sum() / b.pow(2).sum()).item()}

if STAGE == "ceiling":
    held = load_file("runs/e65/heldout.safetensors")
    ids, pos = held["ids"], held["pos"]  # [1024, 128], [1024, 16]; the states are in doc-major order of pos
    nxt = t.stack([ids[i, (pos[i] + 1).clamp(max=127)] for i in range(len(ids))]).flatten()
    ok = (pos + 1 <= 127).flatten()
    row_of = t.full((200058,), -1, dtype=t.long).scatter_(0, S["tok_a"], t.arange(len(S["tok_a"])))
    r = row_of[nxt]
    cover = ok & (r >= 0)
    out = {"n": int(ok.sum()), "covered": int(cover.sum())}
    for u in [36, 44, 46]:
        v = EV.index(u)
        mu = S["mu"][v].float()
        x = rms(held["sources"][:, v])[ok] - mu
        tpl = S["S_a"][v] / S["n_a"][:, None].float() - mu  # [rows, d]
        pred = t.where((r[ok] >= 0)[:, None], tpl[r[ok].clamp(min=0)], t.zeros_like(x))
        c = (r[ok] >= 0)
        out[u] = {"all_raw": metrics(pred, x), "all_wh": metrics(pred @ W[u], x @ W[u]), "covered_raw": metrics(pred[c], x[c]), "covered_wh": metrics(pred[c] @ W[u], x[c] @ W[u])}
        print(u, out[u], flush=True)
    json.dump(out, open("runs/e77/ceiling.json", "w"), indent=1)

if STAGE == "template":
    f = safe_open("runs/e77/dict_lora.safetensors", "pt")
    visits = json.loads(f.metadata()["visits"])
    ids, n = S["tok_a"], S["n_a"]
    out = {}
    for u in visits:
        v = EV.index(u)
        mu = S["mu"][v].float()
        T = S["S_a"][v] / n[:, None].float() - mu
        R = f.get_slice("rows")[visits.index(u)][ids].float() - mu
        raw, wh = F.cosine_similarity(R, T), F.cosine_similarity(R @ W[u], T @ W[u])
        out[u] = {f"{lo}-{hi if hi < 10**9 else ''}": {"n": int(((n >= lo) & (n < hi)).sum()), "raw": round(float(raw[(n >= lo) & (n < hi)].median()), 3), "whitened": round(float(wh[(n >= lo) & (n < hi)].median()), 3)} for lo, hi in BINS}
        print(u, out[u], flush=True)
    json.dump(out, open("runs/e77/tplcheck.json", "w"), indent=1)

if STAGE == "passes":
    fam = {i: E.family(s, q) for s, qs in E.QS.items() for i, q in qs.items()}
    P = {lu: {r["id"]: bool(r["pass"]) for d in glob(f"runs/e74_luna1_*_{lu}_43-46") for r in map(json.loads, open(f"{d}/results.jsonl"))} for lu in ("lora", "lora_rr", "aff", "gapaff_rr")}
    P |= {n: {r["id"]: bool(r["pass"]) for d in glob(f"runs/e58_luna1_*_{n}_43-46") for r in map(json.loads, open(f"{d}/results.jsonl"))} for n in ("logit", "new")}
    P |= json.load(open("runs/e65/luna_pass.json"))  # E65's templates, tpl_a and tpl_b
    FAMS = ["poem", "assoc", "rba", "chain-d3", "mmh", "mlh", "c-hop", "c-entity", "c-proc", "c-typo", "broad", "broad-arith"]
    table = {n: {f: [sum(P[n][i] for i in m), len(m)] for f in FAMS if (m := [i for i in P[n] if fam[i] == f])} for n in P}
    SUB = {"story": ("poem", "assoc", "rba"), "entity": ("c-hop", "mmh", "mlh", "c-entity")}
    diffs = {}
    for a, b in [("lora", "aff"), ("lora_rr", "gapaff_rr"), ("lora_rr", "logit"), ("lora_rr", "new"), ("lora", "logit"), ("lora", "tpl_b"), ("lora", "tpl_a"), ("lora_rr", "tpl_b")]:
        for sub, fs in SUB.items():
            ids = [i for i in P[a] if fam[i] in fs and i in P[b]]
            d = np.array([P[a][i] for i in ids], float) - np.array([P[b][i] for i in ids], float)
            bs = d[np.random.default_rng(0).integers(0, len(d), (4000, len(d)))].mean(1)
            diffs[f"{a} - {b}, {sub}"] = {"n": len(ids), "diff": round(float(d.mean()), 3), "ci": [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]}
    json.dump({"table": table, "diffs": diffs}, open("runs/e77/luna_passes.json", "w"), indent=1)
    for n, r in table.items(): print(f"{n:10s} " + " ".join(f"{f}={a}/{b}" for f, (a, b) in r.items()))
    for k, v in diffs.items(): print(f"{k:32s} {v}")
