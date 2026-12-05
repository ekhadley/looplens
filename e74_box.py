#%% E74, box side: an affine activation reconstructor (AR) with no trained copy of the model, and its token dictionary. From the repo root on a box:
#   python e74_box.py check     the cache's documents and states are reproduced (runs/e74/check.safetensors: shard 19's ids and positions, and its first 32 documents' states)
#   python e74_box.py collect   document states and span-alone pooled features: least-squares sums (docs 0-19455), held-out pairs (shard 19), MLP training pairs (docs 0-4095)
#   python e74_box.py fit       ridge affine maps and MLP heads, held-out checks -> runs/e74/maps.safetensors, runs/e74/mlp_<target>_v<visit>.pt, runs/e74/checks.json
#   python e74_box.py dict <arm> ...   every vocabulary token alone, mapped by each arm (aff, mlp, gapaff, gapmlp) -> runs/e74/dict_<arm>.safetensors (rows [visits, 200058, 2304] fp16)
# A pair: in document doc, a span start s (28 to 96). The span is ids[s : s+L] run alone (no BOS: the tokenizer has none and FineWeb documents start bare), its states at a visit
# RMS-normed and mean-pooled over the span. Targets, the RMS-normed state entering the same visit in the document: `next` at p = s-1 (the span starts right after p), `gap` at p = s-g, g 2 to 12.
# One 32-token span run gives the pooled feature for every L (the model is causal), so L costs nothing: each pair gets a random L (1 to 32) and the L = 1 feature.
import json
import os
import sys
import time

import torch as t
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from mechtools import *

from box_utils import load_model, fineweb_ids

STAGE = sys.argv[1]
OUT = "runs/e74"
VISITS = [24, 36, 40, 41, 42, 43, 44, 45, 46, 47]
FIRST_DOC, N_DOCS, HELD0, N_MLP = 160, 20480, 19456, 4096  # the cache's documents (FineWeb documents 160 on); shard 19 is held out; MLP pairs from the first 4,096
N_START, LMAX, S_LO, S_HI, G_LO, G_HI, BATCH = 16, 32, 28, 96, 2, 12, 32
HL = [1, 2, 4, 8, 16, 32]  # held-out pairs keep the feature at these L and at the pair's random L
LAMS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
VOCAB = 200058
model, llm, tok = load_model()
t.backends.cuda.matmul.allow_tf32 = False
rms = lambda h: h * h.pow(2).mean(-1, keepdim=True).rsqrt()
V, d = len(VISITS), 2304

def states(ids):
    """RMS-normed active block entering each of VISITS at every position, [b, seq, V, d] fp32, for ids [b, seq]. A layer's pre-hook fires once per visit, in visit order."""
    got, k = [], [0]
    def hook(m, a, kw):
        if k[0] in VISITS: got.append(rms((a[0] if a else kw["hidden_states"]).float()))
        k[0] += 1
    hooks = [layer.register_forward_pre_hook(hook, with_kwargs=True) for layer in llm.layers]
    with t.no_grad(): llm(input_ids=ids.cuda(), use_cache=False)
    for h in hooks: h.remove()
    assert k[0] == 48 and len(got) == V, k
    return t.stack(got, 2)

def doc_ids():
    path = f"{OUT}/ids.pt"
    if not os.path.exists(path): t.save(fineweb_ids(tok, FIRST_DOC, N_DOCS), path)
    return t.load(path)

if STAGE == "check":
    C, ids = load_file(f"{OUT}/check.safetensors"), doc_ids()
    assert (ids[HELD0:] == C["ids"]).all()
    got = states(ids[HELD0:HELD0 + 32])[t.arange(32)[:, None], C["pos"][:32]].flatten(0, 1)
    cos = F.cosine_similarity(got, rms(C["sources"].cuda().float()), dim=-1)
    print(f"{cyan}shard 19's ids match; states against the cache, median cosine per visit {dict(zip(VISITS, cos.median(0).values.tolist()))}, min {cos.min():.4f}{endc}")

#%% collect
if STAGE == "collect":
    ids, gen = doc_ids(), t.Generator().manual_seed(0)
    acc = {k: t.zeros(V, d + 1, d + 1 if k == "xx_all" or k == "xx_1" else d, dtype=t.float64, device="cuda") for k in ("xx_all", "xx_1", "xy_next_all", "xy_gap_all", "xy_next_1", "xy_gap_1")}
    nh, nm = (N_DOCS - HELD0) * N_START, N_MLP * N_START
    held = {"X": t.zeros(nh, len(HL) + 1, V, d, dtype=t.float16), "Y": t.zeros(nh, 2, V, d, dtype=t.float16), "L": t.zeros(nh, dtype=t.long), "g": t.zeros(nh, dtype=t.long), "s": t.zeros(nh, dtype=t.long), "doc": t.zeros(nh, dtype=t.long)}
    mlp = {"X": t.zeros(nm, 2, V, d, dtype=t.float16), "Y": t.zeros(nm, 2, V, d, dtype=t.float16), "L": t.zeros(nm, dtype=t.long)}
    t0 = time.time()
    for b0 in range(0, N_DOCS, BATCH):
        D, r = ids[b0:b0 + BATCH], t.arange(BATCH)[:, None]
        s = t.stack([t.randperm(S_HI - S_LO + 1, generator=gen)[:N_START] + S_LO for _ in range(BATCH)])
        L, g = t.randint(1, LMAX + 1, (BATCH, N_START), generator=gen), t.randint(G_LO, G_HI + 1, (BATCH, N_START), generator=gen)
        H = states(D)
        Y = t.stack([H[r, s - 1].flatten(0, 1), H[r, s - g].flatten(0, 1)], 1)  # [n, 2 (next, gap), V, d]
        del H
        cm = states(D[r[:, :, None], s[:, :, None] + t.arange(LMAX)].flatten(0, 1)).cumsum(1)
        cm /= t.arange(1, LMAX + 1, device="cuda")[None, :, None, None]  # [n, LMAX, V, d]: pooled feature for every L
        L, g, s = L.flatten(), g.flatten(), s.flatten()
        XL, X1 = cm[t.arange(len(L)), L.cuda() - 1], cm[:, 0]
        if b0 >= HELD0:
            k = slice((b0 - HELD0) * N_START, (b0 - HELD0 + BATCH) * N_START)
            held["X"][k] = t.cat([cm[:, [l - 1 for l in HL]], XL[:, None]], 1).half().cpu()
            held["Y"][k], held["L"][k], held["g"][k], held["s"][k], held["doc"][k] = Y.half().cpu(), L, g, s, t.arange(b0, b0 + BATCH).repeat_interleave(N_START)
        else:
            one = t.ones(len(L), V, 1, device="cuda")
            xa, x1 = t.cat([XL, one], -1), t.cat([X1, one], -1)
            acc["xx_all"] += t.einsum("nvi,nvj->vij", xa, xa).double()
            acc["xx_1"] += t.einsum("nvi,nvj->vij", x1, x1).double()
            for j, tg in enumerate(("next", "gap")):
                acc[f"xy_{tg}_all"] += t.einsum("nvi,nvj->vij", xa, Y[:, j]).double()
                acc[f"xy_{tg}_1"] += t.einsum("nvi,nvj->vij", x1, Y[:, j]).double()
        if b0 < N_MLP:
            k = slice(b0 * N_START, (b0 + BATCH) * N_START)
            mlp["X"][k], mlp["Y"][k], mlp["L"][k] = t.stack([XL, X1], 1).half().cpu(), Y.half().cpu(), L
        del cm, XL, X1, Y
        if b0 % (BATCH * 20) == 0: print(f"docs {b0 + BATCH}/{N_DOCS}, {time.time() - t0:.0f} s", flush=True)
    save_file({k: v.cpu() for k, v in acc.items()}, f"{OUT}/sums.safetensors", metadata={"visits": json.dumps(VISITS)})
    save_file(held, f"{OUT}/held.safetensors", metadata={"visits": json.dumps(VISITS), "HL": json.dumps(HL)})
    save_file(mlp, f"{OUT}/mlp_pairs.safetensors", metadata={"visits": json.dumps(VISITS)})
    print(f"{green}collected in {time.time() - t0:.0f} s{endc}")

#%% fit and held-out checks. lambda and the MLP's epoch are chosen on shard 19's first 512 documents (half A); every number reported is on the other 512 (half B).
WH = load_file(f"{OUT}/whiten.safetensors", device="cuda")  # E65's mean and covariance of RMS-normed states over FineWeb, per visit
EV = [t.linalg.eigh(WH["cov"][v].double()) for v in range(V)]
WHT = [(Q * ev.clamp(min=1e-12).rsqrt()).float() for ev, Q in EV]  # z = (x - mu) @ WHT[v]
UNW = [(ev.clamp(min=1e-12).sqrt()[:, None] * Q.T).float() for ev, Q in EV]  # x = mu + z @ UNW[v]

class Head(t.nn.Module):
    """Whitened prediction from a standardized pooled feature: a linear map plus one hidden layer."""
    def __init__(self, h=4096):
        super().__init__()
        self.lin, self.up, self.down = t.nn.Linear(d, d), t.nn.Linear(d, h), t.nn.Linear(h, d)
        self.register_buffer("xm", t.zeros(d))
        self.register_buffer("xs", t.ones(d))
        self.register_buffer("scale", t.ones(()))
    def forward(self, x):
        x = (x - self.xm) / self.xs
        return self.lin(x) + self.down(F.gelu(self.up(x)))

def solve(xx, xy, lam):
    n = xx[-1, -1]
    mx, my = xx[-1, :-1] / n, xy[-1] / n
    cxx, cxy = xx[:-1, :-1] / n - mx[:, None] * mx[None], xy[:-1] / n - mx[:, None] * my[None]
    W = t.linalg.solve(cxx + lam * cxx.diagonal().mean() * t.eye(d, device="cuda", dtype=t.float64), cxy)
    return W.float(), (my - mx @ W).float()

def metrics(P, Y, v):
    """Held-out fit of predictions P to targets Y [n, d] at visit index v: FVE and mean cosine, raw (centered on E65's mean) and whitened."""
    mu = WH["mu"][v]
    e, c = P - mu, Y - mu
    ze, zc = e @ WHT[v], c @ WHT[v]
    fve = lambda a, b: float(1 - (a - b).pow(2).sum() / b.pow(2).sum())
    return {"fve_raw": fve(e, c), "cos_raw": float(F.cosine_similarity(e, c).mean()), "fve_w": fve(ze, zc), "cos_w": float(F.cosine_similarity(ze, zc).mean())}

if STAGE == "fit":
    A, Hd = load_file(f"{OUT}/sums.safetensors", device="cuda"), load_file(f"{OUT}/held.safetensors")
    ha, hb = Hd["doc"] < HELD0 + 512, Hd["doc"] >= HELD0 + 512
    feats = [*map(str, HL), "rand"]
    out, maps = {"visits": VISITS, "n_train": int(A["xx_all"][0, -1, -1]), "n_held_b": int(hb.sum()), "affine": {}, "mlp": {}}, {}
    HXa, HXb, HYa, HYb = Hd["X"][ha], Hd["X"][hb], Hd["Y"][ha], Hd["Y"][hb]
    M = load_file(f"{OUT}/mlp_pairs.safetensors")
    for v in range(V):
        Xa, Xb = HXa[:, :, v].cuda().float(), HXb[:, :, v].cuda().float()
        for j, tg in enumerate(("next", "gap")):
            Ya, Yb = HYa[:, j, v].cuda().float(), HYb[:, j, v].cuda().float()
            for fit, col in (("all", 6), ("1", 0)):  # the all-L fit is chosen at the random L, the L = 1 fit at L = 1
                sols = {lam: solve(A[f"xx_{fit}"][v], A[f"xy_{tg}_{fit}"][v], lam) for lam in LAMS}
                lam = max(LAMS, key=lambda l: metrics(Xa[:, col] @ sols[l][0] + sols[l][1], Ya, v)["fve_w"])
                W, c = sols[lam]
                maps[f"{tg}_{fit}.W.v{VISITS[v]}"], maps[f"{tg}_{fit}.c.v{VISITS[v]}"] = W.contiguous().cpu(), c.contiguous().cpu()
                out["affine"].setdefault(f"{tg}_{fit}", {})[VISITS[v]] = {"lam": lam, **{f: metrics(Xb[:, i] @ W + c, Yb, v) for i, f in enumerate(feats)}}
            # MLP head on the L = 1 pairs of docs 0-4095: its linear part starts at the L = 1 affine map (in whitened coordinates), its hidden branch at zero; cosine loss in whitened space.
            # Epoch 0 (the affine map itself) is a candidate, so the chosen head is at least the affine map on half A.
            X = M["X"][:, 1, v].cuda()
            Z = ((M["Y"][:, j, v].cuda().float() - WH["mu"][v]) @ WHT[v]).half()
            head = Head().cuda()
            head.xm.copy_(X.float().mean(0))
            head.xs.copy_(X.float().std(0).clamp(min=1e-3))
            Wa, ca = maps[f"{tg}_1.W.v{VISITS[v]}"].cuda(), maps[f"{tg}_1.c.v{VISITS[v]}"].cuda()
            with t.no_grad():
                head.lin.weight.copy_((head.xs[:, None] * Wa @ WHT[v]).T)
                head.lin.bias.copy_((head.xm @ Wa + ca - WH["mu"][v]) @ WHT[v])
                head.down.weight.zero_()
                head.down.bias.zero_()
            opt = t.optim.AdamW(head.parameters(), lr=1e-4, weight_decay=0.01)
            za = (Ya - WH["mu"][v]) @ WHT[v]
            evalA = lambda: float(F.cosine_similarity(head(Xa[:, 0]), za).mean())
            best, log = (evalA(), {k: x.clone() for k, x in head.state_dict().items()}), []
            log.append(round(best[0], 4))
            for ep in range(6):
                perm = t.randperm(len(X), device="cuda")
                for i in range(0, len(X), 256):
                    b = perm[i:i + 256]
                    with t.autocast("cuda", dtype=t.bfloat16): loss = 1 - F.cosine_similarity(head(X[b].float()).float(), Z[b].float()).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                with t.no_grad(): sel = evalA()
                log.append(round(sel, 4))
                if sel > best[0]: best = (sel, {k: x.clone() for k, x in head.state_dict().items()})
            head.load_state_dict(best[1])
            with t.no_grad():
                zp = head(Xa[:, 0])
                head.scale.fill_(float((zp * za).sum() / zp.pow(2).sum()))  # one scale, so that FVE and the lda rule mean something
                pred = lambda x: WH["mu"][v] + head.scale * head(x) @ UNW[v]
                out["mlp"].setdefault(tg, {})[VISITS[v]] = {"epochs": log, **{f: metrics(pred(Xb[:, i]), Yb, v) for i, f in enumerate(feats)}}
            t.save(head.state_dict(), f"{OUT}/mlp_{tg}_v{VISITS[v]}.pt")
            del X, Z, head, opt
            r = out["affine"][f"{tg}_1"][VISITS[v]]["1"], out["mlp"][tg][VISITS[v]]["1"], out["affine"][f"{tg}_all"][VISITS[v]]["rand"]
            print(f"visit {VISITS[v]} {tg}: L=1 affine fve_w {r[0]['fve_w']:.3f} cos_w {r[0]['cos_w']:.3f}; mlp cos_w {r[1]['cos_w']:.3f}; all-L affine at random L fve_w {r[2]['fve_w']:.3f}", flush=True)
            t.cuda.empty_cache()
    json.dump(out, open(f"{OUT}/checks.json", "w"), indent=1)
    save_file(maps, f"{OUT}/maps.safetensors", metadata={"visits": json.dumps(VISITS)})

#%% dictionary: each vocabulary token run alone; its state at a visit is the L = 1 feature
ARMS = {"aff": ("next", "affine"), "mlp": ("next", "mlp"), "gapaff": ("gap", "affine"), "gapmlp": ("gap", "mlp")}
if STAGE == "dict":
    X = t.cat([states(t.arange(i, min(i + 4096, VOCAB))[:, None])[:, 0].half().cpu() for i in range(0, VOCAB, 4096)])  # [VOCAB, V, d]
    maps = load_file(f"{OUT}/maps.safetensors", device="cuda")
    for arm in sys.argv[2:]:
        tg, kind = ARMS[arm]
        rows = t.zeros(V, VOCAB, d, dtype=t.float16)
        for v, u in enumerate(VISITS):
            if kind == "mlp":
                head = Head().cuda()
                head.load_state_dict(t.load(f"{OUT}/mlp_{tg}_v{u}.pt"))
            for i in range(0, VOCAB, 8192):
                x = X[i:i + 8192, v].cuda().float()
                with t.no_grad(): rows[v, i:i + 8192] = (x @ maps[f"{tg}_1.W.v{u}"] + maps[f"{tg}_1.c.v{u}"] if kind == "affine" else WH["mu"][v] + head.scale * head(x) @ UNW[v]).half().cpu()
        save_file({"rows": rows}, f"{OUT}/dict_{arm}.safetensors", metadata={"visits": json.dumps(VISITS), "window": "a" if tg == "next" else "b", "arm": arm})
        print(f"{green}{OUT}/dict_{arm}.safetensors{endc}", flush=True)
