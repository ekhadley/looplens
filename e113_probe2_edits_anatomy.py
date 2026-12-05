#%% E113 Probe 2: Geometric anatomy of swap-faithful coda edits (e91_v12coda / e91_v12codas) vs restart edits
# (rsg, rsw, rsn, rsp, rs, rsa), projected against natural states, d_2027, J_v singular subspaces, and unembedding.
import json
import os

import numpy as np
import torch as t
from safetensors import safe_open
from safetensors.torch import load_file

from mechtools import *

from e113_local import load_jsonl, load_tok, load_unembed, rms_norm

OUT = "runs/e113"
os.makedirs(OUT, exist_ok=True)
t.set_grad_enabled(False)

U, G = load_unembed("cuda")
tok = load_tok()
out_q = load_file("weights/output_query.safetensors")["query"].float().cuda()


def load_J_arm(folder: str, chunks: list[int], s: int, key: str = "J_mean") -> t.Tensor:
    tot, n = 0.0, 0.0
    for c in chunks:
        with safe_open(f"{folder}/sums_{c:03d}.safetensors", "pt") as f:
            if "idx" in f.keys():
                row = f.get_tensor("idx").tolist().index(s)
                cnt = float(f.get_tensor("count")[row].item())
            else:
                row, cnt = s, 16.0
            tot = tot + f.get_slice(key)[row]
            n += cnt
    return (tot / n).float()


def apply_edit(X: t.Tensor, Y: t.Tensor, z: t.Tensor, h: t.Tensor):
    """Return (full_edit, xy_part, z_part) for states h [N, 2304] in float32."""
    s = h.pow(2).mean(-1, keepdim=True).add(1e-12).sqrt()
    xy = s * ((h / s) @ X @ Y)
    zp = s * z[None, :]
    return xy + zp, xy, zp


#%% Load clean_states (cstates = entry position, [1318, 48, 2304]) and clean metadata
qs = load_jsonl("data/clean.jsonl")
with safe_open("runs/sup/clean_states.safetensors", "pt") as f:
    H_clean = f.get_tensor("cstates").float()  # [1318, 48, 2304], entering visits 0..47
assert len(qs) == H_clean.shape[0]

# Identify strata for subgroup analysis
is_hop = np.array([q["family"] == "multihop" for q in qs])
is_chat = np.array([q["family"] == "readout" for q in qs])
is_typo = np.array([q["family"] == "typo" for q in qs])

# Also load e24 clean_sites to get leaving 47 (final coda block) and final motor direction
with safe_open("runs/e24/clean_sites.safetensors", "pt") as f:
    H_e24 = f.get_tensor("cstates").float()  # [1318, 145, 2304]

# Inspect all edit families
SPECS = [
    ("e91_codas", "weights/e91_v12codas.safetensors", "rsc", [42, 43, 44, 45, 46]),
    ("e91_coda", "weights/e91_v12coda.safetensors", "rsc", [42, 43, 44, 45, 46]),
    ("v11m_rsg", "weights/e87_v11m.safetensors", "rsg", [37, 38, 39, 40, 41]),
    ("v11m_rsp", "weights/e87_v11m.safetensors", "rsp", [26, 29]),
    ("e102_rsw", "runs/e102/e102afwp/lens.safetensors", "rsw", [37, 38]),
    ("e102_rsn", "runs/e102/e102afwp/lens.safetensors", "rsn", [39, 40]),
    ("e102_rsp", "runs/e102/e102afwp/lens.safetensors", "rsp", [26, 29]),
    ("v5_rsa", "weights/e55_v5-rsg.safetensors", "rsa", [37, 38, 39, 40]),
]

# Preload J_mean (plain-p3-160 and nxgorh-p3) for the visits we inspect
J_cache = {}
J_svd_cache = {}
all_visits = sorted({v for *_, vs in SPECS for v in vs})
print(f"{gray}Loading Jacobians and SVDs for visits {all_visits}...{endc}", flush=True)
for v in all_visits:
    src = 6 if v in (18, 30) else v  # entering visit v == leaving visit v-1 == source v
    Jm = load_J_arm("weights/jlens-final-fw160", list(range(10)), src, "J_mean").cuda()
    Jn = load_J_arm("weights/e73/nxgorh-p3-fw0-32", [0, 1], src, "J_mean").cuda()
    _, S_sv, Vh = t.linalg.svd(Jm, full_matrices=False)
    J_cache[v] = (Jm, Jn)
    J_svd_cache[v] = (S_sv, Vh)

print(f"\n{purple}=== Probe 2A: Edit Geometry — Swap-Faithful Coda (codas/coda) vs Restart Readers ==={endc}")
print(f"{'reader':10s} {'v':>2} | {'‖h‖':>5} {'‖e‖':>6} {'‖e‖/‖h‖':>7} {'‖z‖/‖e‖':>7} {'pair_c':>6} {'mean%':>6} {'e_effR':>6} {'cos(e,h)':>8} {'2027_o%':>7} {'J_top64%':>8} {'J_top256%':>9} {'‖Je‖/‖Jh‖':>9} {'cos(e,q)':>8}")

rows = []
mean_edits = {}
for name, path, prefix, visits in SPECS:
    w = load_file(path)
    for v in visits:
        X = w[f"{prefix}.v{v}.X"].float().cuda()
        Y = w[f"{prefix}.v{v}.Y"].float().cuda()
        z = w[f"{prefix}.v{v}.z"].float().cuda()
        h = H_clean[:, v].cuda()
        e, xy, zp = apply_edit(X, Y, z, h)

        h_norm = float(h.norm(dim=-1).mean())
        e_norm = float(e.norm(dim=-1).mean())
        z_ratio = float(zp.norm(dim=-1).mean() / (e_norm + 1e-12))

        en = e / e.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        sub = en[:400]
        G_mat = sub @ sub.T
        pair_cos = float((G_mat.sum() - 400) / (400 * 399))

        e_mean = e.mean(0)
        mean_share = float(e_mean.pow(2).sum() / e.pow(2).sum(dim=-1).mean())
        ec = e - e_mean
        sv_e = t.linalg.svdvals(ec)
        e_eff_r = float(sv_e.pow(2).sum().pow(2) / (sv_e.pow(4).sum() + 1e-12))

        cos_eh = float(t.nn.functional.cosine_similarity(e, h, dim=-1).mean())
        d2027_out = float(e[:, 2027].pow(2).mean() / (e.pow(2).sum(dim=-1).mean() + 1e-12))

        # Input sensitivity to d_2027 in X
        d2027_in_X = float(X[2027].pow(2).sum() / (X.pow(2).sum() + 1e-12))

        # Project mean edit AND prompt-dependent centered edit onto J_v right singular vectors!
        Jm, Jn = J_cache[v]
        S_sv, Vh = J_svd_cache[v]
        proj = en @ Vh.T  # [N, 2304]
        j_top64 = float(proj[:, :64].pow(2).sum(dim=-1).mean())
        j_top256 = float(proj[:, :256].pow(2).sum(dim=-1).mean())
        # Linearized effect on final state
        je_norm = float((e @ Jm.T).norm(dim=-1).mean())
        jh_norm = float((h @ Jm.T).norm(dim=-1).mean())
        je_ratio = je_norm / (jh_norm + 1e-12)

        cos_oq = float(t.nn.functional.cosine_similarity(e_mean[None], out_q[None]).item())

        # Also check how centered edit ec projects onto J_top256
        ecn = ec / ec.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        ec_j256 = float((ecn @ Vh[:256].T).pow(2).sum(dim=-1).mean())

        # Check XY singular values
        sv_xy = t.linalg.svdvals(X @ Y).cpu().tolist()[:5]

        # Check top tokens promoted and suppressed by Jm @ e_mean (and direct unembed of e_mean)
        je_mean = (e_mean @ Jm.T)
        je_logits = (G * rms_norm(je_mean[None]))[0].bfloat16() @ U.T
        top_pos = [tok.decode([i]) for i in je_logits.topk(5).indices.tolist()]
        top_neg = [tok.decode([i]) for i in (-je_logits).topk(5).indices.tolist()]

        # Compare edit direction on hop vs chat vs typo (mean edit per subgroup)
        e_hop = e[is_hop].mean(0)
        e_chat = e[is_chat].mean(0)
        e_typo = e[is_typo].mean(0)
        cos_hop_chat = float(t.nn.functional.cosine_similarity(e_hop[None], e_chat[None]).item())
        cos_hop_typo = float(t.nn.functional.cosine_similarity(e_hop[None], e_typo[None]).item())

        # On multihop: does e (or Jm @ e) align with (u_gold - u_ans)?
        hop_idxs = np.where(is_hop)[0]
        cos_ga_e, cos_ga_je = [], []
        for idx in hop_idxs:
            q = qs[idx]
            g_ids = tok(q["intermediate"], add_special_tokens=False)["input_ids"]
            a_ids = tok(q["answer"], add_special_tokens=False)["input_ids"]
            if len(g_ids) == 1 and len(a_ids) == 1:
                ug = U[g_ids[0]].float()
                ua = U[a_ids[0]].float()
                diff_u = ug - ua
                cos_ga_e.append(float(t.nn.functional.cosine_similarity(e[idx][None], diff_u[None]).item()))
                cos_ga_je.append(float(t.nn.functional.cosine_similarity((e[idx] @ Jm.T)[None], diff_u[None]).item()))

        mean_edits[(name, v)] = e_mean.cpu()
        r = {
            "reader": name, "v": v, "h_norm": h_norm, "e_norm": e_norm, "norm_ratio": e_norm / h_norm,
            "z_ratio": z_ratio, "pair_cos": pair_cos, "mean_share": mean_share, "e_eff_rank": e_eff_r,
            "cos_eh": cos_eh, "d2027_out": d2027_out, "d2027_in_X": d2027_in_X,
            "J_top64": j_top64, "J_top256": j_top256, "ec_J_top256": ec_j256,
            "Je_over_Jh": je_ratio, "cos_out_q": cos_oq,
            "cos_hop_chat": cos_hop_chat, "cos_hop_typo": cos_hop_typo,
            "sv_xy_top5": [round(x, 3) for x in sv_xy],
            "Je_top_pos": top_pos, "Je_top_neg": top_neg,
            "hop_cos_e_gold_minus_ans": float(np.mean(cos_ga_e)) if cos_ga_e else float("nan"),
            "hop_cos_Je_gold_minus_ans": float(np.mean(cos_ga_je)) if cos_ga_je else float("nan"),
        }
        rows.append(r)
        print(f"{name:10s} {v:2d} | {h_norm:5.1f} {e_norm:6.1f} {e_norm/h_norm:7.2f} {z_ratio:7.3f} {pair_cos:+6.3f} {100*mean_share:5.1f}% {e_eff_r:6.1f} {cos_eh:+8.4f} {100*d2027_out:6.2f}% {100*j_top64:7.2f}% {100*j_top256:8.2f}% {je_ratio:9.3f} {cos_oq:+8.4f}")

print(f"\n{cyan}Subgroup cosines & gold-vs-answer alignment (multihop) & J@e_mean top tokens:{endc}")
for r in rows:
    if r["reader"] in ("e91_codas", "e91_coda", "v11m_rsg", "e102_rsp"):
        print(f"  {r['reader']:10s} v{r['v']:2d}: hop-chat={r['cos_hop_chat']:+.3f} hop-typo={r['cos_hop_typo']:+.3f} | ec_J256={100*r['ec_J_top256']:4.1f}% | cos(Je,g-a)={r['hop_cos_Je_gold_minus_ans']:+.4f} | SV={r['sv_xy_top5'][:3]} | +:{r['Je_top_pos'][:3]} -:{r['Je_top_neg'][:3]}")

# Cross-compare mean edit directions between e91_codas and e91_coda at v42..46, and with v11m_rsg!
print(f"\n{cyan}Cosine between e91_codas vs e91_coda mean edits at v42..46:{endc}")
for v in [42, 43, 44, 45, 46]:
    c = float(t.nn.functional.cosine_similarity(mean_edits[("e91_codas", v)][None], mean_edits[("e91_coda", v)][None]).item())
    c_rsg = float(t.nn.functional.cosine_similarity(mean_edits[("e91_codas", v)][None], mean_edits[("v11m_rsg", 40)][None]).item())
    print(f"  v{v}: cos(codas, coda) = {c:+.4f} | cos(codas_v{v}, rsg_v40) = {c_rsg:+.4f}")

with open(f"{OUT}/probe2_edits.json", "w") as f:
    json.dump(rows, f, indent=2)
print(f"\n{green}Saved {OUT}/probe2_edits.json{endc}", flush=True)
