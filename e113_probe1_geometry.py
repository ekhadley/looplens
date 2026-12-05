#%% E113 Probe 0 & 1: Cache a fast local TableJudge, then x-ray Inkling 2 Mini's 49-source FineWeb geometry,
# outlier/tag subspace census, loop-to-loop dynamical operators T_{1->2} and T_{2->3}, and 5-arm Jacobian spectral anatomy.
# Strictly local ($0, RTX 4070 Ti + cached acts/fwcache, weights/e73, weights/jlens-final-fw160, weights/unembed).
import os
import json
import time
import pickle
from glob import glob

import numpy as np
import torch as t
from safetensors import safe_open
from safetensors.torch import load_file

from mechtools import *

from e113_local import get_judge, load_unembed

OUT = "runs/e113"
os.makedirs(OUT, exist_ok=True)
t.set_grad_enabled(False)
U, G = load_unembed("cuda")

#%% 0. Build and cache fresh LocalLunaJudge (all current runs/*/judge_calls.jsonl) so local evals take <0.2s
cache_judge = True
if cache_judge:
    judge = get_judge()
    print(f"{green}Judge ready: {judge.model} ({len(judge.table)} pairs){endc}", flush=True)

#%% 1. Outlier / coordination-tag subspace census & effective dimensionality across all 49 block sources on FineWeb
probe_fw_geometry = True
if probe_fw_geometry:
    n_shards = 4  # 4 * 16,384 = 65,536 FineWeb positions (plenty for tight 2304x2304 covariance!)
    n_test_shard = 19  # held-out shard
    paths = sorted(glob("acts/fwcache/cache/shard_*_out.safetensors"))
    assert len(paths) == 20, f"Expected 20 fwcache shards, got {len(paths)}"

    print(f"{purple}=== Probe 1A: 49-source FineWeb geometry & outlier census ({n_shards} shards = {n_shards*16384} pos) ==={endc}", flush=True)
    S, D = 49, 2304
    sum_raw = t.zeros(S, D, dtype=t.float64, device="cuda")
    sq_raw = t.zeros(S, D, dtype=t.float64, device="cuda")
    norm_raw = t.zeros(S, dtype=t.float64, device="cuda")
    sum_rms = t.zeros(S, D, dtype=t.float64, device="cuda")
    sq_rms = t.zeros(S, D, dtype=t.float64, device="cuda")
    cov_rms = t.zeros(S, D, D, dtype=t.float64)  # keep on CPU to save VRAM
    n_tot = 0

    for sh in range(n_shards):
        with safe_open(paths[sh], "pt") as f:
            X = f.get_tensor("sources").flatten(0, 1)  # [16384, 49, 2304] bf16
        N = X.shape[0]
        n_tot += N
        for s in range(S):
            x = X[:, s].cuda().float()
            sum_raw[s] += x.double().sum(0)
            sq_raw[s] += x.double().pow(2).sum(0)
            norm_raw[s] += x.double().norm(dim=-1).sum()
            xr = x * x.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()
            sum_rms[s] += xr.double().sum(0)
            sq_rms[s] += xr.double().pow(2).sum(0)
            cov_rms[s] += (xr.double().T @ xr.double()).cpu()
        del X
        tec()

    mu_rms = (sum_rms / n_tot).cpu()  # [49, 2304]
    e_sq_rms = (sq_rms / n_tot).cpu()  # [49, 2304]; sum over D == 2304
    var_rms = e_sq_rms - mu_rms.pow(2)
    mean_norm_raw = (norm_raw / n_tot).cpu()

    # Load output_query & unembedding norm weights for geometric comparison
    out_q = load_file("weights/output_query.safetensors")["query"].float()
    norm_w = G.detach().cpu().float()

    # Summarize per source: raw norm, top-1/5/15 coordinate squared-norm shares, mean squared-norm share,
    # centered covariance participation ratio (effective rank) & top-1/5/15 PC variance shares
    geom_rows = []
    top_coords_global = t.zeros(D, dtype=t.float64)
    for s in range(S):
        shares = e_sq_rms[s] / e_sq_rms[s].sum()
        vals, idx = shares.sort(descending=True)
        top_coords_global += shares
        mean_share = float(mu_rms[s].pow(2).sum() / e_sq_rms[s].sum())
        d2027_share = float(shares[2027])
        d2027_mean = float(mu_rms[s, 2027])
        # Centered covariance eigenvalues
        C = (cov_rms[s] / n_tot) - t.outer(mu_rms[s], mu_rms[s])
        eigvals = t.linalg.eigvalsh(C.cuda().float()).clamp(min=0).flip(0).cpu()
        tot_v = float(eigvals.sum())
        pr = float((eigvals.sum().pow(2)) / (eigvals.pow(2).sum() + 1e-12))
        pc1 = float(eigvals[:1].sum() / tot_v)
        pc5 = float(eigvals[:5].sum() / tot_v)
        pc15 = float(eigvals[:15].sum() / tot_v)
        pc64 = float(eigvals[:64].sum() / tot_v)
        geom_rows.append({
            "src": s,
            "mean_norm_raw": float(mean_norm_raw[s]),
            "mean_sq_share": mean_share,
            "d2027_share": d2027_share,
            "d2027_mean": d2027_mean,
            "top1_coord": int(idx[0]),
            "top1_share": float(vals[0]),
            "top5_coords": idx[:5].tolist(),
            "top5_share": float(vals[:5].sum()),
            "top15_share": float(vals[:15].sum()),
            "eff_rank_centered": pr,
            "pc1_var": pc1,
            "pc5_var": pc5,
            "pc15_var": pc15,
            "pc64_var": pc64,
        })

    # Print key sources (block boundaries + mid-blocks + coda)
    key_srcs = [0, 3, 6, 7, 12, 13, 18, 19, 24, 25, 30, 31, 36, 37, 42, 43, 44, 45, 46, 47, 48]
    print(f"{'src':>3} {'raw‖h‖':>7} {'mean%':>6} {'d2027':>7} {'2027%':>6} {'top1c':>5} {'top5%':>6} {'top15%':>7} {'effR':>6} {'PC5%':>6} {'PC15%':>6} {'PC64%':>6}")
    for s in key_srcs:
        r = geom_rows[s]
        print(f"{s:3d} {r['mean_norm_raw']:7.1f} {100*r['mean_sq_share']:5.1f}% {r['d2027_mean']:+7.2f} {100*r['d2027_share']:5.1f}% {r['top1_coord']:5d} {100*r['top5_share']:5.1f}% {100*r['top15_share']:6.1f}% {r['eff_rank_centered']:6.1f} {100*r['pc5_var']:5.1f}% {100*r['pc15_var']:5.1f}% {100*r['pc64_var']:5.1f}%")

    # Global top-20 outlier coordinates
    gv, gi = (top_coords_global / S).sort(descending=True)
    print(f"\n{cyan}Top-15 global outlier coordinates (mean sq-norm share across 49 sources):{endc}")
    for c, v in zip(gi[:15].tolist(), gv[:15].tolist()):
        print(f"  d_{c:4d}: {100*v:5.2f}%  | norm_w={norm_w[c]:+.3f}, out_q={out_q[c]:+.3f} | p1_b3(18)={mu_rms[18,c]:+6.2f}, p2_b3(30)={mu_rms[30,c]:+6.2f}, p3_b3(42)={mu_rms[42,c]:+6.2f}, coda(48)={mu_rms[48,c]:+6.2f}")

    #%% 1B. Loop-to-loop dynamical operators T_{1->2}, T_{2->3} and cross-block predictability on held-out shard 19
    print(f"\n{purple}=== Probe 1B: Loop-to-loop operators T_{{1->2}}, T_{{2->3}}, stationarity & multi-block predictability ==={endc}", flush=True)
    # Use shards 0..3 (65,536 pos) to fit ridge operators between finished blocks & coda, evaluate on shard 19 (16,384 pos)
    # Key block sources in run_visits numbering (1+v = leaving v):
    # 0=emb, 6=pre(L5), 12=b2_p1(L11), 18=b3_p1(L17), 24=b2_p2(L11), 30=b3_p2(L17), 36=b2_p3(L11), 42=b3_p3(L17),
    # 44=coda_L19(ent44), 45=coda_L20(ent45), 48=coda_L23(leaving47)
    BLOCK_SRCS = [0, 6, 12, 18, 24, 30, 36, 42, 44, 45, 46, 47, 48]
    Xtr_list, Ftr_list = [], []
    for sh in range(n_shards):
        with safe_open(paths[sh], "pt") as f:
            Xtr_list.append(f.get_tensor("sources")[:, :, BLOCK_SRCS].flatten(0, 1))
            Ftr_list.append(f.get_tensor("final").flatten(0, 1))
    Xtr = t.cat(Xtr_list, 0)  # [65536, 13, 2304] bf16
    Ftr = t.cat(Ftr_list, 0)  # [65536, 2304] f32
    del Xtr_list, Ftr_list

    with safe_open(paths[n_test_shard], "pt") as f:
        Xte = f.get_tensor("sources")[:, :, BLOCK_SRCS].flatten(0, 1)
        Fte = f.get_tensor("final").flatten(0, 1)

    bidx = {s: i for i, s in enumerate(BLOCK_SRCS)}

    def rms_norm(x):
        return x * x.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()

    def fit_ridge(X_in, Y_out, lam=1e-2, bs=8192):
        # Chunked accumulation on GPU to stay well under 12 GB VRAM even for d_in = 13824
        N, d_in = X_in.shape
        d_out = Y_out.shape[1]
        mx = X_in.mean(0).cuda().float()
        my = Y_out.mean(0).cuda().float()
        XtX = t.zeros(d_in, d_in, device="cuda", dtype=t.float32)
        XtY = t.zeros(d_in, d_out, device="cuda", dtype=t.float32)
        for i in range(0, N, bs):
            xc = X_in[i : i + bs].cuda().float() - mx
            yc = Y_out[i : i + bs].cuda().float() - my
            XtX += xc.T @ xc
            XtY += xc.T @ yc
        reg = lam * XtX.diag().mean()
        XtX.diagonal().add_(reg)
        W = t.linalg.solve(XtX, XtY).T  # [d_out, d_in]
        b = my - W @ mx
        del XtX, XtY
        tec()
        return W, b

    def eval_ridge(W, b, X_te, Y_te, bs=8192):
        N = X_te.shape[0]
        preds = []
        for i in range(0, N, bs):
            preds.append((X_te[i : i + bs].cuda().float() @ W.T + b).cpu())
        pred = t.cat(preds, 0)
        Y = Y_te.float()
        r2 = 1.0 - (Y - pred).pow(2).sum() / (Y - Y.mean(0)).pow(2).sum()
        cos = t.nn.functional.cosine_similarity(pred, Y, dim=-1).mean()
        return float(r2), float(cos), pred

    # Free U on GPU during Probe 1B/1C (not needed here)
    del U
    tec()
    # 1) Loop-to-loop operators on RMS-normed block outputs
    pairs = [
        ("b2: p1(12)->p2(24)", [12], 24),
        ("b2: p2(24)->p3(36)", [24], 36),
        ("b2: p1(12)->p3(36)", [12], 36),
        ("b3: p1(18)->p2(30)", [18], 30),
        ("b3: p2(30)->p3(42)", [30], 42),
        ("b3: p1(18)->p3(42)", [18], 42),
        ("b2+b3: p1(12,18)->b2_p2(24)", [12, 18], 24),
        ("b2+b3: p1(12,18)->b3_p2(30)", [12, 18], 30),
        ("b2+b3: p2(24,30)->b2_p3(36)", [24, 30], 36),
        ("b2+b3: p2(24,30)->b3_p3(42)", [24, 30], 42),
        ("single b2_p3(36)->final", [36], "final"),
        ("single b3_p3(42)->final", [42], "final"),
        ("single coda44->final", [44], "final"),
        ("single coda45->final", [45], "final"),
        ("single coda48->final", [48], "final"),
        ("multi [0,6,36,42]->final", [0, 6, 36, 42], "final"),
        ("multi [0,6,36,42,44]->final", [0, 6, 36, 42, 44], "final"),
        ("multi [0,6,36,42,45]->final", [0, 6, 36, 42, 45], "final"),
        ("multi [12,18,24,30,36,42]->final", [12, 18, 24, 30, 36, 42], "final"),
        ("multi [0,6,36,42]->coda44", [0, 6, 36, 42], 44),
        ("single b3_p3(42)->coda44", [42], 44),
    ]

    ops = {}
    op_results = {}
    for name, srcs, targ in pairs:
        Xin_tr = t.cat([rms_norm(Xtr[:, bidx[s]].float()) for s in srcs], dim=-1)
        Xin_te = t.cat([rms_norm(Xte[:, bidx[s]].float()) for s in srcs], dim=-1)
        Ytr = rms_norm(Ftr) if targ == "final" else rms_norm(Xtr[:, bidx[targ]].float())
        Yte = rms_norm(Fte) if targ == "final" else rms_norm(Xte[:, bidx[targ]].float())
        W, b = fit_ridge(Xin_tr, Ytr, lam=1e-2)
        r2, cos, _ = eval_ridge(W, b, Xin_te, Yte)
        # Spectrum for square operators
        spec = {}
        if W.shape[0] == W.shape[1]:
            sv = t.linalg.svdvals(W).cpu()
            cos_I = float((W * t.eye(D, device="cuda")).sum() / (W.norm() * np.sqrt(D)))
            spec = {"s1": float(sv[0]), "s10": float(sv[9]), "s100": float(sv[99]), "s500": float(sv[499]), "cos_I": cos_I, "eff_rank": float(sv.pow(2).sum().pow(2) / sv.pow(4).sum())}
            ops[name] = W.cpu()
        op_results[name] = {"r2": r2, "cos": cos, **spec}
        spec_str = f" | s1={spec['s1']:.2f} s10={spec['s10']:.2f} s100={spec['s100']:.2f} cosI={spec['cos_I']:.3f} effR={spec['eff_rank']:.0f}" if spec else ""
        print(f"  {name:34s}: R²={r2:.4f}, cos={cos:.4f}{spec_str}", flush=True)

    # Stationarity & composition tests
    def mcos(A, B):
        return float((A * B).sum() / (A.norm() * B.norm()))

    stat_checks = {
        "cos(T_b2_12, T_b2_23)": mcos(ops["b2: p1(12)->p2(24)"], ops["b2: p2(24)->p3(36)"]),
        "cos(T_b3_12, T_b3_23)": mcos(ops["b3: p1(18)->p2(30)"], ops["b3: p2(30)->p3(42)"]),
        "cos(T_b2_13, T_b2_23@T_b2_12)": mcos(ops["b2: p1(12)->p3(36)"], ops["b2: p2(24)->p3(36)"] @ ops["b2: p1(12)->p2(24)"]),
        "cos(T_b3_13, T_b3_23@T_b3_12)": mcos(ops["b3: p1(18)->p3(42)"], ops["b3: p2(30)->p3(42)"] @ ops["b3: p1(18)->p2(30)"]),
        "cos(b2_p1, b2_p2)_state": float(t.nn.functional.cosine_similarity(rms_norm(Xte[:, bidx[12]].float()), rms_norm(Xte[:, bidx[24]].float()), dim=-1).mean()),
        "cos(b2_p2, b2_p3)_state": float(t.nn.functional.cosine_similarity(rms_norm(Xte[:, bidx[24]].float()), rms_norm(Xte[:, bidx[36]].float()), dim=-1).mean()),
        "cos(b3_p1, b3_p2)_state": float(t.nn.functional.cosine_similarity(rms_norm(Xte[:, bidx[18]].float()), rms_norm(Xte[:, bidx[30]].float()), dim=-1).mean()),
        "cos(b3_p2, b3_p3)_state": float(t.nn.functional.cosine_similarity(rms_norm(Xte[:, bidx[30]].float()), rms_norm(Xte[:, bidx[42]].float()), dim=-1).mean()),
        "cos(b3_p3, coda48)_state": float(t.nn.functional.cosine_similarity(rms_norm(Xte[:, bidx[42]].float()), rms_norm(Xte[:, bidx[48]].float()), dim=-1).mean()),
    }
    print(f"\n{cyan}Loop Stationarity & Composition Diagnostics:{endc}")
    for k, v in stat_checks.items():
        print(f"  {k:34s}: {v:+.4f}")

    # Direct cosine between raw blocks across passes AFTER removing top-15 outlier coordinates!
    mask_no15 = t.ones(D, dtype=t.bool)
    mask_no15[gi[:15]] = False
    stat_no15 = {
        "cos_no15(b2_p1, b2_p2)": float(t.nn.functional.cosine_similarity(rms_norm(Xte[:, bidx[12]].float())[:, mask_no15], rms_norm(Xte[:, bidx[24]].float())[:, mask_no15], dim=-1).mean()),
        "cos_no15(b2_p2, b2_p3)": float(t.nn.functional.cosine_similarity(rms_norm(Xte[:, bidx[24]].float())[:, mask_no15], rms_norm(Xte[:, bidx[36]].float())[:, mask_no15], dim=-1).mean()),
        "cos_no15(b3_p1, b3_p2)": float(t.nn.functional.cosine_similarity(rms_norm(Xte[:, bidx[18]].float())[:, mask_no15], rms_norm(Xte[:, bidx[30]].float())[:, mask_no15], dim=-1).mean()),
        "cos_no15(b3_p2, b3_p3)": float(t.nn.functional.cosine_similarity(rms_norm(Xte[:, bidx[30]].float())[:, mask_no15], rms_norm(Xte[:, bidx[42]].float())[:, mask_no15], dim=-1).mean()),
        "cos_no15(b3_p3, coda48)": float(t.nn.functional.cosine_similarity(rms_norm(Xte[:, bidx[42]].float())[:, mask_no15], rms_norm(Xte[:, bidx[48]].float())[:, mask_no15], dim=-1).mean()),
    }
    print(f"{cyan}Same state cosines WITHOUT top-15 outlier coordinates:{endc}")
    for k, v in stat_no15.items():
        print(f"  {k:34s}: {v:+.4f}")

    del Xtr, Xte, Ftr, Fte, cov_rms
    tec()

    #%% 1C. Jacobian spectral anatomy: J_mean vs J_last across plain-p3-160, nxgorh-p3, nxgorh-p2, plain-p1
    print(f"\n{purple}=== Probe 1C: Jacobian Spectral & Frequency Anatomy (J_mean vs J_last across arms) ==={endc}", flush=True)
    ARMS = {
        "plain-p3-160": ("weights/jlens-final-fw160", list(range(10))),
        "nxgorh-p3": ("weights/e73/nxgorh-p3-fw0-32", [0, 1]),
        "nxgorh-p2": ("weights/e73/nxgorh-p2-fw0-48", [0, 1, 2]),
        "plain-p1": ("weights/e73/plain-p1-fw0-64", [0, 1, 2, 3]),
    }

    def load_J(arm, s, key="J_mean"):
        folder, chunks = ARMS[arm]
        tot, n = 0.0, 0.0
        for c in chunks:
            with safe_open(f"{folder}/sums_{c:03d}.safetensors", "pt") as f:
                if "idx" in f.keys():
                    idx_l = f.get_tensor("idx").tolist()
                    if s not in idx_l:
                        return None
                    row = idx_l.index(s)
                    cnt = float(f.get_tensor("count")[row].item())
                else:
                    row, cnt = s, 16.0
                tot = tot + f.get_slice(key)[row]
                n += cnt
        return (tot / n).float()

    # Check split-half stability of J_last vs J_mean for nxgorh-p3!
    j_rows = []
    probe_srcs = [6, 12, 18, 24, 30, 36, 42, 43, 44, 45, 46, 47]
    print(f"{'src':>3} | {'arm':12s} | {'‖Jm‖':>6} {'‖Jl‖':>6} {'cos(Jm,Jl)':>10} {'Jl_half_c':>9} {'Jm_effR':>7} {'Jl_effR':>7} {'Jm_s1/s50':>9} {'Jl_s1/s50':>9} {'2027_in%':>8} {'2027_out%':>9}")
    for s in probe_srcs:
        for arm in ["plain-p3-160", "nxgorh-p3", "nxgorh-p2"]:
            Jm = load_J(arm, s, "J_mean")
            if Jm is None:
                continue
            Jl = load_J(arm, s, "J_last")
            Jm_g, Jl_g = Jm.cuda(), Jl.cuda()
            nm, nl = float(Jm_g.norm()), float(Jl_g.norm())
            cml = float((Jm_g * Jl_g).sum() / (nm * nl + 1e-12))
            sm = t.linalg.svdvals(Jm_g).cpu()
            sl = t.linalg.svdvals(Jl_g).cpu()
            erm = float(sm.pow(2).sum().pow(2) / (sm.pow(4).sum() + 1e-12))
            erl = float(sl.pow(2).sum().pow(2) / (sl.pow(4).sum() + 1e-12))
            # Split-half cosine of J_last
            folder, chunks = ARMS[arm]
            if len(chunks) >= 2:
                half = len(chunks) // 2
                def half_J(ch):
                    tot = 0.0
                    for c in ch:
                        with safe_open(f"{folder}/sums_{c:03d}.safetensors", "pt") as f:
                            row = f.get_tensor("idx").tolist().index(s) if "idx" in f.keys() else s
                            tot = tot + f.get_slice("J_last")[row]
                    return tot.float().cuda()
                A, B = half_J(chunks[:half]), half_J(chunks[half:2*half])
                jl_half = float((A * B).sum() / (A.norm() * B.norm() + 1e-12))
            else:
                jl_half = float("nan")
            # Weight of d_2027 on input column and output row of J_mean
            c2027_in = float(Jm_g[:, 2027].pow(2).sum() / (Jm_g.pow(2).sum() + 1e-12))
            c2027_out = float(Jm_g[2027, :].pow(2).sum() / (Jm_g.pow(2).sum() + 1e-12))
            row = {
                "src": s, "arm": arm, "norm_Jm": nm, "norm_Jl": nl, "cos_Jm_Jl": cml,
                "Jl_half_cos": jl_half, "Jm_effR": erm, "Jl_effR": erl,
                "Jm_s1_s50": float(sm[0] / (sm[49] + 1e-12)),
                "Jl_s1_s50": float(sl[0] / (sl[49] + 1e-12)),
                "d2027_in_share": c2027_in, "d2027_out_share": c2027_out,
            }
            j_rows.append(row)
            print(f"{s:3d} | {arm:12s} | {nm:6.1f} {nl:6.1f} {cml:+10.4f} {jl_half:+9.4f} {erm:7.1f} {erl:7.1f} {row['Jm_s1_s50']:9.2f} {row['Jl_s1_s50']:9.2f} {100*c2027_in:7.2f}% {100*c2027_out:8.2f}%")

    with open(f"{OUT}/probe1_geometry.json", "w") as f:
        json.dump({
            "geom_rows": geom_rows,
            "top15_global_coords": gi[:15].tolist(),
            "top15_global_shares": gv[:15].tolist(),
            "op_results": op_results,
            "stat_checks": stat_checks,
            "stat_no15": stat_no15,
            "j_rows": j_rows,
        }, f, indent=2)
    print(f"\n{green}Saved {OUT}/probe1_geometry.json{endc}", flush=True)
