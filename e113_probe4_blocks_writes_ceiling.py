#%% E113 Probe 4:
#   4A: Exact Block, Sublayer (attn/moe), and Single-Layer-Write (L18..L23) anatomy of Gold vs Final Answer across clean, arith2, wrongbridge (FIXED!), e84.
#   4B: Zero-label Multi-Block Attention-Residual Lenses, Core-vs-Coda Motor Orthogonalization, FineWeb Motor-Collapse Projection,
#       Spectral Equalization (J^alpha), and True Input-Space Pullback-Atom OMP (Wang App E).
#   4C: Strict Leave-7-Kinds-Out Ceiling on E92 (6,373 questions, 22 kinds): Single-Block Linear vs Tag-Stripped vs Multi-Block [bs, hs] Linear vs Nonlinear MLP,
#       to quantitatively partition the +0.32 gap between stored-state lenses (0.52) and swap-faithful E91 coda readers (0.84)!
import json
import os
import time

import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from mechtools import *

from e113_local import get_judge, load_jsonl, load_tok, load_unembed, rms_norm

OUT = "runs/e113"
os.makedirs(OUT, exist_ok=True)

U, G = load_unembed("cuda")
U_g = (U.float() * G[None, :])  # [200058, 2304]
tok = load_tok()
judge = get_judge()
VOCAB_STR = tok.batch_decode([[i] for i in range(len(U))])


def load_J(arm: str, s: int, key: str = "J_mean") -> t.Tensor:
    ARMS = {
        "plain-p3-160": ("weights/jlens-final-fw160", list(range(10))),
        "nxgorh-p3": ("weights/e73/nxgorh-p3-fw0-32", [0, 1]),
        "nxgorh-p2": ("weights/e73/nxgorh-p2-fw0-48", [0, 1, 2]),
    }
    folder, chunks = ARMS[arm]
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
    return (tot / n).float().cuda()


def top10_from_vec(vec: t.Tensor, k: int = 10, batch: int = 1024) -> list[list[str]]:
    """Apply Inkling RMSNorm(vec) @ U.T -> top-k token strings."""
    out = []
    for i in range(0, len(vec), batch):
        x = vec[i : i + batch].cuda().float()
        logits = rms_norm(x) @ U_g.T
        idxs = logits.topk(k, dim=-1).indices.cpu().tolist()
        out.extend([[VOCAB_STR[j] for j in row] for row in idxs])
    return out


def make_ans_in_opt(questions: list[dict]):
    idxs, rows = [], []
    for i, q in enumerate(questions):
        ans, gold = q.get("answer"), q["intermediate"]
        if not ans or ans == gold:
            continue
        if any(ans.strip().lower() == o.strip().lower() for o in q["options"]):
            idxs.append(i); rows.append(q); continue
        opts = list(q["options"])
        for k in range(len(opts) - 1, -1, -1):
            if opts[k] != gold:
                opts[k] = ans; break
        idxs.append(i); rows.append(dict(q, options=opts))
    return idxs, rows


def score_line(questions, toks_list):
    gv, wv, av = [], [], []
    for q, toks in zip(questions, toks_list):
        v, _ = judge.line_vote(toks, q["options"])
        ans = q.get("answer")
        if v == q["intermediate"]:
            gv.append(1); wv.append(0); av.append(0)
        elif v is not None:
            gv.append(0); wv.append(1)
            av.append(1 if (ans and v == ans) else 0)
        else:
            gv.append(0); wv.append(0); av.append(0)
    return float(np.mean(gv)), float(np.mean(wv)), float(np.mean(av))


def score_wb_fixed(questions, toks_list):
    """FIXED wrongbridge scorer: model_bridge vs true_bridge (independent top-10 presence)."""
    mb_hits, tb_hits = [], []
    for q, toks in zip(questions, toks_list):
        mb, tb = q["model_bridge"], q["true_bridge"]
        mb_hits.append(int(any(judge.names(x, mb) for x in toks)))
        tb_hits.append(int(any(judge.names(x, tb) for x in toks)))
    return float(np.mean(mb_hits)), float(np.mean(tb_hits))


#%% Load datasets (clean 145-source, arith2 145-source, wrongbridge 48-visit, e84 48-visit)
qs_clean = load_jsonl("data/clean.jsonl")
with safe_open("runs/e24/clean_sites.safetensors", "pt") as f:
    H_clean = f.get_tensor("cstates")  # [1318, 145, 2304]
idx_ent = [i for i, q in enumerate(qs_clean) if q["family"] == "readout" and q["groups"]["kind"] in ("athlete", "landmark", "musician")]
idx_proc = [i for i, q in enumerate(qs_clean) if q["family"] == "readout" and q["groups"]["kind"] not in ("athlete", "landmark", "musician")]
idx_hop = [i for i, q in enumerate(qs_clean) if q["family"] == "multihop"]
idx_typo = [i for i, q in enumerate(qs_clean) if q["family"] == "typo"]
idx_hopA_rel, qs_hopA = make_ans_in_opt([qs_clean[i] for i in idx_hop])
idx_hopA = [idx_hop[k] for k in idx_hopA_rel]

qs_a2_map = {q["id"]: q for q in load_jsonl("data/arith2.jsonl")}
with safe_open("runs/e24/arith2_sites.safetensors", "pt") as f:
    ids_a2 = json.loads(f.metadata()["ids"])
    keep_a2 = [k for k, i in enumerate(ids_a2) if i.startswith("arith2-eq")]
    H_a2 = f.get_tensor("cstates")[keep_a2]  # [402, 145, 2304]
qs_a2 = [qs_a2_map[ids_a2[k]] for k in keep_a2]
idx_a2A, qs_a2A = make_ans_in_opt(qs_a2)

qs_wb = [q for q in load_jsonl("data/e66_wrongbridge.jsonl") if q.get("strong")]
H_wb = t.stack([t.load(f"acts/e66_wrongbridge/{q['id']}.pt", map_location="cpu")[:, -1] for q in qs_wb])  # [82, 48, 2304]

#%% 4A. Exact sublayer (block vs attn-mix vs moe-mix) AND single-layer write (L18..L23) anatomy!
with t.no_grad():
    print(f"{purple}=== Probe 4A: Sublayer (block, attn_mix, moe_mix) & Single-Layer-Write Anatomy ==={endc}", flush=True)
    print(f"{'site':24s} | {'ent':>5} {'proc':>5} {'hop':>5} {'hopA g/ans':>11} {'typo':>5} {'a2eq':>5} {'a2A g/ans':>11}")

    # Load J_44 and J_36 and J_42 (nxgorh-p3)
    J36 = load_J("nxgorh-p3", 36)
    J42 = load_J("nxgorh-p3", 42)
    J43 = load_J("nxgorh-p3", 43)
    J44 = load_J("nxgorh-p3", 44)
    J45 = load_J("nxgorh-p3", 45)
    J46 = load_J("nxgorh-p3", 46)
    J47 = load_J("nxgorh-p3", 47)

    # Check exact sublayers around the Core->Coda transition (src 36, 42, attn42=91, moe42=139, 43, attn43=92, moe43=140, 44..48)
    # AND single-layer writes in coda: L18 = s43, L19 = s44-s43, L20 = s45-s44, L21 = s46-s45, L22 = s47-s46, L23 = s48-s47!
    def eval_vec_pair(name, vc, va):
        tc = top10_from_vec(vc)
        ta = top10_from_vec(va)
        ent_g, _, _ = score_line([qs_clean[i] for i in idx_ent], [tc[i] for i in idx_ent])
        proc_g, _, _ = score_line([qs_clean[i] for i in idx_proc], [tc[i] for i in idx_proc])
        hop_g, _, _ = score_line([qs_clean[i] for i in idx_hop], [tc[i] for i in idx_hop])
        hopA_g, _, hopA_a = score_line(qs_hopA, [tc[i] for i in idx_hopA])
        typo_g, _, _ = score_line([qs_clean[i] for i in idx_typo], [tc[i] for i in idx_typo])
        a2_g, _, _ = score_line(qs_a2, ta)
        a2A_g, _, a2A_a = score_line(qs_a2A, [ta[i] for i in idx_a2A])
        print(f"{name:24s} | {ent_g:5.3f} {proc_g:5.3f} {hop_g:5.3f} {hopA_g:5.3f}/{hopA_a:5.3f} {typo_g:5.3f} {a2_g:5.3f} {a2A_g:5.3f}/{a2A_a:5.3f}", flush=True)
        return dict(site=name, ent=ent_g, proc=proc_g, hop=hop_g, hopA_g=hopA_g, hopA_ans=hopA_a, typo=typo_g, a2eq=a2_g, a2A_g=a2A_g, a2A_ans=a2A_a)

    rows_4a = []
    # 1) Block outputs & sublayer mixes (logit lens)
    for name, s in [
        ("b2_p3 (s36) logit", 36),
        ("b3_p3 (s42) logit", 42),
        ("L18 attn_in (s91)", 49 + 42),
        ("L18 moe_in  (s139)", 97 + 42),
        ("coda_L18_out (s43)", 43),
        ("L19 attn_in (s92)", 49 + 43),
        ("L19 moe_in  (s140)", 97 + 43),
        ("coda_L19_out (s44)", 44),
        ("L20 attn_in (s93)", 49 + 44),
        ("L20 moe_in  (s141)", 97 + 44),
        ("coda_L20_out (s45)", 45),
        ("coda_L21_out (s46)", 46),
        ("coda_L22_out (s47)", 47),
        ("coda_L23_out (s48)", 48),
    ]:
        rows_4a.append(eval_vec_pair(name, H_clean[:, s], H_a2[:, s]))

    # 2) Individual coda layer writes decoded directly with logit lens AND with J_v!
    print(f"\n{cyan}--- Individual Coda Layer Writes (L18..L23) ---{endc}")
    for name, s_hi, s_lo, Jm in [
        ("write L18 (s43)", 43, None, None),
        ("write L19 (s44-s43)", 44, 43, None),
        ("write L20 (s45-s44)", 45, 44, None),
        ("write L21 (s46-s45)", 46, 45, None),
        ("write L22 (s47-s46)", 47, 46, None),
        ("write L23 (s48-s47)", 48, 47, None),
        ("J44 @ write L19", 44, 43, J44),
        ("J45 @ write L20", 45, 44, J45),
        ("J46 @ write L21", 46, 45, J46),
        ("J47 @ write L22", 47, 46, J47),
    ]:
        vc = H_clean[:, s_hi].float() if s_lo is None else (H_clean[:, s_hi].float() - H_clean[:, s_lo].float())
        va = H_a2[:, s_hi].float() if s_lo is None else (H_a2[:, s_hi].float() - H_a2[:, s_lo].float())
        if Jm is not None:
            vc = (vc.cuda() @ Jm.T).cpu()
            va = (va.cuda() @ Jm.T).cpu()
        rows_4a.append(eval_vec_pair(name, vc, va))

    #%% 4B. Zero-label Multi-Block Attention-Residual Jacobian, Core-vs-Coda Motor Orthogonalization,
    #       FineWeb Motor-Collapse Projection, Spectral Equalization (J^alpha), and True Input-Space Pullback OMP!
    print(f"\n{purple}=== Probe 4B: Zero-Label Multi-Block, Motor-Orthogonalization, Spectral-Eq & Input-Space Pullback OMP ==={endc}", flush=True)
    print(f"{'method':28s} | {'ent':>5} {'proc':>5} {'hop':>5} {'hopA g/ans':>11} {'typo':>5} {'a2eq':>5} {'a2A g/ans':>11} {'wb m/t':>9}")

    J0 = load_J("nxgorh-p3", 0)
    J6 = load_J("nxgorh-p3", 6)

    def eval_method(name, vc, va, vw=None):
        tc = top10_from_vec(vc)
        ta = top10_from_vec(va)
        ent_g, _, _ = score_line([qs_clean[i] for i in idx_ent], [tc[i] for i in idx_ent])
        proc_g, _, _ = score_line([qs_clean[i] for i in idx_proc], [tc[i] for i in idx_proc])
        hop_g, _, _ = score_line([qs_clean[i] for i in idx_hop], [tc[i] for i in idx_hop])
        hopA_g, _, hopA_a = score_line(qs_hopA, [tc[i] for i in idx_hopA])
        typo_g, _, _ = score_line([qs_clean[i] for i in idx_typo], [tc[i] for i in idx_typo])
        a2_g, _, _ = score_line(qs_a2, ta)
        a2A_g, _, a2A_a = score_line(qs_a2A, [ta[i] for i in idx_a2A])
        wb_str = "    -    "
        wb_m, wb_t = float("nan"), float("nan")
        if vw is not None:
            tw = top10_from_vec(vw)
            wb_m, wb_t = score_wb_fixed(qs_wb, tw)
            wb_str = f"{wb_m:.2f}/{wb_t:.2f}"
        print(f"{name:28s} | {ent_g:5.3f} {proc_g:5.3f} {hop_g:5.3f} {hopA_g:5.3f}/{hopA_a:5.3f} {typo_g:5.3f} {a2_g:5.3f} {a2A_g:5.3f}/{a2A_a:5.3f} {wb_str:>9s}", flush=True)
        return dict(method=name, ent=ent_g, proc=proc_g, hop=hop_g, hopA_g=hopA_g, hopA_ans=hopA_a, typo=typo_g, a2eq=a2_g, a2A_g=a2A_g, a2A_ans=a2A_a, wb_m=wb_m, wb_t=wb_t)

    rows_4b = []
    # Precompute mapped block vectors for clean, arith2, wrongbridge
    def j_map(H, s, Jm):
        return (H[:, s].cuda().float() @ Jm.T).cpu()

    b0_c, b0_a, b0_w = j_map(H_clean, 0, J0), j_map(H_a2, 0, J0), j_map(H_wb, 0, J0)
    b1_c, b1_a, b1_w = j_map(H_clean, 6, J6), j_map(H_a2, 6, J6), j_map(H_wb, 6, J6)
    b2_c, b2_a, b2_w = j_map(H_clean, 36, J36), j_map(H_a2, 36, J36), j_map(H_wb, 36, J36)
    b3_c, b3_a, b3_w = j_map(H_clean, 42, J42), j_map(H_a2, 42, J42), j_map(H_wb, 42, J42)
    c43_c, c43_a, c43_w = j_map(H_clean, 43, J43), j_map(H_a2, 43, J43), j_map(H_wb, 43, J43)
    c44_c, c44_a, c44_w = j_map(H_clean, 44, J44), j_map(H_a2, 44, J44), j_map(H_wb, 44, J44)
    c45_c, c45_a, c45_w = j_map(H_clean, 45, J45), j_map(H_a2, 45, J45), j_map(H_wb, 45, J45)
    c46_c, c46_a, c46_w = j_map(H_clean, 46, J46), j_map(H_a2, 46, J46), j_map(H_wb, 46, J46)
    c47_c, c47_a, c47_w = j_map(H_clean, 47, J47), j_map(H_a2, 47, J47), j_map(H_wb, 47, J47)

    # Baselines
    rows_4b.append(eval_method("base: J36 b2_p3", b2_c, b2_a, b2_w))
    rows_4b.append(eval_method("base: J44 coda44", c44_c, c44_a, c44_w))
    rows_4b.append(eval_method("base: J45 coda45", c45_c, c45_a, c45_w))

    # Multi-block chain-rule Jacobian sums (exact & normalized equal-weight & core-boosted!)
    rows_4b.append(eval_method("AR-J exact v42 (b0+b1+b2+b3)", b0_c+b1_c+b2_c+b3_c, b0_a+b1_a+b2_a+b3_a, b0_w+b1_w+b2_w+b3_w))
    rows_4b.append(eval_method("AR-J exact v44 (+c44)", b0_c+b1_c+b2_c+b3_c+c44_c, b0_a+b1_a+b2_a+b3_a+c44_a, b0_w+b1_w+b2_w+b3_w+c44_w))
    rows_4b.append(eval_method("AR-J norm(b2)+norm(b3)", rms_norm(b2_c)+rms_norm(b3_c), rms_norm(b2_a)+rms_norm(b3_a), rms_norm(b2_w)+rms_norm(b3_w)))
    rows_4b.append(eval_method("AR-J norm(b2)+norm(c44)", rms_norm(b2_c)+rms_norm(c44_c), rms_norm(b2_a)+rms_norm(c44_a), rms_norm(b2_w)+rms_norm(c44_w)))
    rows_4b.append(eval_method("AR-J norm(b2)+norm(b3)+c44", rms_norm(b2_c)+rms_norm(b3_c)+rms_norm(c44_c), rms_norm(b2_a)+rms_norm(b3_a)+rms_norm(c44_a), rms_norm(b2_w)+rms_norm(b3_w)+rms_norm(c44_w)))
    rows_4b.append(eval_method("AR-J 2*norm(b2)+norm(c44)", 2*rms_norm(b2_c)+rms_norm(c44_c), 2*rms_norm(b2_a)+rms_norm(c44_a), 2*rms_norm(b2_w)+rms_norm(c44_w)))

    # Per-prompt Motor Orthogonalization!
    # At visit v in {45, 46, 47}, layer.inputs[0] holds completed blocks (b2_p3, b3_p3) AND coda active (c45..c47)!
    # Also test: projecting c44 orthogonal to (c47 - c44) [the late motor write L20-L22!], and projecting c44 orthogonal to c46/c47!
    def orth_out(x, m, beta=1.0):
        mn = m / m.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return x - beta * (x * mn).sum(-1, keepdim=True) * mn

    rows_4b.append(eval_method("orth: b2 orth c44 (1.0)", orth_out(b2_c, c44_c, 1.0), orth_out(b2_a, c44_a, 1.0), orth_out(b2_w, c44_w, 1.0)))
    rows_4b.append(eval_method("orth: b2 orth c46 (1.0)", orth_out(b2_c, c46_c, 1.0), orth_out(b2_a, c46_a, 1.0), orth_out(b2_w, c46_w, 1.0)))
    rows_4b.append(eval_method("orth: c44 orth c47 (1.0)", orth_out(c44_c, c47_c, 1.0), orth_out(c44_a, c47_a, 1.0), orth_out(c44_w, c47_w, 1.0)))
    rows_4b.append(eval_method("orth: c44 orth c47 (0.6)", orth_out(c44_c, c47_c, 0.6), orth_out(c44_a, c47_a, 0.6), orth_out(c44_w, c47_w, 0.6)))
    rows_4b.append(eval_method("orth: c44 orth (c47-c44)", orth_out(c44_c, c47_c - c44_c, 1.0), orth_out(c44_a, c47_a - c44_a, 1.0), orth_out(c44_w, c47_w - c44_w, 1.0)))
    rows_4b.append(eval_method("orth: (b2+c44) orth c47", orth_out(rms_norm(b2_c)+rms_norm(c44_c), rms_norm(c47_c), 0.7), orth_out(rms_norm(b2_a)+rms_norm(c44_a), rms_norm(c47_a), 0.7), orth_out(rms_norm(b2_w)+rms_norm(c44_w), rms_norm(c47_w), 0.7)))

    # FineWeb Motor-Collapse Subspace projection (strictly single-visit! zero task labels!):
    # Estimate top-k PCs of (coda48 - coda44) on FineWeb shard 0 & project them out of c44!
    with safe_open("acts/fwcache/cache/shard_000_out.safetensors", "pt") as f:
        fw_44 = f.get_tensor("sources")[:, :, 44].flatten(0, 1).cuda().float()
        fw_48 = f.get_tensor("sources")[:, :, 48].flatten(0, 1).cuda().float()
    fw_delta = rms_norm(fw_48) - rms_norm(fw_44 @ J44.T)
    _, _, Vh_mot = t.linalg.svd(fw_delta - fw_delta.mean(0), full_matrices=False)
    for k_mot in [8, 32, 128]:
        P = Vh_mot[:k_mot]  # [k, 2304]
        def proj_out_sub(x):
            xg = rms_norm(x.cuda().float())
            return (xg - (xg @ P.T) @ P).cpu()
        rows_4b.append(eval_method(f"FW-motor-orth k={k_mot} @44", proj_out_sub(c44_c), proj_out_sub(c44_a), proj_out_sub(c44_w)))
    del fw_44, fw_48, fw_delta, Vh_mot
    tec()

    # Spectral equalization J_36^alpha and J_44^alpha (Ostrow Eq. 12)
    for s, Jm in [(36, J36), (44, J44)]:
        Uj, Sj, Vhj = t.linalg.svd(Jm, full_matrices=False)
        for alpha in [0.5, 0.25]:
            Jeq = (Uj * Sj.pow(alpha)[None, :]) @ Vhj
            rows_4b.append(eval_method(f"SpecEq J{s}^({alpha})", j_map(H_clean, s, Jeq), j_map(H_a2, s, Jeq), j_map(H_wb, s, Jeq)))

    # Cross-pass innovation (b2_p3 - b2_p2 and b3_p3 - b3_p2) without top-15 tags, mapped through J36/J42!
    with open(f"{OUT}/probe1_geometry.json") as f:
        top15 = json.load(f)["top15_global_coords"]
    mask_no15 = t.ones(2304, device="cuda")
    mask_no15[top15] = 0.0
    def loop_diff(H, s_hi, s_lo, Jm):
        xhi = rms_norm(H[:, s_hi].cuda().float() * mask_no15)
        xlo = rms_norm(H[:, s_lo].cuda().float() * mask_no15)
        return ((xhi - xlo) @ Jm.T).cpu()
    rows_4b.append(eval_method("LoopDiff b2(36-24)->J36", loop_diff(H_clean, 36, 24, J36), loop_diff(H_a2, 36, 24, J36), loop_diff(H_wb, 36, 24, J36)))
    rows_4b.append(eval_method("LoopDiff b2(36-12)->J36", loop_diff(H_clean, 36, 12, J36), loop_diff(H_a2, 36, 12, J36), loop_diff(H_wb, 36, 12, J36)))
    rows_4b.append(eval_method("LoopDiff b3(42-30)->J42", loop_diff(H_clean, 42, 30, J42), loop_diff(H_a2, 42, 30, J42), None))

    # True Input-Space Pullback-Atom OMP (Wang App E!) at src 44 and src 36!
    # For each state h, preselect top-400 candidate tokens by pullback cosine, then run greedy non-negative OMP in input space h!
    def pullback_omp_read(H_in: t.Tensor, Jm: t.Tensor, n_cand: int = 400, k_out: int = 10) -> list[list[str]]:
        # Precompute pullback atom norms ||J^T U_g||_2
        V_sz = U_g.shape[0]
        pb_norm = t.empty(V_sz, device="cuda", dtype=t.float32)
        for i in range(0, V_sz, 16384):
            pb_norm[i : i + 16384] = (U_g[i : i + 16384] @ Jm).norm(dim=-1).clamp(min=1e-6)
        # Get top n_cand per item
        out_toks = []
        N = len(H_in)
        for i in range(0, N, 256):
            hb = H_in[i : i + 256].cuda().float()
            # Raw J-lens candidate pool (top n_cand by pullback cosine AND raw dot product union -> fast!)
            scores = (hb @ Jm.T) @ U_g.T / pb_norm[None, :]
            cand_idx = scores.topk(n_cand, dim=-1).indices  # [B, n_cand]
            for b in range(len(hb)):
                cids = cand_idx[b]  # [n_cand]
                # Build unit pullback atoms A: [n_cand, d]
                A = U_g[cids] @ Jm  # [n_cand, d]
                A = A / A.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                h0 = hb[b]
                h0 = h0 / h0.norm().clamp(min=1e-6)
                r = h0.clone()
                sel = []
                sel_mask = t.zeros(n_cand, dtype=t.bool, device="cuda")
                for _ in range(k_out):
                    dots = A @ r
                    dots[sel_mask] = -1e9
                    j = int(dots.argmax())
                    if float(dots[j]) <= 0:
                        # fallback remaining by raw score
                        break
                    sel.append(j)
                    sel_mask[j] = True
                    # Non-negative LS refit via projected lstsq (clamped >=0)
                    As = A[sel]  # [m, d]
                    # solve (As As^T) c = As h0
                    G_s = As @ As.T + 1e-5 * t.eye(len(sel), device="cuda")
                    c = t.linalg.solve(G_s, As @ h0).clamp(min=0.0)
                    r = h0 - c @ As
                chosen = [int(cids[j]) for j in sel]
                if len(chosen) < k_out:
                    for j in range(n_cand):
                        if int(cids[j]) not in chosen:
                            chosen.append(int(cids[j]))
                            if len(chosen) == k_out:
                                break
                out_toks.append([VOCAB_STR[idx] for idx in chosen])
        return out_toks

    for s, Jm in [(36, J36), (44, J44)]:
        tc = pullback_omp_read(H_clean[:, s], Jm)
        ta = pullback_omp_read(H_a2[:, s], Jm)
        tw = pullback_omp_read(H_wb[:, s], Jm)
        ent_g, _, _ = score_line([qs_clean[i] for i in idx_ent], [tc[i] for i in idx_ent])
        proc_g, _, _ = score_line([qs_clean[i] for i in idx_proc], [tc[i] for i in idx_proc])
        hop_g, _, _ = score_line([qs_clean[i] for i in idx_hop], [tc[i] for i in idx_hop])
        hopA_g, _, hopA_a = score_line(qs_hopA, [tc[i] for i in idx_hopA])
        typo_g, _, _ = score_line([qs_clean[i] for i in idx_typo], [tc[i] for i in idx_typo])
        a2_g, _, _ = score_line(qs_a2, ta)
        a2A_g, _, a2A_a = score_line(qs_a2A, [ta[i] for i in idx_a2A])
        wb_m, wb_t = score_wb_fixed(qs_wb, tw)
        nm = f"Wang-Pullback-OMP @s{s}"
        print(f"{nm:28s} | {ent_g:5.3f} {proc_g:5.3f} {hop_g:5.3f} {hopA_g:5.3f}/{hopA_a:5.3f} {typo_g:5.3f} {a2_g:5.3f} {a2A_g:5.3f}/{a2A_a:5.3f} {wb_m:.2f}/{wb_t:.2f}", flush=True)
        rows_4b.append(dict(method=nm, ent=ent_g, proc=proc_g, hop=hop_g, hopA_g=hopA_g, hopA_ans=hopA_a, typo=typo_g, a2eq=a2_g, a2A_g=a2A_g, a2A_ans=a2A_a, wb_m=wb_m, wb_t=wb_t))

#%% 4C. THE E92 LEAVE-7-KINDS-OUT CEILING TEST: Single-Block Linear vs Multi-Block [bs, hs] Linear vs Nonlinear MLP!
print(f"\n{purple}=== Probe 4C: E92 Strict Leave-7-Kinds-Out Ceiling (Single-Block vs Multi-Block [bs,hs] vs Nonlinear MLP) ==={endc}", flush=True)
# Load E92 dataset & states (6,373 questions, 22 kinds: 15 train, 7 held-out!)
qs_e92 = load_jsonl("data/e92.jsonl")
with safe_open("runs/e92/states.safetensors", "pt") as f:
    H_e92 = f.get_tensor("states")  # [6373, 48, 2304] bf16
assert len(qs_e92) == H_e92.shape[0]

# Check exact E92 train/test split fields
splits_count = {}
kinds_by_split = {}
for q in qs_e92:
    sp = q.get("split", "?")
    k = q.get("groups", {}).get("kind", q.get("family", "?"))
    splits_count[sp] = splits_count.get(sp, 0) + 1
    kinds_by_split.setdefault(sp, set()).add(k)
print(f"{gray}E92 splits: {splits_count} | kinds per split: { {k: sorted(v) for k, v in kinds_by_split.items()} }{endc}", flush=True)

# Map each row's gold to a single token id (try both raw and space-led)
def gold_tok_ids(q):
    g = q["intermediate"]
    cands = []
    for s in (g, " " + g, g.capitalize(), " " + g.capitalize(), g.lower(), " " + g.lower()):
        ids = tok(s, add_special_tokens=False)["input_ids"]
        if len(ids) == 1 and ids[0] not in cands:
            cands.append(ids[0])
    return cands

gold_ids_all = [gold_tok_ids(q) for q in qs_e92]
# Use train split = split == "train" (or != "test" and != "sel"); hold out the exact test kinds!
# Check exact split names: E92 has 15 train kinds, 7 test kinds
test_split_name = "test" if "test" in splits_count else sorted(splits_count.keys())[-1]
tr_idx = [i for i, q in enumerate(qs_e92) if q.get("split") == "train" and len(gold_ids_all[i]) > 0]
val_idx = [i for i, q in enumerate(qs_e92) if q.get("split") == "sel" and len(gold_ids_all[i]) > 0]
te_idx = [i for i, q in enumerate(qs_e92) if q.get("split") == test_split_name and len(gold_ids_all[i]) > 0]
if not tr_idx:
    tr_idx = [i for i, q in enumerate(qs_e92) if q.get("split") != test_split_name and len(gold_ids_all[i]) > 0]
print(f"{gray}E92 usable rows: train={len(tr_idx)}, sel={len(val_idx)}, heldout_7kinds={len(te_idx)}{endc}", flush=True)

# Build multi-hot target indicator (first token of gold_ids_all[i] for CE, or soft uniform over gold_ids_all[i])
primary_gold = t.tensor([gold_ids_all[i][0] if gold_ids_all[i] else 0 for i in range(len(qs_e92))], dtype=t.long)
U_normed_g = U_g.detach()  # [V, 2304] f32 on CUDA

# Evaluate helper: per-kind exact/luna top-10 gold vote on held-out 7 kinds!
def eval_e92_reader(preds_vec: t.Tensor, idxs: list[int], tag: str):
    toks = top10_from_vec(preds_vec)
    by_kind = {}
    for q_i, tk in zip(idxs, toks):
        q = qs_e92[q_i]
        k = q["groups"]["kind"]
        v, _ = judge.line_vote(tk, q["options"])
        # Also compute simple case-insensitive exact match so unknown tokens don't penalize!
        g_low = q["intermediate"].strip().lower()
        exact_hit = int(any(x.strip().lower() == g_low for x in tk))
        by_kind.setdefault(k, []).append((int(v == q["intermediate"]), exact_hit))
    luna_means = {k: float(np.mean([a for a, _ in vs])) for k, vs in by_kind.items()}
    exact_means = {k: float(np.mean([b for _, b in vs])) for k, vs in by_kind.items()}
    l_avg = float(np.mean(list(luna_means.values())))
    e_avg = float(np.mean(list(exact_means.values())))
    print(f"  {tag:36s}: heldout_7k luna={l_avg:.3f} exact={e_avg:.3f} | " + " ".join(f"{k[:6]}={luna_means[k]:.2f}" for k in sorted(luna_means)), flush=True)
    return dict(tag=tag, luna_mean=l_avg, exact_mean=e_avg, by_kind_luna=luna_means, by_kind_exact=exact_means)


class DirectStateLens(nn.Module):
    """Low-rank linear or nonlinear (SwiGLU/MLP) map from 1 or K RMS-normed block states -> final pre-norm residual."""
    def __init__(self, n_blocks: int, rank: int = 256, nonlinear: bool = False, dropout: float = 0.1):
        super().__init__()
        self.n_blocks = n_blocks
        self.nonlinear = nonlinear
        d_in = n_blocks * 2304
        # Residual gate on last block (the active visit) so logit-lens base starts cleanly
        self.alpha = nn.Parameter(t.tensor(1.0))
        self.block_w = nn.Parameter(t.zeros(n_blocks))
        self.block_w.data[-1] = 1.0
        if nonlinear:
            self.fc1 = nn.Linear(d_in, rank * 2)
            self.drop = nn.Dropout(dropout)
            self.fc2 = nn.Linear(rank, 2304)
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)
        else:
            self.A = nn.Linear(d_in, rank, bias=False)
            self.B = nn.Linear(rank, 2304, bias=True)
            nn.init.zeros_(self.B.weight)
            nn.init.zeros_(self.B.bias)

    def forward(self, xs: t.Tensor) -> t.Tensor:
        # xs: [B, n_blocks, 2304] already RMS-normed per block
        base = (xs * self.block_w.view(1, -1, 1)).sum(dim=1)
        flat = xs.flatten(1)
        if self.nonlinear:
            a, b = self.fc1(flat).chunk(2, dim=-1)
            delta = self.fc2(self.drop(F.silu(a) * b))
        else:
            delta = self.B(self.A(flat))
        return self.alpha * base + delta


def train_and_eval_e92(name: str, visits_in: list[int], nonlinear: bool = False, rank: int = 256, strip15: bool = False, epochs: int = 8, lr: float = 1e-3):
    set_seed(42)
    mask = t.ones(2304)
    if strip15:
        mask[top15] = 0.0

    def prep_x(idxs):
        # [N, K, 2304] RMS-normed per block
        xs = H_e92[idxs][:, visits_in].float() * mask[None, None, :]
        return rms_norm(xs)

    Xtr = prep_x(tr_idx)
    Ytr = primary_gold[tr_idx]
    Xval = prep_x(val_idx) if val_idx else None
    Yval = primary_gold[val_idx] if val_idx else None
    Xte = prep_x(te_idx)

    net = DirectStateLens(len(visits_in), rank=rank, nonlinear=nonlinear).cuda()
    opt = t.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    bs = 128
    best_val, best_state = -1.0, None

    for ep in range(epochs):
        net.train()
        perm = t.randperm(len(Xtr))
        for i in range(0, len(Xtr), bs):
            ii = perm[i : i + bs]
            xb = Xtr[ii].cuda()
            yb = Ytr[ii].cuda()
            h_pred = net(xb)
            logits = rms_norm(h_pred) @ U_normed_g.T
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        # Select best epoch on sel (in-distribution held-out rows of train kinds, NEVER touching held-out 7 kinds!)
        net.eval()
        with t.no_grad():
            if Xval is not None:
                hits = 0
                for i in range(0, len(Xval), 256):
                    hp = net(Xval[i : i + 256].cuda())
                    top10 = (rms_norm(hp) @ U_normed_g.T).topk(10, dim=-1).indices.cpu()
                    hits += int((top10 == Yval[i : i + 256, None]).any(dim=-1).sum())
                acc = hits / len(Xval)
                if acc > best_val:
                    best_val = acc
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    if best_state is not None:
        net.load_state_dict({k: v.cuda() for k, v in best_state.items()})
    net.eval()
    with t.no_grad():
        preds = []
        for i in range(0, len(Xte), 256):
            preds.append(net(Xte[i : i + 256].cuda()).cpu())
        preds = t.cat(preds, 0)
    res = eval_e92_reader(preds, te_idx, f"{name} (sel={best_val:.2f})")
    del net, opt
    tec()
    return res

# First: untrained baselines at v44 and v36 on held-out 7 kinds!
rows_4c = []
with t.no_grad():
    rows_4c.append(eval_e92_reader(H_e92[te_idx, 44].float(), te_idx, "untrained logit @v44"))
    rows_4c.append(eval_e92_reader((H_e92[te_idx, 44].cuda().float() @ J44.T).cpu(), te_idx, "untrained J44 @v44"))
    rows_4c.append(eval_e92_reader((H_e92[te_idx, 36].cuda().float() @ J36.T).cpu(), te_idx, "untrained J36 @v36"))

# Now trained strict leave-7-kinds-out arms!
rows_4c.append(train_and_eval_e92("1-block linear @v44 (r256)", [44], nonlinear=False, rank=256))
rows_4c.append(train_and_eval_e92("1-block linear no15 @v44 (r256)", [44], nonlinear=False, rank=256, strip15=True))
rows_4c.append(train_and_eval_e92("1-block SwiGLU @v44 (r512)", [44], nonlinear=True, rank=512))
rows_4c.append(train_and_eval_e92("MultiBlock [0,6,36,42,44] lin", [0, 6, 36, 42, 44], nonlinear=False, rank=256))
rows_4c.append(train_and_eval_e92("MultiBlock [0,6,36,42,44] SwiGLU", [0, 6, 36, 42, 44], nonlinear=True, rank=512))
rows_4c.append(train_and_eval_e92("MultiBlock [0,6,36,42,45] lin", [0, 6, 36, 42, 45], nonlinear=False, rank=256))
rows_4c.append(train_and_eval_e92("CrossPass [12,24,36,42,44] lin", [12, 24, 36, 42, 44], nonlinear=False, rank=256))
rows_4c.append(train_and_eval_e92("AllCoda [36,42,43,44,45,46] Swi", [36, 42, 43, 44, 45, 46], nonlinear=True, rank=512))

with open(f"{OUT}/probe4_blocks_ceiling.json", "w") as f:
    json.dump({"rows_4a": rows_4a, "rows_4b": rows_4b, "rows_4c": rows_4c}, f, indent=2)
print(f"\n{green}Saved {OUT}/probe4_blocks_ceiling.json{endc}", flush=True)
