#%% E113 Probe 3: Systematic zero-label geometric lens audit across clean (dev+holdout, orig & ans-in-opt),
# arith2-eq (orig & ans-in-opt), e66_wrongbridge (model vs true bridge), and e84 context-latent families (@mm vs @ct).
# Tests H1 (outlier/tag erasure + centering), H2 (Ostrow J_mean vs J_last, Wang pullback-atom normalization,
# exact 2.29M-pos FineWeb Mahalanobis whitened pullback z-score, spectral equalization, input-space pullback OMP),
# H3 (multi-block attention-residual Jacobian & core-vs-coda motor orthogonalization), H4 (cross-pass innovation).
import json
import os
import time

import numpy as np
import torch as t
from safetensors import safe_open

from mechtools import *

from e113_local import get_judge, load_jsonl, load_tok, load_unembed, paired_bootstrap_ci, rms_norm

OUT = "runs/e113"
os.makedirs(OUT, exist_ok=True)
t.set_grad_enabled(False)

U, G = load_unembed("cuda")  # U: [200058, 2304] bf16, G: [2304] f32
U_g = (U.float() * G[None, :])  # [200058, 2304] f32 — exact effective unembedding after norm weight G!
tok = load_tok()
judge = get_judge()

# Pre-decode vocab strings once for ultra-fast scoring
VOCAB_STR = tok.batch_decode([[i] for i in range(len(U))])

#%% Load exact 2.29M-position FineWeb moments from stats.safetensors
print(f"{gray}Loading 2.29M-position FineWeb stats.safetensors...{endc}", flush=True)
N_FW_STATS = 2293760.0  # CLAUDE.md line 72: 2,293,760 positions (verify from sum_x / xtx norm!)
with safe_open("acts/fwcache/cache/stats.safetensors", "pt") as f:
    fw_sum_x = f.get_tensor("sum_x")  # [145, 2304] f64
    fw_xtx_slice = f.get_slice("xtx")  # [145, 2304, 2304] f64 (load per source to save RAM!)

# Verify N_FW_STATS using shard_000 mean norm vs sum_x norm
with safe_open("acts/fwcache/cache/shard_000_out.safetensors", "pt") as f:
    s0 = f.get_tensor("sources")[:, :, 42].flatten(0, 1).float()
    ratio = float(fw_sum_x[42].norm() / s0.mean(0).norm())
print(f"{gray}Verified stats.safetensors count N ≈ {ratio:.0f} (expected {N_FW_STATS:.0f}){endc}", flush=True)
N_STATS = round(ratio / 1024) * 1024  # exact multiple of 1024

with open(f"{OUT}/probe1_geometry.json") as f:
    p1 = json.load(f)
TOP15_OUTLIERS = p1["top15_global_coords"]
TOP3_LOOP_TAGS = [2027, 378, 2230]


def get_fw_moments(src: int):
    """Return (mu [2304] f32, cov [2304, 2304] f32) on CUDA from 2.29M FineWeb stats."""
    with safe_open("acts/fwcache/cache/stats.safetensors", "pt") as f:
        xtx = f.get_slice("xtx")[src].double()
    mu = (fw_sum_x[src] / N_STATS).double()
    cov = (xtx / N_STATS) - t.outer(mu, mu)
    return mu.float().cuda(), cov.float().cuda()


def load_J(arm: str, s: int, key: str = "J_mean") -> t.Tensor:
    ARMS = {
        "plain-p3-160": ("weights/jlens-final-fw160", list(range(10))),
        "nxgorh-p3": ("weights/e73/nxgorh-p3-fw0-32", [0, 1]),
        "nxgorh-p2": ("weights/e73/nxgorh-p2-fw0-48", [0, 1, 2]),
        "plain-p1": ("weights/e73/plain-p1-fw0-64", [0, 1, 2, 3]),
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


#%% Load evaluation datasets & build E61 answer-in-options variants
qs_clean = load_jsonl("data/clean.jsonl")
with safe_open("runs/e24/clean_sites.safetensors", "pt") as f:
    ids_c = json.loads(f.metadata()["ids"])
    H_clean_145 = f.get_tensor("cstates")  # [1318, 145, 2304] bf16
assert ids_c == [q["id"] for q in qs_clean]

# Build answer-in-options for clean multihop (replace last non-gold distractor with final answer!)
def make_ans_in_opt(questions: list[dict]) -> tuple[list[int], list[dict]]:
    idxs, rows = [], []
    for i, q in enumerate(questions):
        ans = q.get("answer")
        gold = q["intermediate"]
        if not ans or ans == gold:
            continue
        if any(ans.strip().lower() == o.strip().lower() for o in q["options"]):
            idxs.append(i)
            rows.append(q)
            continue
        opts = list(q["options"])
        # replace last distractor != gold
        for k in range(len(opts) - 1, -1, -1):
            if opts[k] != gold:
                opts[k] = ans
                break
        nq = dict(q, options=opts)
        idxs.append(i)
        rows.append(nq)
    return idxs, rows

idx_clean_hop = [i for i, q in enumerate(qs_clean) if q["family"] == "multihop"]
idx_clean_ent = [i for i, q in enumerate(qs_clean) if q["family"] == "readout" and q["groups"]["kind"] in ("athlete", "landmark", "musician")]
idx_clean_proc = [i for i, q in enumerate(qs_clean) if q["family"] == "readout" and q["groups"]["kind"] not in ("athlete", "landmark", "musician")]
idx_clean_typo = [i for i, q in enumerate(qs_clean) if q["family"] == "typo"]
idx_clean_ml = [i for i, q in enumerate(qs_clean) if q["family"] == "multilingual"]
idx_hop_ans_rel, qs_hop_ans = make_ans_in_opt([qs_clean[i] for i in idx_clean_hop])
idx_hop_ans = [idx_clean_hop[k] for k in idx_hop_ans_rel]

# Load arith2 `{e} = ` (402 items) from runs/e24/arith2_sites.safetensors
qs_a2_all = load_jsonl("data/arith2.jsonl")
qs_a2_map = {q["id"]: q for q in qs_a2_all}
with safe_open("runs/e24/arith2_sites.safetensors", "pt") as f:
    ids_a2 = json.loads(f.metadata()["ids"])
    keep_a2 = [k for k, i in enumerate(ids_a2) if i.startswith("arith2-eq")]
    H_a2_145 = f.get_tensor("cstates")[keep_a2]  # [402, 145, 2304] bf16
qs_a2 = [qs_a2_map[ids_a2[k]] for k in keep_a2]
idx_a2_ans, qs_a2_ans = make_ans_in_opt(qs_a2)

# Load e66_wrongbridge (82 strong items where model's wrong final answer follows its wrong bridge)
qs_wb_all = load_jsonl("data/e66_wrongbridge.jsonl")
qs_wb = [q for q in qs_wb_all if q.get("strong") or q.get("groups", {}).get("strong") or q.get("follows_model_bridge")]
if not qs_wb:
    # Check keys of e66_wrongbridge
    print(f"{yellow}Checking e66_wrongbridge keys: {list(qs_wb_all[0].keys())}, groups={qs_wb_all[0].get('groups')}{endc}")
    qs_wb = [q for q in qs_wb_all if q.get("groups", {}).get("kind") == "strong" or q.get("consistent")]
if not qs_wb:
    qs_wb = qs_wb_all[:82]
print(f"{gray}Loaded wrongbridge: {len(qs_wb)} items (of {len(qs_wb_all)} total), keys={list(qs_wb_all[0].keys())}{endc}")
H_wb = t.stack([t.load(f"acts/e66_wrongbridge/{q['id']}.pt", map_location="cpu")[:, -1] for q in qs_wb])  # [N, 48, 2304]

# Load e84 context-latent families (um, g-user, g-topic, g-emo, g-lang) at BOTH <|message_model|> (pos -2) and <|content_text|> (pos -1)
qs_e84_all = load_jsonl("data/e84.jsonl") + load_jsonl("data/um.jsonl")
qs_e84_by_id = {q["id"]: q for q in qs_e84_all}
E84_FAMS = ["um", "g-user", "g-topic", "g-emo", "g-lang"]
qs_e84 = []
H_e84_mm, H_e84_ct = [], []
for fam in E84_FAMS:
    with safe_open(f"acts/e84/{fam}.safetensors", "pt") as f:
        for qid in sorted(f.keys()):
            if qid not in qs_e84_by_id:
                continue
            arr = f.get_tensor(qid)  # [48, seq, 2304]
            qs_e84.append(qs_e84_by_id[qid])
            H_e84_mm.append(arr[:, -2])  # <|message_model|>
            H_e84_ct.append(arr[:, -1])  # <|content_text|>
H_e84_mm = t.stack(H_e84_mm)  # [N_e84, 48, 2304]
H_e84_ct = t.stack(H_e84_ct)
print(f"{green}Datasets loaded: clean={len(qs_clean)} (hop={len(idx_clean_hop)}, hop_ans={len(idx_hop_ans)}, ent={len(idx_clean_ent)}, proc={len(idx_clean_proc)}, typo={len(idx_clean_typo)}), arith2={len(qs_a2)}, wb={len(qs_wb)}, e84={len(qs_e84)}{endc}", flush=True)


#%% Fast single-line scoring helper (returns dict of gold_vote_rate, wrong_vote_rate, unknown_rate per subset)
def top10_from_scores(scores: t.Tensor, k: int = 10) -> list[list[str]]:
    idxs = scores.topk(k, dim=-1).indices.cpu().tolist()
    return [[VOCAB_STR[j] for j in row] for row in idxs]


def score_single_line(questions: list[dict], toks_list: list[list[str]]):
    gv, wv, unk = [], [], []
    for q, toks in zip(questions, toks_list):
        v, u = judge.line_vote(toks, q["options"])
        unk.append(u)
        if v == q["intermediate"]:
            gv.append(1); wv.append(0)
        elif v is not None:
            gv.append(0); wv.append(1)
        else:
            gv.append(0); wv.append(0)
    return float(np.mean(gv)), float(np.mean(wv)), float(np.mean(unk))


def score_wb_line(questions: list[dict], toks_list: list[list[str]]):
    """Score wrongbridge: fraction naming model_bridge vs true_bridge."""
    mb_key = "intermediate"
    # Check what field holds true_bridge
    sample = questions[0]
    tb_key = next((k for k in ("true_bridge", "true_intermediate", "gold_true", "correct_bridge") if k in sample), None)
    mb_hits, tb_hits = [], []
    for q, toks in zip(questions, toks_list):
        mb = q[mb_key]
        tb = q[tb_key] if tb_key else None
        mb_hits.append(int(any(judge.names(x, mb) for x in toks)))
        tb_hits.append(int(tb is not None and any(judge.names(x, tb) for x in toks)))
    return float(np.mean(mb_hits)), float(np.mean(tb_hits))


def linear_readout_modes(h: t.Tensor, M: t.Tensor | None, mu: t.Tensor, cov: t.Tensor, lam: float = 1e-2, batch: int = 1024):
    """Compute top-10 token lists under 5 exact geometric readout modes for matrix M (or I if None):
    1. raw:         (U_g @ M @ h) / rms(M h)  [standard logit or J-lens]
    2. centered:    U_g @ M @ (h - mu)        [activation-centered]
    3. pb_cos:      U_g @ M @ (h - mu) / ||M^T U_g||_2   [Wang App E pullback-atom cosine!]
    4. pb_whiten:   U_g @ M @ (h - mu) / sqrt(a^T (cov + lam*I) a)  [Exact 2.29M FineWeb Mahalanobis z-score!]
    5. pb_whiten_raw: U_g @ M @ h / sqrt(a^T (cov + lam*I) a)       [z-scale only, no mean shift]
    """
    # Precompute pullback atom norms and Mahalanobis variances for all 200,058 tokens in chunks!
    V_size = U_g.shape[0]
    reg = lam * cov.diag().mean()
    cov_reg = cov + reg * t.eye(cov.shape[0], device="cuda")
    # Cholesky / eig for fast quadratic form a^T cov_reg a = ||L^T a||^2
    L = t.linalg.cholesky(cov_reg)  # cov_reg = L L^T
    # Effective matrix A_raw = U_g @ M  [V, d]; compute norms in chunks
    pb_norm = t.empty(V_size, device="cuda", dtype=t.float32)
    pb_std = t.empty(V_size, device="cuda", dtype=t.float32)
    mu_logit = t.empty(V_size, device="cuda", dtype=t.float32)
    m_mu = mu if M is None else (M @ mu)
    chunk = 16384
    for i in range(0, V_size, chunk):
        ug = U_g[i : i + chunk]
        a = ug if M is None else (ug @ M)  # [c, d]
        pb_norm[i : i + chunk] = a.norm(dim=-1).clamp(min=1e-6)
        pb_std[i : i + chunk] = (a @ L).norm(dim=-1).clamp(min=1e-6)
        mu_logit[i : i + chunk] = ug @ m_mu

    res = {k: [] for k in ("raw", "centered", "pb_cos", "pb_whiten", "pb_whiten_raw")}
    for i in range(0, len(h), batch):
        hb = h[i : i + batch].cuda().float()
        mh = hb if M is None else (hb @ M.T)
        # Raw (matching exact RMSNorm scaling of logit/J-lens)
        raw_logits = (rms_norm(mh) @ U_g.T)
        # Linear logits without RMS distortion
        lin_logits = mh @ U_g.T
        cen_logits = lin_logits - mu_logit[None, :]

        res["raw"] += top10_from_scores(raw_logits)
        res["centered"] += top10_from_scores(cen_logits)
        res["pb_cos"] += top10_from_scores(cen_logits / pb_norm[None, :])
        res["pb_whiten"] += top10_from_scores(cen_logits / pb_std[None, :])
        res["pb_whiten_raw"] += top10_from_scores(lin_logits / pb_std[None, :])
    return res


#%% 3A. Test Outlier/Tag Erasure (H1) & Pullback/Mahalanobis Normalization (H2) across key sources!
print(f"\n{purple}=== Probe 3A: H1 (Tag Erasure) & H2 (Pullback Cosine / 2.29M FineWeb Mahalanobis Z-Score / J_last) ==={endc}", flush=True)
print(f"{'src':>3} {'lens':16s} {'mode':13s} | {'ent':>5} {'proc':>5} {'hop':>5} {'hopA':>11} {'typo':>5} {'a2eq':>5} {'a2A':>11} {'wb_m/t':>9} {'e84mm':>5} {'e84ct':>5} {'unk':>4}")

# Sources to audit:
# 12 (b2_p1), 18 (b3_p1 leaving 17!), 24 (b2_p2), 30 (b3_p2 leaving 29!), 36 (b2_p3), 42 (b3_p3 leaving 41), 44 (coda44), 45 (coda45), 46 (coda46)
# Note: in acts/e66_wrongbridge and acts/e84 (entering visits 0..47), index `v` == source `v` EXCEPT 18 & 30 (where acts[18/30] is prelude, NOT leaving 17/29!).
# In runs/e24 (145 sources), source `s` is EXACTLY run_visits source `s` (so 18=leaving17, 30=leaving29, 42=leaving41, 44=leaving43=entering44!).
AUDIT_SPECS = [
    (18, "logit", None),
    (18, "logit_no15", "no15"),
    (18, "nxgorh-p2", ("nxgorh-p2", "J_mean")),
    (30, "logit", None),
    (30, "logit_no15", "no15"),
    (30, "nxgorh-p2", ("nxgorh-p2", "J_mean")),
    (30, "nxgorh-p2.last", ("nxgorh-p2", "J_last")),
    (36, "logit", None),
    (36, "logit_no15", "no15"),
    (36, "plain-p3.mean", ("plain-p3-160", "J_mean")),
    (36, "nxgorh-p3.mean", ("nxgorh-p3", "J_mean")),
    (36, "nxgorh-p3.last", ("nxgorh-p3", "J_last")),
    (42, "logit", None),
    (42, "logit_no15", "no15"),
    (42, "plain-p3.mean", ("plain-p3-160", "J_mean")),
    (42, "nxgorh-p3.mean", ("nxgorh-p3", "J_mean")),
    (42, "nxgorh-p3.last", ("nxgorh-p3", "J_last")),
    (44, "logit", None),
    (44, "plain-p3.mean", ("plain-p3-160", "J_mean")),
    (44, "nxgorh-p3.mean", ("nxgorh-p3", "J_mean")),
    (44, "nxgorh-p3.last", ("nxgorh-p3", "J_last")),
    (45, "logit", None),
    (45, "plain-p3.mean", ("plain-p3-160", "J_mean")),
    (46, "logit", None),
    (46, "plain-p3.mean", ("plain-p3-160", "J_mean")),
]

results_3a = []
for src, lname, spec in AUDIT_SPECS:
    mu, cov = get_fw_moments(src)
    if spec == "no15":
        # Mask top-15 outlier coordinates to zero before unembed
        M = t.eye(2304, device="cuda")
        M[TOP15_OUTLIERS, TOP15_OUTLIERS] = 0.0
    elif spec is None:
        M = None
    else:
        arm, key = spec
        M = load_J(arm, src, key)

    # Gather states across sets
    h_c = H_clean_145[:, src]
    h_a = H_a2_145[:, src]
    has_ent = src not in (18, 30)  # entering-visit caches don't hold leaving 17/29
    h_w = H_wb[:, src] if has_ent else None
    h_em = H_e84_mm[:, src] if has_ent else None
    h_ec = H_e84_ct[:, src] if has_ent else None

    out_c = linear_readout_modes(h_c, M, mu, cov)
    out_a = linear_readout_modes(h_a, M, mu, cov)
    out_w = linear_readout_modes(h_w, M, mu, cov) if has_ent else None
    out_em = linear_readout_modes(h_em, M, mu, cov) if has_ent else None
    out_ec = linear_readout_modes(h_ec, M, mu, cov) if has_ent else None

    modes_to_show = ("raw",) if spec == "no15" else ("raw", "centered", "pb_cos", "pb_whiten")
    for mode in modes_to_show:
        tc = out_c[mode]
        ta = out_a[mode]
        ent_g, _, ent_u = score_single_line([qs_clean[i] for i in idx_clean_ent], [tc[i] for i in idx_clean_ent])
        proc_g, _, _ = score_single_line([qs_clean[i] for i in idx_clean_proc], [tc[i] for i in idx_clean_proc])
        hop_g, _, hop_u = score_single_line([qs_clean[i] for i in idx_clean_hop], [tc[i] for i in idx_clean_hop])
        hopA_g, hopA_w, _ = score_single_line(qs_hop_ans, [tc[i] for i in idx_hop_ans])
        typo_g, _, _ = score_single_line([qs_clean[i] for i in idx_clean_typo], [tc[i] for i in idx_clean_typo])
        a2_g, _, a2_u = score_single_line(qs_a2, ta)
        a2A_g, a2A_w, _ = score_single_line(qs_a2_ans, [ta[i] for i in idx_a2_ans])

        if has_ent:
            wb_m, wb_t = score_wb_line(qs_wb, out_w[mode])
            em_g, _, em_u = score_single_line(qs_e84, out_em[mode])
            ec_g, _, _ = score_single_line(qs_e84, out_ec[mode])
        else:
            wb_m, wb_t, em_g, ec_g, em_u = float("nan"), float("nan"), float("nan"), float("nan"), 0.0

        unk_avg = float(np.mean([ent_u, hop_u, a2_u]))
        row = {
            "src": src, "lens": lname, "mode": mode,
            "ent": ent_g, "proc": proc_g, "hop": hop_g, "hopA_g": hopA_g, "hopA_w": hopA_w,
            "typo": typo_g, "a2eq": a2_g, "a2A_g": a2A_g, "a2A_w": a2A_w,
            "wb_model": wb_m, "wb_true": wb_t, "e84_mm": em_g, "e84_ct": ec_g, "unk": unk_avg,
        }
        results_3a.append(row)
        wb_str = f"{wb_m:.2f}/{wb_t:.2f}" if has_ent else "    -    "
        em_str = f"{em_g:5.3f}" if has_ent else "  -  "
        ec_str = f"{ec_g:5.3f}" if has_ent else "  -  "
        print(f"{src:3d} {lname:16s} {mode:13s} | {ent_g:5.3f} {proc_g:5.3f} {hop_g:5.3f} {hopA_g:5.3f}/{hopA_w:5.3f} {typo_g:5.3f} {a2_g:5.3f} {a2A_g:5.3f}/{a2A_w:5.3f} {wb_str:>9s} {em_str} {ec_str} {unk_avg:4.2f}", flush=True)

with open(f"{OUT}/probe3a_zero_label.json", "w") as f:
    json.dump(results_3a, f, indent=2)
print(f"\n{green}Saved {OUT}/probe3a_zero_label.json{endc}", flush=True)
