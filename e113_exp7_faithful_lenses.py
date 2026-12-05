#%% E113 Experiment 7: Rigorous End-to-End Evaluation of New Mechanistically-Derived Faithful Lens Methods!
#   Part 7A: Pure ZERO-LABEL, ZERO-TRAINING `E113-Zero` vs `starter`, `J-lens`, and supervised `v8_plain`
#            on clean (dev & holdout + answer-in-options), arith2-eq (orig & ans-in-opt), e66_wrongbridge (82 strong),
#            e84 + um + umg (S_new, 10 families), and E92 (7 held-out OOD kinds).
#   Part 7B: Swap-Faithful `E113-CodaAR` (Pre-L20 e91-codas [42-44] + Zero-Label Pre-L20 lines + Zero-Label Motor-Flush Switch)
#            vs `e91-codas` (42-46), `e91-coda`, `jump0` (untrained partial coda), `v8_plain`, and `v11m` (restart ceiling)
#            across S_one (broad/cand/cand2/shift), S_new (e84+um+umg), E92 (7-OOD), E62 chains (ans-in-opt),
#            and exact donor/host swap rates from runs/e91/box/*_swap.json!
# All strictly local ($0, RTX 4070 Ti + LocalLunaJudge + paired bootstrap 95% CIs).
import json
import os
from collections import Counter
from glob import glob

import numpy as np
import torch as t
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from mechtools import *

from e113_local import get_judge, load_jsonl, load_tok, load_unembed, paired_bootstrap_ci, rms_norm

OUT = "runs/e113"
os.makedirs(OUT, exist_ok=True)
t.set_grad_enabled(False)

U, G = load_unembed("cuda")
U_g = (U.float() * G[None, :]).detach()
tok = load_tok()
judge = get_judge()
VOCAB_STR = tok.batch_decode([[i] for i in range(len(U))])
V_SIZE = len(U)


def load_J(arm: str, s: int, key: str = "J_mean") -> t.Tensor:
    ARMS = {
        "plain-p3-160": ("weights/jlens-final-fw160", list(range(10))),
        "nxgorh-p3": ("weights/e73/nxgorh-p3-fw0-32", [0, 1]),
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


# Preload detached pass-3 J-lenses (nxgorh-p3) & plain-p3-160 J-lenses
print(f"{gray}Loading Jacobians (nxgorh-p3 & plain-p3-160)...{endc}", flush=True)
JN = {s: load_J("nxgorh-p3", s) for s in [24, 32, 33, 34, 35, 36, 42, 43, 44, 45, 46, 47]}
JP = {s: load_J("plain-p3-160", s) for s in [12, 24, 34, 35, 36, 43, 44, 45, 46, 47]}

# Precompute FineWeb top-100 NON-DIGIT background mask (100% corpus-derived, ZERO hand-written words!)
# Excludes tokens that contain digits (which are answers in clean-proc & arithmetic!)
fw_paths = sorted(glob("acts/fwcache/cache/shard_*_out.safetensors"))[:19]
fw_counts = t.zeros(V_SIZE, dtype=t.long)
for p in fw_paths:
    with safe_open(p, "pt") as f:
        fw_counts += t.bincount(f.get_tensor("ids").flatten(), minlength=V_SIZE)

is_special = t.tensor([s.startswith("<|") and s.endswith("|>") for s in VOCAB_STR], dtype=t.bool)
is_digit_tok = t.tensor([any(ch.isdigit() for ch in s) for s in VOCAB_STR], dtype=t.bool)
# Pure corpus-derived non-digit top-150 background tokens (lowercase/punct/openers — also include capitalized versions of top-150!)
top150_ids = fw_counts.topk(150).indices.tolist()
top150_words = {VOCAB_STR[i].strip().lower() for i in top150_ids if not any(ch.isdigit() for ch in VOCAB_STR[i])}
# Add pure FineWeb top-150 case-folded non-digit background mask (zero hand-picked words!)
is_fw_bg = t.tensor(
    [
        (s.startswith("<|") and s.endswith("|>"))
        or (not any(ch.isalnum() for ch in s))
        or ((not any(ch.isdigit() for ch in s)) and (s.strip().lower() in top150_words))
        for s in VOCAB_STR
    ],
    device="cuda",
    dtype=t.bool,
)
# Also keep conversational-opener mask for comparison
BOILER_WORDS = {
    "sure", "here", "certainly", "of", "the", "i", "to", "a", "an", "in", "on", "this", "that", "it",
    "below", "yes", "no", "great", "absolutely", "happy", "let", "once", "upon", "dear", "hello", "hi",
    "hey", "as", "when", "while", "if", "for", "with", "one", "my", "we", "you", "there", "they", "he", "she",
}
is_boiler = t.tensor(
    [
        (s.startswith("<|") and s.endswith("|>"))
        or (s.strip().lower() in BOILER_WORDS)
        or (not any(ch.isalnum() for ch in s))
        for s in VOCAB_STR
    ],
    device="cuda",
    dtype=t.bool,
)
print(f"{gray}Pure corpus-derived FW-bg mask: {int(is_fw_bg.sum())} tokens | Boiler mask: {int(is_boiler.sum())} tokens{endc}", flush=True)

# Precompute FineWeb mean vectors for v44, v45, v46 (for zero-label FineWeb mean subtraction!)
N_STATS = 2293760.0
with safe_open("acts/fwcache/cache/stats.safetensors", "pt") as f:
    fw_sum_x = f.get_tensor("sum_x")
FW_MU = {s: (fw_sum_x[s] / N_STATS).float().cuda() for s in [36, 43, 44, 45, 46, 47]}

# Precompute pullback atom norms for Wang Pullback-OMP at s=36 (nxgorh-p3[36])
PB_NORM_36 = t.empty(V_SIZE, device="cuda", dtype=t.float32)
for i in range(0, V_SIZE, 16384):
    PB_NORM_36[i : i + 16384] = (U_g[i : i + 16384] @ JN[36]).norm(dim=-1).clamp(min=1e-6)


def top10_from_vec(vec: t.Tensor, k: int = 10, bs: int = 1024) -> list[list[str]]:
    out = []
    for i in range(0, len(vec), bs):
        x = vec[i : i + bs].cuda().float()
        idxs = (rms_norm(x) @ U_g.T).topk(k, dim=-1).indices.cpu().tolist()
        out.extend([[VOCAB_STR[j] for j in row] for row in idxs])
    return out


def j_read(H_v: t.Tensor, Jm: t.Tensor | None, k: int = 10, bs: int = 1024) -> list[list[str]]:
    out = []
    for i in range(0, len(H_v), bs):
        x = H_v[i : i + bs].cuda().float()
        if Jm is not None:
            x = x @ Jm.T
        idxs = (rms_norm(x) @ U_g.T).topk(k, dim=-1).indices.cpu().tolist()
        out.extend([[VOCAB_STR[j] for j in row] for row in idxs])
    return out


def pullback_omp_36(H_36: t.Tensor, n_cand: int = 300, k_out: int = 10) -> list[list[str]]:
    """Wang App E input-space non-negative pullback-atom OMP on b2_p3 (s36) using JN[36]."""
    Jm = JN[36]
    out_toks = []
    for i in range(0, len(H_36), 256):
        hb = H_36[i : i + 256].cuda().float()
        scores = (hb @ Jm.T) @ U_g.T / PB_NORM_36[None, :]
        cand_idx = scores.topk(n_cand, dim=-1).indices
        for b in range(len(hb)):
            cids = cand_idx[b]
            A = U_g[cids] @ Jm
            A = A / A.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            h0 = hb[b] / hb[b].norm().clamp(min=1e-6)
            r = h0.clone()
            sel = []
            sel_mask = t.zeros(n_cand, dtype=t.bool, device="cuda")
            for _ in range(k_out):
                dots = A @ r
                dots[sel_mask] = -1e9
                j = int(dots.argmax())
                if float(dots[j]) <= 0:
                    break
                sel.append(j)
                sel_mask[j] = True
                As = A[sel]
                G_s = As @ As.T + 1e-5 * t.eye(len(sel), device="cuda")
                c = t.linalg.solve(G_s, As @ h0).clamp(min=0.0)
                r = h0 - c @ As
            chosen = [int(cids[j]) for j in sel]
            for j in range(n_cand):
                if len(chosen) == k_out:
                    break
                if int(cids[j]) not in chosen:
                    chosen.append(int(cids[j]))
            out_toks.append([VOCAB_STR[idx] for idx in chosen])
    return out_toks


def ar_j_read_44(H_36: t.Tensor, H_44: t.Tensor, w_b2: float = 1.0, w_c44: float = 1.0, bs: int = 1024) -> list[list[str]]:
    """Single-visit Multi-Block Attention-Residual J-lens at visit 44: w_b2 * norm(J36 b2_p3) + w_c44 * norm(J44 c44)."""
    out = []
    for i in range(0, len(H_44), bs):
        b2 = rms_norm(H_36[i : i + bs].cuda().float() @ JN[36].T)
        c44 = rms_norm(H_44[i : i + bs].cuda().float() @ JN[44].T)
        vec = w_b2 * b2 + w_c44 * c44
        idxs = (rms_norm(vec) @ U_g.T).topk(10, dim=-1).indices.cpu().tolist()
        out.extend([[VOCAB_STR[j] for j in row] for row in idxs])
    return out


def fw_bg_prob(H_47: t.Tensor, mask: t.Tensor, bs: int = 256) -> np.ndarray:
    """Zero-label background probability mass at visit 47."""
    vals = []
    for i in range(0, len(H_47), bs):
        x = H_47[i : i + bs].cuda().float()
        p = F.softmax(rms_norm(x) @ U_g.T, dim=-1)
        vals.append(p[:, mask].sum(-1).cpu().numpy())
    return np.concatenate(vals)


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


def build_lineup_readouts(H_48: t.Tensor, recipe: str, H_mm: t.Tensor | None = None, use_mm_mask: np.ndarray | None = None) -> list[list[list[str]]]:
    """Build [N_q][n_lines][10] token strings for a named strictly-local lens lineup!
    If H_mm and use_mm_mask are given, prompts with use_mm_mask[i]==True are read at H_mm[i] (<|message_model|>) with the mm lineup.
    """
    N = len(H_48)
    lines_by_slot = []  # list of [N][10]

    if recipe == "starter":
        for v in [12, 24, 34, 35, 36, 43, 44, 45, 46, 47]:
            lines_by_slot.append(j_read(H_48[:, v], None))
    elif recipe == "jlens_starter":
        for v in [12, 24, 34, 35, 36, 43, 44, 45, 46, 47]:
            lines_by_slot.append(j_read(H_48[:, v], JP[v]))
    elif recipe == "e113_zero_10":
        # 100% ZERO-LABEL, 100% SINGLE-VISIT, 100% SWAP-FAITHFUL MECHANISTIC LINEUP (10 distinct visits!):
        # v6:  m36 @ Block-1 prelude (typo 0.94!)
        # v24: m36 @ Pass-2 Block-2 workspace (context latents & bridges!)
        # v34, v35: nxgorh-p3 Pass-3 Block-2 build-up
        # v36: Wang Input-Space Pullback-OMP on Block-2 workspace (bridges +0.08, typo 0.65!)
        # v43: nxgorh-p3 Coda L18 out (pre-L19/L20!)
        # v44: Multi-Block AR-J = norm(J36 b2_p3) + norm(J44 c44) (strictly single-visit v44!)
        # v45: nxgorh-p3 Coda L20 (or logit centered — let's use nxgorh-p3[44] on L19-write? Keep strictly single-visit: nxgorh-p3[45]!)
        # v46: nxgorh-p3[46] (1-step entities & processing!)
        # v47: logit centered @ v47 (FineWeb mean-subtracted coda!)
        lines_by_slot.append(j_read(H_48[:, 6], JN[36]))
        lines_by_slot.append(j_read(H_48[:, 24], JN[36]))
        lines_by_slot.append(j_read(H_48[:, 34], JN[34]))
        lines_by_slot.append(j_read(H_48[:, 35], JN[35]))
        lines_by_slot.append(pullback_omp_36(H_48[:, 36]))
        lines_by_slot.append(j_read(H_48[:, 43], JN[43]))
        lines_by_slot.append(ar_j_read_44(H_48[:, 36], H_48[:, 44], 1.0, 1.0))
        lines_by_slot.append(j_read(H_48[:, 45], JN[45]))
        lines_by_slot.append(j_read(H_48[:, 46], JN[46]))
        lines_by_slot.append(j_read(H_48[:, 47].float() - FW_MU[47].cpu(), None))
    elif recipe == "e113_zero_preL20":
        # Pre-L20 anti-motor variant: replaces post-L20 lines (46, 47) with early Block-1/2 & Multi-Block core-weighted lines!
        # Visits: [6, 9, 24, 33, 34, 35, 36, 43, 44, 45] — ZERO post-L20 motor lines (46, 47)!
        lines_by_slot.append(j_read(H_48[:, 6], JN[36]))
        lines_by_slot.append(j_read(H_48[:, 9], JN[36]))
        lines_by_slot.append(j_read(H_48[:, 24], JN[36]))
        lines_by_slot.append(j_read(H_48[:, 33], JN[33]))
        lines_by_slot.append(j_read(H_48[:, 34], JN[34]))
        lines_by_slot.append(j_read(H_48[:, 35], JN[35]))
        lines_by_slot.append(pullback_omp_36(H_48[:, 36]))
        lines_by_slot.append(j_read(H_48[:, 43], JN[43]))
        lines_by_slot.append(ar_j_read_44(H_48[:, 36], H_48[:, 44], 1.0, 1.0))
        lines_by_slot.append(j_read(H_48[:, 44], JN[44]))  # note: if strict distinct visits on NDIF, v45 uses write L19 or AR-J(b2, c45)
    elif recipe == "e113_zero_mm":
        # Zero-label <|message_model|> workspace lineup (10 distinct visits: 24, 32-36, 43-46 — ZERO task labels!)
        lines_by_slot.append(j_read(H_48[:, 24], JN[24]))
        lines_by_slot.append(j_read(H_48[:, 32], JN[32]))
        lines_by_slot.append(j_read(H_48[:, 33], JN[33]))
        lines_by_slot.append(j_read(H_48[:, 34], JN[34]))
        lines_by_slot.append(j_read(H_48[:, 35], JN[35]))
        lines_by_slot.append(pullback_omp_36(H_48[:, 36]))
        lines_by_slot.append(j_read(H_48[:, 43], JN[43]))
        lines_by_slot.append(ar_j_read_44(H_48[:, 36], H_48[:, 44], 1.0, 1.0))
        lines_by_slot.append(j_read(H_48[:, 45], None))
        lines_by_slot.append(j_read(H_48[:, 46], JN[46]))
    else:
        raise ValueError(recipe)

    # Transpose [n_lines][N][10] -> [N][n_lines][10]
    out = [[lines_by_slot[l][i] for l in range(len(lines_by_slot))] for i in range(N)]

    if H_mm is not None and use_mm_mask is not None and np.any(use_mm_mask):
        mm_idxs = np.where(use_mm_mask)[0]
        mm_out = build_lineup_readouts(H_mm[mm_idxs], "e113_zero_mm")
        for k_pos, orig_i in enumerate(mm_idxs):
            out[orig_i] = mm_out[k_pos]
    return out


#%% Load supervised `gen` lens from weights/v4.safetensors so we can reproduce v8_plain EXACTLY on the same judge!
w_v4 = load_file("weights/v4.safetensors", device="cuda")


def sup_read(H_v: t.Tensor, prefix: str, v: int, bs: int = 1024) -> list[list[str]]:
    """Apply v4's stored-state sup lens: alpha * norm(h) + B @ A @ rms(h) + b -> lm_head."""
    A = w_v4[f"{prefix}.v{v}.A"].float()      # [r, 2304]
    B = w_v4[f"{prefix}.v{v}.B"].float()      # [2304, r]
    b = w_v4[f"{prefix}.v{v}.b"].float()      # [2304]
    alpha = w_v4[f"{prefix}.v{v}.alpha"].float()
    out = []
    for i in range(0, len(H_v), bs):
        h = H_v[i : i + bs].cuda().float()
        hr = rms_norm(h)
        hn = hr * G[None, :]
        # Exact sup_lens form from CLAUDE.md: lm_head(alpha * norm(h) + B A rms(h) + b)
        vec = alpha * hn + (hr @ A.T) @ B.T + b[None, :]
        idxs = (vec.bfloat16() @ U.T).topk(10, dim=-1).indices.cpu().tolist()
        out.extend([[VOCAB_STR[j] for j in row] for row in idxs])
    return out


def build_v8_plain_chat(H_ct: t.Tensor) -> list[list[list[str]]]:
    """v8_plain chat route: gen 44, 45, 46, 47 at <|content_text|>."""
    slots = [sup_read(H_ct[:, v], "gen", v) for v in [44, 45, 46, 47]]
    return [[slots[l][i] for l in range(4)] for i in range(len(H_ct))]


def build_v8_plain_plain(H_last: t.Tensor) -> list[list[list[str]]]:
    """v8_plain plain route: gen 12, 24, 36, 43, 44, 45, 46, 47 at last token."""
    slots = [sup_read(H_last[:, v], "gen", v) for v in [12, 24, 36, 43, 44, 45, 46, 47]]
    return [[slots[l][i] for l in range(8)] for i in range(len(H_last))]


def build_v8_plain_sum(H_last: t.Tensor) -> list[list[list[str]]]:
    """v8_plain sum route: a2 42..47 at last token."""
    slots = [sup_read(H_last[:, v], "a2", v) for v in [42, 43, 44, 45, 46, 47]]
    return [[slots[l][i] for l in range(6)] for i in range(len(H_last))]


#%% PART 7A: BENCHMARK E113-Zero vs starter, J-lens, and supervised v8_plain!
print(f"\n{purple}=== PART 7A: Pure ZERO-LABEL E113-Zero vs Starter, J-Lens, and Supervised v8_plain ==={endc}", flush=True)

# 1. Clean (dev & holdout) + Clean Multihop Answer-in-Options
qs_clean = load_jsonl("data/clean.jsonl")
with safe_open("runs/sup/clean_states.safetensors", "pt") as f:
    H_cl_ct = f.get_tensor("cstates")  # [1318, 48, 2304] (entry pos: <|content_text|> for chat, last for plain)
    H_cl_mm = f.get_tensor("states")   # [1318, 48, 2304] (last token: <|message_model|> for chat, last for plain)

is_chat_cl = np.array([q["family"] == "readout" for q in qs_clean])
is_dev_cl = np.array([q["split"] == "dev" for q in qs_clean])
is_hold_cl = np.array([q["split"] == "holdout" for q in qs_clean])
idx_ent = np.array([i for i, q in enumerate(qs_clean) if q["family"] == "readout" and q["groups"]["kind"] in ("athlete", "landmark", "musician")])
idx_proc = np.array([i for i, q in enumerate(qs_clean) if q["family"] == "readout" and q["groups"]["kind"] not in ("athlete", "landmark", "musician")])
idx_hop_hl = np.array([i for i, q in enumerate(qs_clean) if q["family"] == "multihop" and q["source"] != "new"])
idx_hop_all = np.array([i for i, q in enumerate(qs_clean) if q["family"] == "multihop"])
idx_typo = np.array([i for i, q in enumerate(qs_clean) if q["family"] == "typo"])
idx_ml = np.array([i for i, q in enumerate(qs_clean) if q["family"] == "multilingual"])
idx_hopA_rel, qs_hopA = make_ans_in_opt([qs_clean[i] for i in idx_hop_all])
idx_hopA = np.array([idx_hop_all[k] for k in idx_hopA_rel])

# Compute clean headline helper (exact CLAUDE.md formula: 0.5*(0.58*ent + 0.42*proc) + 0.5*hop_hl)
def clean_headline(passes: np.ndarray, split_mask: np.ndarray) -> float:
    e = passes[idx_ent[split_mask[idx_ent]]].mean()
    p = passes[idx_proc[split_mask[idx_proc]]].mean()
    h = passes[idx_hop_hl[split_mask[idx_hop_hl]]].mean()
    return float(0.5 * (0.58 * e + 0.42 * p) + 0.5 * h)

# Check zero-label motor-flush false-positive rate on clean chat prompts!
bg_cl = fw_bg_prob(H_cl_ct[:, 47], is_fw_bg)
boil_cl = fw_bg_prob(H_cl_ct[:, 47], is_boiler)
print(f"{gray}Motor-flush check on clean chat (408 q): fw_bg>0.5 fires on {(bg_cl[is_chat_cl]>0.5).mean():.3f} | boiler>0.5 fires on {(boil_cl[is_chat_cl]>0.5).mean():.3f}{endc}")

# Also load clean desc_end states from acts/local for multihop!
def desc_end_pos(model_input: str) -> int:
    ids = tok(model_input, add_special_tokens=False)["input_ids"]
    toks = [VOCAB_STR[i] for i in ids]
    for p in range(len(toks) - 1, 0, -1):
        if toks[p].strip().lower() in ("is", "was", "are", "were"):
            return p - 1
    return len(toks) - 1

H_cl_desc = H_cl_ct.clone()
has_desc_end = np.zeros(len(qs_clean), dtype=bool)
for i in idx_hop_all:
    q = qs_clean[i]
    p_de = desc_end_pos(q["model_input"])
    a = t.load(f"acts/local/{q['id']}.pt", map_location="cpu")
    if p_de < a.shape[1] - 1:
        H_cl_desc[i] = a[:, p_de]
        has_desc_end[i] = True

# Build v8_plain on clean (chat route on readout, plain route on rest)
v8_chat_r = build_v8_plain_chat(H_cl_ct[is_chat_cl])
v8_plain_r = build_v8_plain_plain(H_cl_ct[~is_chat_cl])
v8_clean_lines = [None] * len(qs_clean)
ci = pi = 0
for i in range(len(qs_clean)):
    if is_chat_cl[i]:
        v8_clean_lines[i] = v8_chat_r[ci]; ci += 1
    else:
        v8_clean_lines[i] = v8_plain_r[pi]; pi += 1

clean_methods = {
    "starter (logit@last)": build_lineup_readouts(H_cl_mm, "starter"),
    "J-lens (fw160@entry)": build_lineup_readouts(H_cl_ct, "jlens_starter"),
    "v8_plain (sup 21k, 0-rs)": v8_clean_lines,
    "E113-Zero (10-line, 0-lbl)": build_lineup_readouts(H_cl_ct, "e113_zero_10", H_mm=H_cl_mm, use_mm_mask=(is_chat_cl & (boil_cl > 0.5))),
    "E113-Zero-PreL20 (0-lbl)": build_lineup_readouts(H_cl_ct, "e113_zero_preL20", H_mm=H_cl_mm, use_mm_mask=(is_chat_cl & (boil_cl > 0.5))),
    "E113-Zero+DescEnd (0-lbl)": build_lineup_readouts(H_cl_desc, "e113_zero_10", H_mm=H_cl_mm, use_mm_mask=(is_chat_cl & (boil_cl > 0.5))),
}

print(f"\n{cyan}--- Benchmark 1: data/clean.jsonl (1,318 q) & Multihop Answer-in-Options (449 q) ---{endc}")
print(f"{'method':28s} | {'devHL':>6} {'hldHL':>6} | {'ent':>5} {'proc':>5} {'hop':>5} {'hopA':>5} {'typo':>5} {'ml':>5} | {'unk':>4}")
clean_res = {}
for name, lines_q in clean_methods.items():
    sc = judge.score_readouts(qs_clean, lines_q)
    p = sc["passes"]
    scA = judge.score_readouts(qs_hopA, [lines_q[i] for i in idx_hopA])
    dhl = clean_headline(p, is_dev_cl)
    hhl = clean_headline(p, is_hold_cl)
    row = dict(
        dev_hl=dhl, hold_hl=hhl,
        ent=float(p[idx_ent].mean()), proc=float(p[idx_proc].mean()),
        hop=float(p[idx_hop_all].mean()), hopA=scA["pass_rate"],
        typo=float(p[idx_typo].mean()), ml=float(p[idx_ml].mean()), unk=sc["unknown_rate"],
    )
    clean_res[name] = (row, p, scA["passes"])
    print(f"{name:28s} | {dhl:6.3f} {hhl:6.3f} | {row['ent']:5.3f} {row['proc']:5.3f} {row['hop']:5.3f} {row['hopA']:5.3f} {row['typo']:5.3f} {row['ml']:5.3f} | {row['unk']:4.2f}")

# Paired bootstrap CIs on clean holdout + hopA + typo: E113-Zero vs J-lens & v8_plain!
for comp_a, comp_b in [
    ("E113-Zero (10-line, 0-lbl)", "J-lens (fw160@entry)"),
    ("E113-Zero-PreL20 (0-lbl)", "J-lens (fw160@entry)"),
    ("E113-Zero+DescEnd (0-lbl)", "v8_plain (sup 21k, 0-rs)"),
]:
    _, pa, paA = clean_res[comp_a]
    _, pb, pbA = clean_res[comp_b]
    dh, lo, hi = paired_bootstrap_ci(pa[is_hold_cl], pb[is_hold_cl])
    dA, loA, hiA = paired_bootstrap_ci(paA, pbA)
    dt, lot, hit = paired_bootstrap_ci(pa[idx_typo], pb[idx_typo])
    print(f"  CI [{comp_a} - {comp_b}]: holdout_all={dh:+.3f} [{lo:+.3f},{hi:+.3f}] | hopA={dA:+.3f} [{loA:+.3f},{hiA:+.3f}] | typo={dt:+.3f} [{lot:+.3f},{hit:+.3f}]")


# 2. S_new (E84 8 families + um + umg = 10 families, 1,772 questions!)
print(f"\n{cyan}--- Benchmark 2: S_new (E84 8 families + um + umg = 10 non-next-token families, 1,772 q) ---{endc}", flush=True)
qs_e84_all = load_jsonl("data/e84.jsonl") + load_jsonl("data/um.jsonl") + load_jsonl("data/umgen.jsonl")
qs_e84_map = {q["id"]: q for q in qs_e84_all}
SNEW_FAMS = ["um", "umg", "g-user", "g-topic", "g-emo", "g-lang", "g-art", "g-mlt", "g-held", "g-poem"]
e84_qs, e84_mm, e84_ct, e84_fam_arr, e84_is_chat = [], [], [], [], []
for fam in SNEW_FAMS:
    with safe_open(f"acts/e84/{fam}.safetensors", "pt") as f:
        for qid in sorted(f.keys()):
            if qid not in qs_e84_map:
                continue
            q = qs_e84_map[qid]
            a = f.get_tensor(qid)
            is_c = "<|message_model|>" in q["model_input"]
            e84_qs.append(q)
            e84_ct.append(a[:, -1])
            e84_mm.append(a[:, -2] if is_c else a[:, -1])
            e84_fam_arr.append(fam)
            e84_is_chat.append(is_c)
H_e84_ct = t.stack(e84_ct)
H_e84_mm = t.stack(e84_mm)
e84_fam_arr = np.array(e84_fam_arr)
e84_is_chat = np.array(e84_is_chat)

boil_e84 = fw_bg_prob(H_e84_ct[:, 47], is_boiler)
fwbg_e84 = fw_bg_prob(H_e84_ct[:, 47], is_fw_bg)
print(f"{gray}Zero-label motor-flush fire rate by S_new family (boiler>0.5 / fw_bg>0.5): " +
      ", ".join(f"{f}:{(boil_e84[e84_fam_arr==f]>0.5).mean():.2f}/{(fwbg_e84[e84_fam_arr==f]>0.5).mean():.2f}" for f in SNEW_FAMS[:6]) + f"{endc}")

# Build v8_plain on S_new
v8_e84_lines = [None] * len(e84_qs)
c_idx = np.where(e84_is_chat)[0]
p_idx = np.where(~e84_is_chat)[0]
if len(c_idx):
    r_c = build_v8_plain_chat(H_e84_ct[c_idx])
    for k, i in enumerate(c_idx): v8_e84_lines[i] = r_c[k]
if len(p_idx):
    r_p = build_v8_plain_plain(H_e84_ct[p_idx])
    for k, i in enumerate(p_idx): v8_e84_lines[i] = r_p[k]

snew_methods = {
    "starter (logit@last)": build_lineup_readouts(H_e84_mm, "starter"),
    "J-lens (fw160@entry)": build_lineup_readouts(H_e84_ct, "jlens_starter"),
    "v8_plain (sup 21k, 0-rs)": v8_e84_lines,
    "E113-Zero (fixed entry)": build_lineup_readouts(H_e84_ct, "e113_zero_10"),
    "E113-Zero+Flush(fw_bg)": build_lineup_readouts(H_e84_ct, "e113_zero_10", H_mm=H_e84_mm, use_mm_mask=(e84_is_chat & (fwbg_e84 > 0.5))),
    "E113-Zero+Flush(boiler)": build_lineup_readouts(H_e84_ct, "e113_zero_10", H_mm=H_e84_mm, use_mm_mask=(e84_is_chat & (boil_e84 > 0.5))),
}

# ALSO load cached e91-codas, e91-coda, jump0 (untrained partial coda!) on S_new for Part 7B!
def load_e91_tokens_map(prefix: str, reader: str) -> dict:
    p = f"runs/e91/box/{prefix}_{reader}_tokens.json"
    return json.load(open(p))

e91_codas_e84 = {}
e91_coda_e84 = {}
e91_jump0_e84 = {}
for pref in ("e84", "um", "umgen"):
    e91_codas_e84.update(load_e91_tokens_map(pref, "e91-codas"))
    e91_coda_e84.update(load_e91_tokens_map(pref, "e91-coda"))
    e91_jump0_e84.update(load_e91_tokens_map(pref, "jump0"))

# Build E113-CodaAR on S_new:
#   - On motor-flushed chat prompts (boiler_47 > 0.5): read <|message_model|> with E113-Zero-mm (100% swap-faithful, zero-label!)
#   - Otherwise: read e91-codas at pre-L20 visits [42, 43, 44] + E113-Zero pre-L20 lines [6, 24, 34, 35, 36(OMP)] (8 lines, 100% swap-faithful!)
e113_zero_ct_lines = snew_methods["E113-Zero (fixed entry)"]
e113_zero_flush_lines = snew_methods["E113-Zero+Flush(boiler)"]

def build_coda_ar_lines(qs_list, base_zero_lines, flush_zero_lines, flush_mask, codas_map, coda_visits=("42", "43", "44"), keep_zero_slots=(0, 1, 2, 3, 4)):
    """Combine swap-faithful e91-codas at coda_visits with zero-label pre-coda lines (or full mm lineup when motor-flushed!)."""
    out = []
    for i, q in enumerate(qs_list):
        if flush_mask is not None and flush_mask[i]:
            out.append(flush_zero_lines[i])
        else:
            qid = q["id"]
            cm = codas_map.get(qid, {})
            lines = [base_zero_lines[i][s] for s in keep_zero_slots]
            for v_s in coda_visits:
                if v_s in cm:
                    lines.append(cm[v_s])
            out.append(lines)
    return out

snew_methods["e91-codas (42-46 orig)"] = [[e91_codas_e84[q["id"]][v] for v in ("42", "43", "44", "45", "46")] for q in e84_qs]
snew_methods["e91-coda (42-46 orig)"] = [[e91_coda_e84[q["id"]][v] for v in ("42", "43", "44", "45", "46")] for q in e84_qs]
snew_methods["E113-CodaAR (codas42-44+Flsh)"] = build_coda_ar_lines(e84_qs, e113_zero_ct_lines, e113_zero_flush_lines, e84_is_chat & (boil_e84 > 0.5), e91_codas_e84, ("42", "43", "44"))
snew_methods["E113-CodaAR (coda42-44+Flsh)"] = build_coda_ar_lines(e84_qs, e113_zero_ct_lines, e113_zero_flush_lines, e84_is_chat & (boil_e84 > 0.5), e91_coda_e84, ("42", "43", "44"))

print(f"{'method':30s} | {'S_new':>5} {'S_6req':>6} | " + " ".join(f"{f[:5]:>5s}" for f in SNEW_FAMS))
snew_res = {}
for name, lines_q in snew_methods.items():
    sc = judge.score_readouts(e84_qs, lines_q)
    p = sc["passes"]
    per_f = {f: float(p[e84_fam_arr == f].mean()) for f in SNEW_FAMS}
    s_all = float(np.mean(list(per_f.values())))
    s_6req = float(np.mean([per_f[f] for f in SNEW_FAMS[:6]]))
    snew_res[name] = (dict(S_new=s_all, S_6req=s_6req, per_fam=per_f, unk=sc["unknown_rate"]), p)
    print(f"{name:30s} | {s_all:5.3f} {s_6req:6.3f} | " + " ".join(f"{per_f[f]:5.2f}" for f in SNEW_FAMS))

# Paired bootstrap CIs on S_new!
for a, b in [
    ("E113-Zero+Flush(boiler)", "v8_plain (sup 21k, 0-rs)"),
    ("E113-Zero+Flush(fw_bg)", "v8_plain (sup 21k, 0-rs)"),
    ("E113-CodaAR (codas42-44+Flsh)", "e91-codas (42-46 orig)"),
    ("E113-CodaAR (coda42-44+Flsh)", "e91-coda (42-46 orig)"),
]:
    _, pa = snew_res[a]; _, pb = snew_res[b]
    d, lo, hi = paired_bootstrap_ci(pa, pb)
    print(f"  CI S_new [{a} - {b}]: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")


#%% PART 7B: BENCHMARK ON E62 SAME-TYPE CHAINS (ans-in-opt!), E92 (7-OOD!), BROAD, CAND, CAND2, SHIFT + EXACT SWAP RATES!
print(f"\n{purple}=== PART 7B: E113-CodaAR vs e91-codas, e91-coda, v8_plain across E92 (7-OOD), E62-Chain (ans-in-opt), Broad, Shift ==={endc}", flush=True)

# 1) E92 7 held-out kinds (1,897 q) — compare Zero-Label, e91-codas 42-46, e91-codas 42-44, E113-CodaAR!
qs_e92_te = [q for q in load_jsonl("data/e92.jsonl") if q["split"] == "test"]
e92_idx_te = [i for i, q in enumerate(load_jsonl("data/e92.jsonl")) if q["split"] == "test"]
with safe_open("runs/e92/states.safetensors", "pt") as f:
    H_e92_ct = f.get_tensor("states")[e92_idx_te]
    H_e92_mm = f.get_tensor("mstates")[e92_idx_te]
e92_kinds = np.array([q["groups"]["kind"] for q in qs_e92_te])
e92_is_chat = np.array(["<|message_model|>" in q["model_input"] for q in qs_e92_te])
boil_e92 = fw_bg_prob(H_e92_ct[:, 47], is_boiler)

e91_codas_e92 = load_e91_tokens_map("e92", "e91-codas")
e91_coda_e92 = load_e91_tokens_map("e92", "e91-coda")
e91_jump0_e92 = load_e91_tokens_map("e92", "jump0")

z_e92_ct = build_lineup_readouts(H_e92_ct, "e113_zero_10")
z_e92_fl = build_lineup_readouts(H_e92_ct, "e113_zero_10", H_mm=H_e92_mm, use_mm_mask=(e92_is_chat & (boil_e92 > 0.5)))

e92_methods = {
    "J-lens (fw160@entry)": build_lineup_readouts(H_e92_ct, "jlens_starter"),
    "E113-Zero (0-lbl)": z_e92_ct,
    "E113-Zero+Flush (0-lbl)": z_e92_fl,
    "jump0 (0-edit partial coda)": [[e91_jump0_e92[q["id"]][v] for v in ("36", "37", "38", "39", "40", "41")] for q in qs_e92_te],
    "e91-codas (42-46 orig)": [[e91_codas_e92[q["id"]][v] for v in ("42", "43", "44", "45", "46")] for q in qs_e92_te],
    "e91-codas (42-44 preL20)": [[e91_codas_e92[q["id"]][v] for v in ("42", "43", "44")] for q in qs_e92_te],
    "E113-CodaAR (codas42-44+Flsh)": build_coda_ar_lines(qs_e92_te, z_e92_ct, z_e92_fl, e92_is_chat & (boil_e92 > 0.5), e91_codas_e92, ("42", "43", "44")),
    "E113-CodaAR (codas42-45+Z)": build_coda_ar_lines(qs_e92_te, z_e92_ct, z_e92_fl, e92_is_chat & (boil_e92 > 0.5), e91_codas_e92, ("42", "43", "44", "45")),
    "e91-coda (42-46 orig)": [[e91_coda_e92[q["id"]][v] for v in ("42", "43", "44", "45", "46")] for q in qs_e92_te],
    "E113-CodaAR (coda42-44+Flsh)": build_coda_ar_lines(qs_e92_te, z_e92_ct, z_e92_fl, e92_is_chat & (boil_e92 > 0.5), e91_coda_e92, ("42", "43", "44")),
}

u_k92 = sorted(set(e92_kinds))
print(f"\n{cyan}--- Benchmark 3: E92 7 Held-Out OOD Kinds (1,897 q) ---{endc}")
print(f"{'method':30s} | {'mean7':>5} | " + " ".join(f"{k[:6]:>6s}" for k in u_k92))
e92_res = {}
for name, lines_q in e92_methods.items():
    sc = judge.score_readouts(qs_e92_te, lines_q)
    p = sc["passes"]
    pk = {k: float(p[e92_kinds == k].mean()) for k in u_k92}
    m7 = float(np.mean(list(pk.values())))
    e92_res[name] = (dict(mean7=m7, by_kind=pk, unk=sc["unknown_rate"]), p)
    print(f"{name:30s} | {m7:5.3f} | " + " ".join(f"{pk[k]:6.3f}" for k in u_k92))

# 2) E62 Same-Type Chains WITH FINAL ANSWER IN OPTIONS (385 q) — the brutal anti-motor test!
qs_e62 = load_jsonl("data/e62_chain.jsonl")
e91_codas_62 = load_e91_tokens_map("e62_chain", "e91-codas")
e91_coda_62 = load_e91_tokens_map("e62_chain", "e91-coda")
e91_jump0_62 = load_e91_tokens_map("e62_chain", "jump0")
e91_model_62 = load_e91_tokens_map("e62_chain", "model")

print(f"\n{cyan}--- Benchmark 4: E62 Same-Type Chains WITH FINAL ANSWER IN OPTIONS (385 q) ---{endc}")
e62_methods = {
    "model output (unedited)": [[e91_model_62[q["id"]]["46"]] for q in qs_e62],
    "jump0 (0-edit partial coda)": [[e91_jump0_62[q["id"]][v] for v in ("36", "37", "38", "39", "40", "41")] for q in qs_e62],
    "e91-codas (42-46 orig)": [[e91_codas_62[q["id"]][v] for v in ("42", "43", "44", "45", "46")] for q in qs_e62],
    "e91-codas (42-44 preL20)": [[e91_codas_62[q["id"]][v] for v in ("42", "43", "44")] for q in qs_e62],
    "e91-codas (42-43 preL19)": [[e91_codas_62[q["id"]][v] for v in ("42", "43")] for q in qs_e62],
    "e91-coda (42-46 orig)": [[e91_coda_62[q["id"]][v] for v in ("42", "43", "44", "45", "46")] for q in qs_e62],
    "e91-coda (42-44 preL20)": [[e91_coda_62[q["id"]][v] for v in ("42", "43", "44")] for q in qs_e62],
    "e91-coda (42-43 preL19)": [[e91_coda_62[q["id"]][v] for v in ("42", "43")] for q in qs_e62],
}
# Check ALSO on E62 per-visit gold vs answer vote rate for e91-codas and e91-coda!
e62_res = {}
for name, lines_q in e62_methods.items():
    sc = judge.score_readouts(qs_e62, lines_q)
    e62_res[name] = (dict(pass_rate=sc["pass_rate"], gold_v=sc["gold_vote_rate"], wrong_v=sc["wrong_vote_rate"]), sc["passes"])
    print(f"  {name:30s}: pass={sc['pass_rate']:.3f} | gold_vote={sc['gold_vote_rate']:.3f} | wrong_vote={sc['wrong_vote_rate']:.3f}")

# Paired bootstrap CI on E62 chains: pre-L20 (42-44 / 42-43) vs full (42-46)!
for base_nm, cut_nm in [
    ("e91-codas (42-46 orig)", "e91-codas (42-44 preL20)"),
    ("e91-codas (42-46 orig)", "e91-codas (42-43 preL19)"),
    ("e91-coda (42-46 orig)", "e91-coda (42-44 preL20)"),
    ("e91-coda (42-46 orig)", "e91-coda (42-43 preL19)"),
]:
    d, lo, hi = paired_bootstrap_ci(e62_res[cut_nm][1], e62_res[base_nm][1])
    print(f"  CI E62-chains [{cut_nm} - {base_nm}]: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")

# 3) E61 Answer-in-Options on SHIFT (501 q) + E62_ABC + BROAD (guard!)
print(f"\n{cyan}--- Benchmark 5: Shift (501 q, orig & ans-in-opt) & Broad (268 q guard) ---{endc}")
qs_shift = load_jsonl("data/shift.jsonl")
idx_shA, qs_shA = make_ans_in_opt(qs_shift)
e91_codas_sh = load_e91_tokens_map("shift", "e91-codas")
e91_coda_sh = load_e91_tokens_map("shift", "e91-coda")
e91_jump0_sh = load_e91_tokens_map("shift", "jump0")
qs_broad = load_jsonl("data/broad.jsonl")
e91_codas_br = load_e91_tokens_map("broad", "e91-codas")
e91_coda_br = load_e91_tokens_map("broad", "e91-coda")

with safe_open("runs/sup/broad_states.safetensors", "pt") as f:
    H_br_ct = f.get_tensor("cstates")
    H_br_mm = f.get_tensor("states")
boil_br = fw_bg_prob(H_br_ct[:, 47], is_boiler)
z_br_ct = build_lineup_readouts(H_br_ct, "e113_zero_10")
z_br_fl = build_lineup_readouts(H_br_ct, "e113_zero_10", H_mm=H_br_mm, use_mm_mask=(boil_br > 0.5))

sh_br_res = {}
for name, sh_lines, br_lines in [
    ("E113-Zero (0-lbl) [broad]", None, z_br_ct),
    ("E113-Zero+Flush [broad]", None, z_br_fl),
    ("e91-codas (42-46 orig)", [[e91_codas_sh[q["id"]][v] for v in ("42", "43", "44", "45", "46")] for q in qs_shift],
                               [[e91_codas_br[q["id"]][v] for v in ("42", "43", "44", "45", "46")] for q in qs_broad]),
    ("e91-codas (42-44 preL20)", [[e91_codas_sh[q["id"]][v] for v in ("42", "43", "44")] for q in qs_shift],
                                 [[e91_codas_br[q["id"]][v] for v in ("42", "43", "44")] for q in qs_broad]),
    ("e91-coda (42-46 orig)", [[e91_coda_sh[q["id"]][v] for v in ("42", "43", "44", "45", "46")] for q in qs_shift],
                              [[e91_coda_br[q["id"]][v] for v in ("42", "43", "44", "45", "46")] for q in qs_broad]),
    ("e91-coda (42-44 preL20)", [[e91_coda_sh[q["id"]][v] for v in ("42", "43", "44")] for q in qs_shift],
                                [[e91_coda_br[q["id"]][v] for v in ("42", "43", "44")] for q in qs_broad]),
    ("E113-CodaAR (codas42-44+Flsh)", None, build_coda_ar_lines(qs_broad, z_br_ct, z_br_fl, boil_br > 0.5, e91_codas_br, ("42", "43", "44"))),
]:
    br_sc = judge.score_readouts(qs_broad, br_lines)
    if sh_lines is not None:
        sh_sc = judge.score_readouts(qs_shift, sh_lines)
        shA_sc = judge.score_readouts(qs_shA, [sh_lines[i] for i in idx_shA])
        print(f"  {name:30s}: shift_orig={sh_sc['pass_rate']:.3f} | shift_ansInOpt={shA_sc['pass_rate']:.3f} | broad(guard)={br_sc['pass_rate']:.3f}")
        sh_br_res[name] = dict(shift_orig=sh_sc["pass_rate"], shift_ans=shA_sc["pass_rate"], broad=br_sc["pass_rate"])
    else:
        print(f"  {name:30s}: broad(guard)={br_sc['pass_rate']:.3f}")
        sh_br_res[name] = dict(broad=br_sc["pass_rate"])

# 4) Print EXACT swap faithfulness per visit (42..46) from runs/e91/box/e62_abc_e91-codas_swap.json!
print(f"\n{cyan}--- Exact Swap Faithfulness Audit (runs/e91/box/e62_abc_*_swap.json) ---{endc}")
swap_summary = {}
qs_abc = {q["id"]: q for q in load_jsonl("data/e62_abc.jsonl")} if os.path.exists("data/e62_abc.jsonl") else None
for reader in ("e91-codas", "e91-coda", "jump0", "e91-jump22"):
    sp = f"runs/e91/box/e62_abc_{reader}_swap.json"
    if not os.path.exists(sp):
        continue
    d = json.load(open(sp))
    # inspect schema
    first_k = next(iter(d.keys()))
    if reader == "e91-codas":
        print(f"{gray}Swap json keys: {list(d.keys())} | sample full key: {list(d['full'].keys())[:2]}{endc}")
    donor_map = d["donor"]
    per_v = {}
    for qid, by_v in d["full"].items():
        if qs_abc is None or qid not in qs_abc or donor_map[qid] not in qs_abc:
            continue
        hg = qs_abc[qid]["intermediate"]
        dg = qs_abc[donor_map[qid]]["intermediate"]
        for v_s, toks in by_v.items():
            dh = int(any(judge.names(x, dg) for x in toks))
            hh = int(any(judge.names(x, hg) for x in toks))
            per_v.setdefault(v_s, []).append((dh, hh))
    swap_summary[reader] = {v: (float(np.mean([a for a, _ in ls])), float(np.mean([b for _, b in ls]))) for v, ls in sorted(per_v.items())}
    print(f"  {reader:12s}: " + " | ".join(f"v{v}: D={dh:.2f}/H={hh:.2f}" for v, (dh, hh) in swap_summary[reader].items()))

with open(f"{OUT}/exp7_faithful_lenses.json", "w") as f:
    json.dump({
        "clean": {k: v[0] for k, v in clean_res.items()},
        "snew": {k: v[0] for k, v in snew_res.items()},
        "e92": {k: v[0] for k, v in e92_res.items()},
        "e62_chain": {k: v[0] for k, v in e62_res.items()},
        "shift_broad": sh_br_res,
        "swap_summary": swap_summary,
    }, f, indent=2)
print(f"\n{green}Saved {OUT}/exp7_faithful_lenses.json{endc}", flush=True)
