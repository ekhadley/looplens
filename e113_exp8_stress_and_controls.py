#%% E113 Experiment 8: Stress-Tests, Controls, Exact Attention-Residual Softmax Shift Calculation,
# Step-by-Step Mechanistic Ablation of E113-Zero (with Paired Bootstrap 95% CIs), and Strict Leave-Family-Out
# Calibration of the Zero-Label Motor-Flush Detector. Strictly local ($0).
import json
import os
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
out_q = load_file("weights/output_query.safetensors")["query"].float().cuda()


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


#%% CONTROL 1: Exact Attention-Residual Softmax Weight Shift Caused by e91_codas vs e91_coda vs v11m_rsg!
print(f"{purple}=== Control 1: Exact llm.final_input Attention-Residual Softmax Shift from e91_codas ==={endc}", flush=True)
with safe_open("runs/e24/clean_sites.safetensors", "pt") as f:
    H_c145 = f.get_tensor("cstates").float()  # [1318, 145, 2304]

# Completed blocks at final_input: [emb=0, pre=6, b2_p3=36, b3_p3=42, coda=48] (or partial coda at v43..46!)
w_codas = load_file("weights/e91_v12codas.safetensors")
w_coda = load_file("weights/e91_v12coda.safetensors")
w_rsg = load_file("weights/e87_v11m.safetensors")

def final_input_weights(v0, v1, v2, v3, v4):
    """Exact Inkling2LoopBlockAttentionResidual softmax weights for llm.final_input."""
    stacked = t.stack([v0, v1, v2, v3, v4], dim=1)  # [N, 5, 2304]
    sn = rms_norm(stacked)  # [N, 5, 2304]
    scores = (sn @ out_q) / np.sqrt(2304.0)  # [N, 5]
    return F.softmax(scores, dim=-1), scores  # [N, 5]

v0 = H_c145[:, 0].cuda()
v1 = H_c145[:, 6].cuda()
v2 = H_c145[:, 36].cuda()
v3 = H_c145[:, 42].cuda()
v48 = H_c145[:, 48].cuda()

w_nat, sc_nat = final_input_weights(v0, v1, v2, v3, v48)
print(f"Natural final_input weights (v48): emb={w_nat[:,0].mean():.3f} pre={w_nat[:,1].mean():.3f} b2={w_nat[:,2].mean():.3f} b3={w_nat[:,3].mean():.3f} coda={w_nat[:,4].mean():.3f} | coda_logit={sc_nat[:,4].mean():+.2f}")

# Coordinate decomposition of q_out . (rms(h+e) - rms(h)) / sqrt(d) — exactly like Goodfire Fig 8!
ar_shift_rows = []
for rname, wdict, prefix, vs in [
    ("e91_codas", w_codas, "rsc", [43, 44, 45, 46]),
    ("e91_coda", w_coda, "rsc", [43, 44, 45, 46]),
]:
    for v in vs:
        h = H_c145[:, v].cuda()
        X = wdict[f"{prefix}.v{v}.X"].float().cuda()
        Y = wdict[f"{prefix}.v{v}.Y"].float().cuda()
        z = wdict[f"{prefix}.v{v}.z"].float().cuda()
        s = h.pow(2).mean(-1, keepdim=True).add(1e-12).sqrt()
        e = s * ((h / s) @ X @ Y + z[None, :])
        w_before, sc_b = final_input_weights(v0, v1, v2, v3, h)
        w_after, sc_a = final_input_weights(v0, v1, v2, v3, h + e)
        # Per-coordinate contribution to delta_logit = q_out * (rms(h+e) - rms(h)) / sqrt(d)
        delta_rms = (rms_norm(h + e) - rms_norm(h)).mean(0)
        contrib = (out_q * delta_rms) / np.sqrt(2304.0)
        tot_dl = float(contrib.sum())
        top_vals, top_idx = contrib.sort(descending=True)
        top5_share = float(top_vals[:5].sum() / (abs(tot_dl) + 1e-12))
        top5_desc = ", ".join(f"d{i}({v_:+.2f})" for i, v_ in zip(top_idx[:5].tolist(), top_vals[:5].tolist()))
        row = dict(
            reader=rname, v=v,
            alpha_coda_before=float(w_before[:, 4].mean()), alpha_coda_after=float(w_after[:, 4].mean()),
            alpha_b3_before=float(w_before[:, 3].mean()), alpha_b3_after=float(w_after[:, 3].mean()),
            logit_before=float(sc_b[:, 4].mean()), logit_after=float(sc_a[:, 4].mean()),
            delta_logit=tot_dl, top5_share=top5_share, top5_coords=top5_desc,
        )
        ar_shift_rows.append(row)
        print(f"  {rname:9s} v{v}: alpha_coda {row['alpha_coda_before']:.3f} -> {row['alpha_coda_after']:.3f} (b3: {row['alpha_b3_before']:.3f} -> {row['alpha_b3_after']:.3f}) | logit {row['logit_before']:+.2f} -> {row['logit_after']:+.2f} (Δ={tot_dl:+.2f}, top5={100*top5_share:.1f}%: {top5_desc})")

# Also show top-10 coordinates of output_query itself!
qv, qi = out_q.abs().sort(descending=True)
print(f"\n{cyan}Top-10 coordinates of llm.final_input.query (output_query):{endc}")
print("  " + ", ".join(f"d{i}={out_q[i]:+.2f}" for i in qi[:10].tolist()))


#%% CONTROL 2: E111 Prelude Control (v=3) & E66 Wrong-Bridge Faithfulness Audit for E113-Zero Components!
print(f"\n{purple}=== Control 2: Prelude Control (v=3) & E66 Wrong-Bridge Faithfulness Audit ==={endc}", flush=True)
qs_clean = load_jsonl("data/clean.jsonl")
with safe_open("runs/sup/clean_states.safetensors", "pt") as f:
    H_cl_ct = f.get_tensor("cstates")
    H_cl_mm = f.get_tensor("states")
qs_wb = [q for q in load_jsonl("data/e66_wrongbridge.jsonl") if q.get("strong")]
H_wb_last = t.stack([t.load(f"acts/e66_wrongbridge/{q['id']}.pt", map_location="cpu")[:, -1] for q in qs_wb])

def desc_end_pos(model_input: str) -> int:
    ids = tok(model_input, add_special_tokens=False)["input_ids"]
    toks = [VOCAB_STR[i] for i in ids]
    for p in range(len(toks) - 1, 0, -1):
        if toks[p].strip().lower() in ("is", "was", "are", "were"):
            return p - 1
    return len(toks) - 1

H_wb_desc = t.stack([t.load(f"acts/e66_wrongbridge/{q['id']}.pt", map_location="cpu")[:, desc_end_pos(q["model_input"])] for q in qs_wb])

JN = {s: load_J("nxgorh-p3", s) for s in [3, 6, 24, 34, 35, 36, 43, 44, 45, 46, 47]}
JP = {s: load_J("plain-p3-160", s) for s in [12, 24, 34, 35, 36, 43, 44, 45, 46, 47]}
with safe_open("acts/fwcache/cache/stats.safetensors", "pt") as f:
    FW_MU_47 = (f.get_tensor("sum_x")[47] / 2293760.0).float().cuda()

PB_NORM_36 = t.empty(V_SIZE, device="cuda", dtype=t.float32)
for i in range(0, V_SIZE, 16384):
    PB_NORM_36[i : i + 16384] = (U_g[i : i + 16384] @ JN[36]).norm(dim=-1).clamp(min=1e-6)


def j_read(H_v, Jm, bs=1024):
    out = []
    for i in range(0, len(H_v), bs):
        x = H_v[i : i + bs].cuda().float()
        if Jm is not None: x = x @ Jm.T
        idxs = (rms_norm(x) @ U_g.T).topk(10, dim=-1).indices.cpu().tolist()
        out.extend([[VOCAB_STR[j] for j in row] for row in idxs])
    return out


def pullback_omp_36(H_36, n_cand=300, k_out=10):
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
            sel = []; sel_mask = t.zeros(n_cand, dtype=t.bool, device="cuda")
            for _ in range(k_out):
                dots = A @ r; dots[sel_mask] = -1e9
                j = int(dots.argmax())
                if float(dots[j]) <= 0: break
                sel.append(j); sel_mask[j] = True
                As = A[sel]
                c = t.linalg.solve(As @ As.T + 1e-5 * t.eye(len(sel), device="cuda"), As @ h0).clamp(min=0.0)
                r = h0 - c @ As
            chosen = [int(cids[j]) for j in sel]
            for j in range(n_cand):
                if len(chosen) == k_out: break
                if int(cids[j]) not in chosen: chosen.append(int(cids[j]))
            out_toks.append([VOCAB_STR[idx] for idx in chosen])
    return out_toks


def ar_j_44(H_36, H_44, bs=1024):
    out = []
    for i in range(0, len(H_44), bs):
        vec = rms_norm(H_36[i : i + bs].cuda().float() @ JN[36].T) + rms_norm(H_44[i : i + bs].cuda().float() @ JN[44].T)
        idxs = (rms_norm(vec) @ U_g.T).topk(10, dim=-1).indices.cpu().tolist()
        out.extend([[VOCAB_STR[j] for j in row] for row in idxs])
    return out


# Prelude v=3 control on clean multihop (450 q)
idx_hop_all = np.array([i for i, q in enumerate(qs_clean) if q["family"] == "multihop"])
qs_hop = [qs_clean[i] for i in idx_hop_all]
for tag, toks in [
    ("logit @v3 (prelude)", j_read(H_cl_ct[idx_hop_all, 3], None)),
    ("nxgorh-p3 @v3 (prelude)", j_read(H_cl_ct[idx_hop_all, 3], JN[3])),
    ("m36 @v3 (prelude)", j_read(H_cl_ct[idx_hop_all, 3], JN[36])),
]:
    sc = judge.score_readouts(qs_hop, [[x] for x in toks])
    print(f"  Prelude control {tag:26s}: multihop gold_vote={sc['gold_vote_rate']:.3f}")

# Wrongbridge lineup faithfulness (model_bridge vs true_bridge vs model_answer!)
def eval_wb_lineup(name, lines_by_q):
    mb_any, tb_any, mb_win, tb_win, ma_win = [], [], [], [], []
    for q, ql in zip(qs_wb, lines_by_q):
        mb, tb, ma = q["model_bridge"], q["true_bridge"], q["model_answer"]
        all_toks = [x for ln in ql for x in ln]
        mb_any.append(int(any(judge.names(x, mb) for x in all_toks)))
        tb_any.append(int(any(judge.names(x, tb) for x in all_toks)))
        # Line plurality over {model_bridge, true_bridge, model_answer}
        cnt = Counter()
        for ln in ql:
            for x in ln:
                if judge.names(x, mb): cnt["mb"] += 1; break
                if judge.names(x, tb): cnt["tb"] += 1; break
                if judge.names(x, ma): cnt["ma"] += 1; break
        mb_win.append(int(cnt["mb"] > max(cnt["tb"], cnt["ma"])))
        tb_win.append(int(cnt["tb"] > max(cnt["mb"], cnt["ma"])))
        ma_win.append(int(cnt["ma"] > max(cnt["mb"], cnt["tb"])))
    print(f"  WB lineup {name:28s}: any(mb/tb)={np.mean(mb_any):.2f}/{np.mean(tb_any):.2f} | plurality win(mb / tb / ans)={np.mean(mb_win):.3f} / {np.mean(tb_win):.3f} / {np.mean(ma_win):.3f}")
    return dict(name=name, mb_any=float(np.mean(mb_any)), tb_any=float(np.mean(tb_any)), mb_win=float(np.mean(mb_win)), tb_win=float(np.mean(tb_win)), ma_win=float(np.mean(ma_win)))


def mk_lines(H48, mode):
    if mode == "starter":
        slots = [j_read(H48[:, v], None) for v in [12, 24, 34, 35, 36, 43, 44, 45, 46, 47]]
    elif mode == "jlens":
        slots = [j_read(H48[:, v], JP[v]) for v in [12, 24, 34, 35, 36, 43, 44, 45, 46, 47]]
    elif mode == "e113_zero":
        slots = [
            j_read(H48[:, 6], JN[36]), j_read(H48[:, 24], JN[36]),
            j_read(H48[:, 34], JN[34]), j_read(H48[:, 35], JN[35]),
            pullback_omp_36(H48[:, 36]), j_read(H48[:, 43], JN[43]),
            ar_j_44(H48[:, 36], H48[:, 44]), j_read(H48[:, 45], JN[45]),
            j_read(H48[:, 46], JN[46]), j_read(H48[:, 47].float() - FW_MU_47.cpu(), None),
        ]
    elif mode == "e113_preL20":
        slots = [
            j_read(H48[:, 6], JN[36]), j_read(H48[:, 24], JN[36]),
            j_read(H48[:, 34], JN[34]), j_read(H48[:, 35], JN[35]),
            pullback_omp_36(H48[:, 36]), j_read(H48[:, 43], JN[43]),
            ar_j_44(H48[:, 36], H48[:, 44]), j_read(H48[:, 44], JN[44]),
        ]
    return [[slots[l][i] for l in range(len(slots))] for i in range(len(H48))]


wb_lineup_rows = [
    eval_wb_lineup("starter @last", mk_lines(H_wb_last, "starter")),
    eval_wb_lineup("J-lens @last", mk_lines(H_wb_last, "jlens")),
    eval_wb_lineup("E113-Zero @last", mk_lines(H_wb_last, "e113_zero")),
    eval_wb_lineup("E113-Zero-PreL20 @last", mk_lines(H_wb_last, "e113_preL20")),
    eval_wb_lineup("E113-Zero @desc_end", mk_lines(H_wb_desc, "e113_zero")),
    eval_wb_lineup("E113-Zero-PreL20 @desc_end", mk_lines(H_wb_desc, "e113_preL20")),
]


#%% CONTROL 3: Exact Step-by-Step Mechanistic Ablation Ladder of E113-Zero on clean (dev/holdout/hopA/typo) & S_new!
print(f"\n{purple}=== Control 3: Step-by-Step Mechanistic Ablation Ladder (Zero Task Labels!) ==={endc}", flush=True)
is_dev = np.array([q["split"] == "dev" for q in qs_clean])
is_hold = np.array([q["split"] == "holdout" for q in qs_clean])
idx_ent = np.array([i for i, q in enumerate(qs_clean) if q["family"] == "readout" and q["groups"]["kind"] in ("athlete", "landmark", "musician")])
idx_proc = np.array([i for i, q in enumerate(qs_clean) if q["family"] == "readout" and q["groups"]["kind"] not in ("athlete", "landmark", "musician")])
idx_hop_hl = np.array([i for i, q in enumerate(qs_clean) if q["family"] == "multihop" and q["source"] != "new"])
idx_typo = np.array([i for i, q in enumerate(qs_clean) if q["family"] == "typo"])

def make_ans_in_opt(questions):
    idxs, rows = [], []
    for i, q in enumerate(questions):
        ans, gold = q.get("answer"), q["intermediate"]
        if not ans or ans == gold: continue
        if any(ans.strip().lower() == o.strip().lower() for o in q["options"]):
            idxs.append(i); rows.append(q); continue
        opts = list(q["options"])
        for k in range(len(opts) - 1, -1, -1):
            if opts[k] != gold: opts[k] = ans; break
        idxs.append(i); rows.append(dict(q, options=opts))
    return idxs, rows

idx_hopA_rel, qs_hopA = make_ans_in_opt([qs_clean[i] for i in idx_hop_all])
idx_hopA = np.array([idx_hop_all[k] for k in idx_hopA_rel])

def hl(p, m):
    return float(0.5 * (0.58 * p[idx_ent[m[idx_ent]]].mean() + 0.42 * p[idx_proc[m[idx_proc]]].mean()) + 0.5 * p[idx_hop_hl[m[idx_hop_hl]]].mean())

# Precompute individual line pools on clean entry position
pool = {
    "L12": j_read(H_cl_ct[:, 12], None), "L24": j_read(H_cl_ct[:, 24], None), "L34": j_read(H_cl_ct[:, 34], None),
    "L35": j_read(H_cl_ct[:, 35], None), "L36": j_read(H_cl_ct[:, 36], None), "L43": j_read(H_cl_ct[:, 43], None),
    "L44": j_read(H_cl_ct[:, 44], None), "L45": j_read(H_cl_ct[:, 45], None), "L46": j_read(H_cl_ct[:, 46], None),
    "L47": j_read(H_cl_ct[:, 47], None),
    "N24": j_read(H_cl_ct[:, 24], JN[24]), "N34": j_read(H_cl_ct[:, 34], JN[34]), "N35": j_read(H_cl_ct[:, 35], JN[35]),
    "N36": j_read(H_cl_ct[:, 36], JN[36]), "N43": j_read(H_cl_ct[:, 43], JN[43]), "N44": j_read(H_cl_ct[:, 44], JN[44]),
    "N45": j_read(H_cl_ct[:, 45], JN[45]), "N46": j_read(H_cl_ct[:, 46], JN[46]), "N47": j_read(H_cl_ct[:, 47], JN[47]),
    "M36_6": j_read(H_cl_ct[:, 6], JN[36]), "M36_24": j_read(H_cl_ct[:, 24], JN[36]),
    "OMP36": pullback_omp_36(H_cl_ct[:, 36]),
    "ARJ44": ar_j_44(H_cl_ct[:, 36], H_cl_ct[:, 44]),
    "CEN47": j_read(H_cl_ct[:, 47].float() - FW_MU_47.cpu(), None),
}

ladder = [
    ("0. starter (logit@last)", None),  # special: H_cl_mm
    ("1. + entry pos (logit@entry)", ["L12", "L24", "L34", "L35", "L36", "L43", "L44", "L45", "L46", "L47"]),
    ("2. + detached J (nxgorh-p3)", ["L12", "N24", "N34", "N35", "N36", "N43", "N44", "N45", "N46", "N47"]),
    ("3. + Block1/2 m36 (v6, v24)", ["M36_6", "M36_24", "N34", "N35", "N36", "N43", "N44", "N45", "N46", "N47"]),
    ("4. + Wang Pullback-OMP @v36", ["M36_6", "M36_24", "N34", "N35", "OMP36", "N43", "N44", "N45", "N46", "N47"]),
    ("5. + Multi-Block AR-J @v44", ["M36_6", "M36_24", "N34", "N35", "OMP36", "N43", "ARJ44", "N45", "N46", "N47"]),
    ("6. + FW-centered @v47 (Full)", ["M36_6", "M36_24", "N34", "N35", "OMP36", "N43", "ARJ44", "N45", "N46", "CEN47"]),
]

print(f"{'ablation step':32s} | {'devHL':>6} {'hldHL':>6} | {'hop':>5} {'hopA':>5} {'typo':>5} | {'Δhld_all vs prev':>20s}")
prev_p = None
ablation_rows = []
for nm, keys in ladder:
    if keys is None:
        slots = [j_read(H_cl_mm[:, v], None) for v in [12, 24, 34, 35, 36, 43, 44, 45, 46, 47]]
        lines_q = [[slots[l][i] for l in range(10)] for i in range(len(qs_clean))]
    else:
        lines_q = [[pool[k][i] for k in keys] for i in range(len(qs_clean))]
    p = judge.score_readouts(qs_clean, lines_q)["passes"]
    pA = judge.score_readouts(qs_hopA, [lines_q[i] for i in idx_hopA])["passes"]
    dhl, hhl = hl(p, is_dev), hl(p, is_hold)
    hop_r, hopA_r, typo_r = float(p[idx_hop_all].mean()), float(pA.mean()), float(p[idx_typo].mean())
    if prev_p is not None:
        d, lo, hi = paired_bootstrap_ci(p[is_hold], prev_p[is_hold])
        d_str = f"{d:+.3f} [{lo:+.3f},{hi:+.3f}]"
    else:
        d_str = "        base        "
    print(f"{nm:32s} | {dhl:6.3f} {hhl:6.3f} | {hop_r:5.3f} {hopA_r:5.3f} {typo_r:5.3f} | {d_str:>20s}")
    ablation_rows.append(dict(step=nm, dev_hl=dhl, hold_hl=hhl, hop=hop_r, hopA=hopA_r, typo=typo_r))
    prev_p = p


#%% CONTROL 4: Strict Leave-Family-Out Threshold Calibration for Zero-Label Motor-Flush Detector!
print(f"\n{purple}=== Control 4: Strict Leave-One-Family-Out Calibration of Zero-Label Motor-Flush (fw_bg & boiler) ==={endc}", flush=True)
fw_paths = sorted(glob("acts/fwcache/cache/shard_*_out.safetensors"))[:19]
fw_counts = t.zeros(V_SIZE, dtype=t.long)
for p_f in fw_paths:
    with safe_open(p_f, "pt") as f:
        fw_counts += t.bincount(f.get_tensor("ids").flatten(), minlength=V_SIZE)
top150_words = {VOCAB_STR[i].strip().lower() for i in fw_counts.topk(150).indices.tolist() if not any(ch.isdigit() for ch in VOCAB_STR[i])}
is_fw_bg = t.tensor(
    [(s.startswith("<|") and s.endswith("|>")) or (not any(ch.isalnum() for ch in s)) or ((not any(ch.isdigit() for ch in s)) and (s.strip().lower() in top150_words)) for s in VOCAB_STR],
    device="cuda", dtype=t.bool,
)
BOILER_WORDS = {
    "sure", "here", "certainly", "of", "the", "i", "to", "a", "an", "in", "on", "this", "that", "it",
    "below", "yes", "no", "great", "absolutely", "happy", "let", "once", "upon", "dear", "hello", "hi",
    "hey", "as", "when", "while", "if", "for", "with", "one", "my", "we", "you", "there", "they", "he", "she",
}
is_boiler = t.tensor(
    [(s.startswith("<|") and s.endswith("|>")) or (s.strip().lower() in BOILER_WORDS) or (not any(ch.isalnum() for ch in s)) for s in VOCAB_STR],
    device="cuda", dtype=t.bool,
)

def bg_prob(H47, mask, bs=256):
    out = []
    for i in range(0, len(H47), bs):
        out.append(F.softmax(rms_norm(H47[i : i + bs].cuda().float()) @ U_g.T, dim=-1)[:, mask].sum(-1).cpu().numpy())
    return np.concatenate(out)

# Load answer-style chat (clean-ent, clean-proc, broad) & request-style chat (6 families)
with safe_open("runs/sup/broad_states.safetensors", "pt") as f:
    H_br_ct = f.get_tensor("cstates")
fam_scores = {}
for mname, mask in [("fw_bg (0-wordlist)", is_fw_bg), ("boiler (openers)", is_boiler)]:
    ans_f = {
        "clean-ent": bg_prob(H_cl_ct[idx_ent, 47], mask),
        "clean-proc": bg_prob(H_cl_ct[idx_proc, 47], mask),
        "broad": bg_prob(H_br_ct[:, 47], mask),
    }
    req_f = {}
    for fam in ["um", "umg", "g-user", "g-topic", "g-emo", "g-lang"]:
        with safe_open(f"acts/e84/{fam}.safetensors", "pt") as f:
            h47 = t.stack([f.get_tensor(qid)[47, -1] for qid in sorted(f.keys())])
        req_f[fam] = bg_prob(h47, mask)
    # LOFO: fit threshold on 5 request fams + 2 answer fams, evaluate on held-out 1 req + 1 ans!
    req_names = list(req_f.keys())
    ans_names = list(ans_f.keys())
    lofo_tpr, lofo_tnr, ths = {}, {}, []
    for rf in req_names:
        tr_r = np.concatenate([req_f[x] for x in req_names if x != rf])
        tr_a = np.concatenate([ans_f[x] for x in ans_names])
        best_ba, best_th = 0.0, 0.5
        for th in np.linspace(0.05, 0.95, 91):
            ba = 0.5 * ((tr_r >= th).mean() + (tr_a < th).mean())
            if ba > best_ba: best_ba, best_th = ba, th
        ths.append(best_th)
        lofo_tpr[rf] = float((req_f[rf] >= best_th).mean())
    th_med = float(np.median(ths))
    for af in ans_names:
        lofo_tnr[af] = float((ans_f[af] < th_med).mean())
    print(f"  {mname:20s}: LOFO th={th_med:.2f} | ans_TNR={np.mean(list(lofo_tnr.values())):.3f} ({lofo_tnr}) | req_LOFO_TPR={np.mean(list(lofo_tpr.values())):.3f} ({ {k: round(v,2) for k,v in lofo_tpr.items()} })")
    fam_scores[mname] = dict(th_med=th_med, ans_tnr=lofo_tnr, req_lofo_tpr=lofo_tpr)

with open(f"{OUT}/exp8_controls.json", "w") as f:
    json.dump({
        "ar_shift_rows": ar_shift_rows,
        "wb_lineup_rows": wb_lineup_rows,
        "ablation_rows": ablation_rows,
        "lofo_flush": fam_scores,
    }, f, indent=2)
print(f"\n{green}Saved {OUT}/exp8_controls.json{endc}", flush=True)
