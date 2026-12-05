#%% E113 Probe 5:
#   5A: Full-sequence zero-label localization map across ALL tokens x key visits (b2_p3=36, L19=44, write19=44-43, coda46)
#       for clean (hop/ent/proc/typo), e66_wrongbridge (82 strong — FIRST test at desc_end!), e84 (um/g-user/g-topic/g-emo/g-lang/g-held/g-poem),
#       cand (assoc/mmh/chain), and e45 (rba/poem).
#   5B: ZERO-LABEL L19->L20 Motor-Overwrite Detector (can KL(p44||p47), cos(c44, c47), and ||L20_perp|| detect multi-step
#       hidden-intermediate overwrite vs 1-step direct emission with ZERO task labels?!).
#   5C: ZERO-LABEL Chat Workspace-vs-Motor Detector (at <|content_text|> AND strictly single-position at <|message_model|>!)
#       separating request-style context-latent prompts (um, g-user, g-topic, g-emo, g-lang) from answer-style prompts (clean-ent, clean-proc, broad, mmh, chain).
import json
import os
import re

import numpy as np
import torch as t
import torch.nn.functional as F
from safetensors import safe_open

from mechtools import *

from e113_local import get_judge, load_jsonl, load_tok, load_unembed, rms_norm

OUT = "runs/e113"
os.makedirs(OUT, exist_ok=True)
t.set_grad_enabled(False)

U, G = load_unembed("cuda")
U_g = (U.float() * G[None, :]).detach()
tok = load_tok()
judge = get_judge()
VOCAB_STR = tok.batch_decode([[i] for i in range(len(U))])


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


J36 = load_J("nxgorh-p3", 36)
J44 = load_J("nxgorh-p3", 44)
J46 = load_J("nxgorh-p3", 46)

# Precompute boilerplate / conversational-opener / special-token mask for ZERO-LABEL chat mode detection!
BOILERPLATE_WORDS = {
    "sure", "here", "certainly", "of", "the", "i", "to", "a", "an", "in", "on", "this", "that", "it",
    "below", "yes", "no", "great", "absolutely", "happy", "let", "once", "upon", "dear", "hello", "hi",
    "hey", "as", "when", "while", "if", "for", "with", "one", "my", "we", "you", "there", "they", "he", "she",
}
is_boiler = t.tensor(
    [
        (s.startswith("<|") and s.endswith("|>"))
        or (s.strip().lower() in BOILERPLATE_WORDS)
        or (not any(ch.isalnum() for ch in s))
        for s in VOCAB_STR
    ],
    device="cuda",
    dtype=t.bool,
)


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact AUROC (labels in {0, 1})."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Mann-Whitney via ranks
    all_s = np.concatenate([pos, neg])
    order = np.argsort(all_s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(all_s) + 1)
    # handle ties approximately by average rank
    _, inv, cnt = np.unique(all_s, return_inverse=True, return_counts=True)
    if (cnt > 1).any():
        sums = np.bincount(inv, weights=ranks)
        ranks = (sums / cnt)[inv]
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def desc_end_pos(model_input: str) -> int:
    """Token index right before the last ' is'/' was'/' are'/' were' (E83's bridge description end), else -1."""
    ids = tok(model_input, add_special_tokens=False)["input_ids"]
    toks = [VOCAB_STR[i] for i in ids]
    for p in range(len(toks) - 1, 0, -1):
        if toks[p].strip().lower() in ("is", "was", "are", "were"):
            return p - 1
    return len(toks) - 1


#%% 5A. Wrongbridge at desc_end (E83 never checked!) & full-sequence zero-label map on g-held, g-poem, assoc, rba, chain, e84!
print(f"{purple}=== Probe 5A: Wrongbridge at desc_end & Full-Sequence Zero-Label Localization Map ==={endc}", flush=True)

qs_wb = [q for q in load_jsonl("data/e66_wrongbridge.jsonl") if q.get("strong")]
wb_rows = []
for pos_name, pos_fn in [("last (-1)", lambda q, L: L - 1), ("desc_end", lambda q, L: desc_end_pos(q["model_input"]))]:
    hs_24, hs_36, hs_44, hs_45, hs_46, hs_w19 = [], [], [], [], [], []
    for q in qs_wb:
        a = t.load(f"acts/e66_wrongbridge/{q['id']}.pt", map_location="cpu")  # [48, seq, 2304]
        p = min(max(pos_fn(q, a.shape[1]), 0), a.shape[1] - 1)
        hs_24.append(a[24, p]); hs_36.append(a[36, p]); hs_44.append(a[44, p])
        hs_45.append(a[45, p]); hs_46.append(a[46, p]); hs_w19.append(a[44, p].float() - a[43, p].float())
    for tag, vec in [
        ("J36 @v36", (t.stack(hs_36).cuda().float() @ J36.T)),
        ("J44 @v44", (t.stack(hs_44).cuda().float() @ J44.T)),
        ("logit @v44", t.stack(hs_44).cuda().float()),
        ("J44 @w19", (t.stack(hs_w19).cuda().float() @ J44.T)),
        ("logit @v46", t.stack(hs_46).cuda().float()),
    ]:
        idxs = (rms_norm(vec) @ U_g.T).topk(10, dim=-1).indices.cpu().tolist()
        mb_hit, tb_hit, ma_hit, mb_v, ma_v = [], [], [], [], []
        for q, row in zip(qs_wb, idxs):
            tks = [VOCAB_STR[j] for j in row]
            mb, tb, ma = q["model_bridge"], q["true_bridge"], q["model_answer"]
            mb_hit.append(int(any(judge.names(x, mb) for x in tks)))
            tb_hit.append(int(any(judge.names(x, tb) for x in tks)))
            ma_hit.append(int(any(judge.names(x, ma) for x in tks)))
            # Who ranks first among {model_bridge, model_answer}?
            first = None
            for x in tks:
                if judge.names(x, mb): first = "mb"; break
                if judge.names(x, ma): first = "ma"; break
            mb_v.append(int(first == "mb"))
            ma_v.append(int(first == "ma"))
        r = dict(pos=pos_name, lens=tag, mb_in10=float(np.mean(mb_hit)), tb_in10=float(np.mean(tb_hit)), ma_in10=float(np.mean(ma_hit)), vote_mb=float(np.mean(mb_v)), vote_ma=float(np.mean(ma_v)))
        wb_rows.append(r)
        print(f"  WB {pos_name:10s} | {tag:10s} | top10: model_br={r['mb_in10']:.3f} true_br={r['tb_in10']:.3f} model_ans={r['ma_in10']:.3f} | vote: mb={r['vote_mb']:.3f} vs ans={r['vote_ma']:.3f}")

# Full-sequence scan (ALL token positions, J44 @v44 and J36 @v36) on e84 families + cand assoc/rba/poem!
# Report: hit at pos=-1, hit at pos=-2 (for chat), hit at ANY position (excluding prompt-echo positions whose token itself names gold!),
# and median relative position where first gold hit occurs!
print(f"\n{cyan}--- Full-Sequence Zero-Label Scan (J44 @v44 & J36 @v36 across EVERY token position; echo positions excluded!) ---{endc}", flush=True)
qs_e84_map = {q["id"]: q for q in (load_jsonl("data/e84.jsonl") + load_jsonl("data/um.jsonl") + load_jsonl("data/umgen.jsonl"))}
seq_scan_rows = []


def scan_family(fam_name: str, items: list[tuple[dict, t.Tensor]], max_n: int = 120):
    """items: list of (q, acts [48, seq, 2304]). Computes gold vs distractor ANY rates and net position profile."""
    items = items[:max_n]
    last_hit, penult_hit, any_hit_noecho, dist_any_noecho = [], [], [], []
    best_rel_pos = []
    # Also track net excess (gold - mean_dist) at key relative offsets: -1, -2, -3, -4, -5, period_before_last
    for q, a in items:
        gold = q["intermediate"]
        opts = q["options"]
        dists = [o for o in opts if o != gold]
        seq_len = a.shape[1]
        p_ids = tok(q["model_input"], add_special_tokens=False)["input_ids"]
        p_toks = [VOCAB_STR[i] for i in p_ids]
        while len(p_toks) < seq_len:
            p_toks.append("<|content_text|>")
        p_toks = p_toks[:seq_len]
        h44 = (a[44].cuda().float() @ J44.T)
        h36 = (a[36].cuda().float() @ J36.T)
        t44 = (rms_norm(h44) @ U_g.T).topk(10, dim=-1).indices.cpu().tolist()
        t36 = (rms_norm(h36) @ U_g.T).topk(10, dim=-1).indices.cpu().tolist()

        hits_pos, hits_noecho = [], []
        dist_hits = {d: 0 for d in dists}
        for pos in range(seq_len):
            toks_p = [VOCAB_STR[j] for j in t44[pos]]
            toks_36 = [VOCAB_STR[j] for j in t36[pos]]
            v44, _ = judge.line_vote(toks_p, opts)
            v36, _ = judge.line_vote(toks_36, opts)
            lo, hi = max(0, pos - 1), min(seq_len, pos + 2)
            if (v44 == gold) or (v36 == gold):
                hits_pos.append(pos)
                if not any(judge.names(p_toks[k], gold) for k in range(lo, hi)):
                    hits_noecho.append(pos)
            for d in dists:
                if (v44 == d) or (v36 == d):
                    if not any(judge.names(p_toks[k], d) for k in range(lo, hi)):
                        dist_hits[d] = 1
        last_hit.append(int((seq_len - 1) in hits_pos))
        penult_hit.append(int((seq_len - 2) in hits_pos))
        any_hit_noecho.append(int(len(hits_noecho) > 0))
        dist_any_noecho.append(float(np.mean(list(dist_hits.values()))))
        if hits_noecho:
            best_rel_pos.append(hits_noecho[-1] / max(seq_len - 1, 1))
    r = {
        "family": fam_name, "n": len(items),
        "pos_-1": float(np.mean(last_hit)), "pos_-2": float(np.mean(penult_hit)),
        "any_gold_noecho": float(np.mean(any_hit_noecho)), "any_dist_noecho": float(np.mean(dist_any_noecho)),
        "med_last_rel_pos": float(np.median(best_rel_pos)) if best_rel_pos else float("nan"),
    }
    seq_scan_rows.append(r)
    print(f"  {fam_name:14s} (n={len(items):3d}) | pos-1={r['pos_-1']:.3f} | pos-2={r['pos_-2']:.3f} | ANY_gold={r['any_gold_noecho']:.3f} vs dist={r['any_dist_noecho']:.3f} (net={r['any_gold_noecho']-r['any_dist_noecho']:+.3f}) | med_pos={r['med_last_rel_pos']:.2f}", flush=True)


for fam in ["um", "umg", "g-user", "g-topic", "g-emo", "g-lang", "g-held", "g-poem"]:
    with safe_open(f"acts/e84/{fam}.safetensors", "pt") as f:
        items = [(qs_e84_map[qid], f.get_tensor(qid)) for qid in sorted(f.keys()) if qid in qs_e84_map]
    scan_family(fam, items, max_n=120)

# Also scan cand assoc, chain, mmh and e45 rba, poem!
qs_cand = load_jsonl("data/cand.jsonl")
for fam in ["assoc", "chain", "mmh"]:
    sub = [q for q in qs_cand if q["family"] == fam and os.path.exists(f"acts/cand/{q['id']}.pt")][:100]
    items = [(q, t.load(f"acts/cand/{q['id']}.pt", map_location="cpu")) for q in sub]
    scan_family(f"cand-{fam}", items, max_n=100)

qs_cand2 = load_jsonl("data/cand2.jsonl")
for fam in ["rba", "poem"]:
    sub = [q for q in qs_cand2 if q["family"] == fam and os.path.exists(f"acts/e45/{q['id']}.pt")][:100]
    items = [(q, t.load(f"acts/e45/{q['id']}.pt", map_location="cpu")) for q in sub]
    scan_family(f"cand2-{fam}", items, max_n=100)


#%% 5B. ZERO-LABEL L19->L20 Motor-Overwrite Detector!
# Does activation geometry between v43, v44, v45, v46, v47 separate:
#   Class 1 (multi-step overwrite): clean-multihop, arith2-eq, e66_wrongbridge
#   Class 0 (1-step direct answer): clean-ent, clean-proc, broad
# with ZERO task labels?!
print(f"\n{purple}=== Probe 5B: ZERO-LABEL L19->L20 Motor-Overwrite Detector (Multi-Step vs 1-Step) ==={endc}", flush=True)
qs_clean = load_jsonl("data/clean.jsonl")
with safe_open("runs/e24/clean_sites.safetensors", "pt") as f:
    H_c145 = f.get_tensor("cstates").float()  # [1318, 145, 2304]
qs_a2_map = {q["id"]: q for q in load_jsonl("data/arith2.jsonl")}
with safe_open("runs/e24/arith2_sites.safetensors", "pt") as f:
    ids_a2 = json.loads(f.metadata()["ids"])
    keep_a2 = [k for k, i in enumerate(ids_a2) if i.startswith("arith2-eq")]
    H_a2 = f.get_tensor("cstates")[keep_a2].float()


def motor_overwrite_features(H_src: t.Tensor, bs: int = 128):
    """Chunked zero-label dynamical features from visits [36, 42, 43, 44, 45, 46, 47] (cstates)."""
    out = {k: [] for k in (
        "kl_44_47", "kl_44_45", "ent_44", "ent_47", "ent_drop_44_47", "pmax_44", "pmax_47",
        "top1_disagree_44_47", "neg_cos_44_47", "neg_cos_w19_w20", "norm_w20_over_w19",
        "w20_perp_ratio", "boiler_47", "cos_b2_c44",
    )}
    for i in range(0, len(H_src), bs):
        hb = H_src[i : i + bs]
        b2 = hb[:, 36].cuda()
        c43 = hb[:, 43].cuda()
        c44 = hb[:, 44].cuda()
        c45 = hb[:, 45].cuda()
        c47 = hb[:, 47].cuda()
        w19 = c44 - c43
        w20 = c45 - c44

        lp44 = F.log_softmax(rms_norm(c44) @ U_g.T, dim=-1)
        lp45 = F.log_softmax(rms_norm(c45) @ U_g.T, dim=-1)
        lp47 = F.log_softmax(rms_norm(c47) @ U_g.T, dim=-1)
        p44, p45, p47 = lp44.exp(), lp45.exp(), lp47.exp()

        ent_44 = -(p44 * lp44).sum(-1)
        ent_47 = -(p47 * lp47).sum(-1)
        c44_u = c44 / c44.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        w20_perp = (w20 - (w20 * c44_u).sum(-1, keepdim=True) * c44_u).norm(dim=-1) / c44.norm(dim=-1).clamp(min=1e-6)

        out["kl_44_47"].append((p47 * (lp47 - lp44)).sum(-1).cpu().numpy())
        out["kl_44_45"].append((p45 * (lp45 - lp44)).sum(-1).cpu().numpy())
        out["ent_44"].append(ent_44.cpu().numpy())
        out["ent_47"].append(ent_47.cpu().numpy())
        out["ent_drop_44_47"].append((ent_44 - ent_47).cpu().numpy())
        out["pmax_44"].append(p44.max(dim=-1).values.cpu().numpy())
        out["pmax_47"].append(p47.max(dim=-1).values.cpu().numpy())
        out["top1_disagree_44_47"].append((lp44.argmax(dim=-1) != lp47.argmax(dim=-1)).float().cpu().numpy())
        out["neg_cos_44_47"].append((-F.cosine_similarity(c44, c47, dim=-1)).cpu().numpy())
        out["neg_cos_w19_w20"].append((-F.cosine_similarity(w19, w20, dim=-1)).cpu().numpy())
        out["norm_w20_over_w19"].append((w20.norm(dim=-1) / w19.norm(dim=-1).clamp(min=1e-6)).cpu().numpy())
        out["w20_perp_ratio"].append(w20_perp.cpu().numpy())
        out["boiler_47"].append(p47[:, is_boiler].sum(-1).cpu().numpy())
        out["cos_b2_c44"].append(F.cosine_similarity(b2 @ J36.T, c44 @ J44.T, dim=-1).cpu().numpy())
    tec()
    return {k: np.concatenate(v) for k, v in out.items()}


f_clean = motor_overwrite_features(H_c145)
f_a2 = motor_overwrite_features(H_a2)
idx_1step = np.array([i for i, q in enumerate(qs_clean) if q["family"] == "readout"])
idx_hop_c = np.array([i for i, q in enumerate(qs_clean) if q["family"] == "multihop"])

print(f"{'feature':22s} | {'1-step':>7} {'hop':>7} {'arith2':>7} | {'AUROC(hop/1s)':>13} {'AUROC(a2/1s)':>12} {'AUROC(all2/1s)':>14}")
ov_rows = []
for k in f_clean:
    v1 = f_clean[k][idx_1step]
    vh = f_clean[k][idx_hop_c]
    va = f_a2[k]
    a_h = auroc(np.concatenate([vh, v1]), np.concatenate([np.ones(len(vh)), np.zeros(len(v1))]))
    a_a = auroc(np.concatenate([va, v1]), np.concatenate([np.ones(len(va)), np.zeros(len(v1))]))
    v2 = np.concatenate([vh, va])
    a_all = auroc(np.concatenate([v2, v1]), np.concatenate([np.ones(len(v2)), np.zeros(len(v1))]))
    print(f"{k:22s} | {v1.mean():7.3f} {vh.mean():7.3f} {va.mean():7.3f} | {a_h:13.4f} {a_a:12.4f} {a_all:14.4f}")
    ov_rows.append(dict(feature=k, mean_1step=float(v1.mean()), mean_hop=float(vh.mean()), mean_a2=float(va.mean()), auroc_hop=a_h, auroc_a2=a_a, auroc_both=a_all))


#%% 5C. ZERO-LABEL Chat Workspace-vs-Motor Detector: at <|content_text|> AND strictly at <|message_model|>!
# Compare:
#   Answer-style chat (want <|content_text|>): clean-readout (ent+proc, 408) + broad (268)
#   Request-style chat (want <|message_model|>): um (118) + umg (92) + g-user (200) + g-topic (200) + g-emo (172) + g-lang (200)
print(f"\n{purple}=== Probe 5C: ZERO-LABEL Chat Mode Detector (@<|content_text|> AND strictly @<|message_model|>) ==={endc}", flush=True)
with safe_open("runs/sup/clean_states.safetensors", "pt") as f:
    H_cl_mm = f.get_tensor("states")[idx_1step].float()   # <|message_model|> (chat last token!)
    H_cl_ct = f.get_tensor("cstates")[idx_1step].float()  # <|content_text|> (appended!)
with safe_open("runs/sup/broad_states.safetensors", "pt") as f:
    H_br_mm = f.get_tensor("states").float()
    H_br_ct = f.get_tensor("cstates").float()

H_ans_mm = t.cat([H_cl_mm, H_br_mm], 0)  # [676, 48, 2304]
H_ans_ct = t.cat([H_cl_ct, H_br_ct], 0)  # [676, 48, 2304]

req_mm_list, req_ct_list, req_fams = [], [], []
for fam in ["um", "umg", "g-user", "g-topic", "g-emo", "g-lang"]:
    with safe_open(f"acts/e84/{fam}.safetensors", "pt") as f:
        for qid in sorted(f.keys()):
            a = f.get_tensor(qid)
            req_mm_list.append(a[:, -2].float())
            req_ct_list.append(a[:, -1].float())
            req_fams.append(fam)
H_req_mm = t.stack(req_mm_list)  # [982, 48, 2304]
H_req_ct = t.stack(req_ct_list)
req_fams = np.array(req_fams)


def chat_mode_features(H_48: t.Tensor, bs: int = 128):
    """Chunked strictly zero-label dynamical features from ONE token position (entering visits 0..47)."""
    think_id = tok("<|content_thinking|>", add_special_tokens=False)["input_ids"][0]
    keys = (
        "ent_44", "ent_46", "ent_47", "neg_pmax_46", "neg_pmax_47", "boiler_44", "boiler_46", "boiler_47",
        "p_think_47", "ent_36", "boiler_36", "w19_norm", "cos_b2_p23", "cos_c44_c47", "d2027_42", "d2027_44", "kl_j44_47",
    )
    out = {k: [] for k in keys}
    for i in range(0, len(H_48), bs):
        hb = H_48[i : i + bs]
        b2_p2 = hb[:, 24].cuda()
        b2_p3 = hb[:, 36].cuda()
        b3_p3 = hb[:, 42].cuda()
        c43 = hb[:, 43].cuda()
        c44 = hb[:, 44].cuda()
        c46 = hb[:, 46].cuda()
        c47 = hb[:, 47].cuda()

        lp44 = F.log_softmax(rms_norm(c44) @ U_g.T, dim=-1)
        lp46 = F.log_softmax(rms_norm(c46) @ U_g.T, dim=-1)
        lp47 = F.log_softmax(rms_norm(c47) @ U_g.T, dim=-1)
        lp36 = F.log_softmax(rms_norm(b2_p3 @ J36.T) @ U_g.T, dim=-1)
        lp44j = F.log_softmax(rms_norm(c44 @ J44.T) @ U_g.T, dim=-1)
        p44, p46, p47, p36 = lp44.exp(), lp46.exp(), lp47.exp(), lp36.exp()

        out["ent_44"].append((-(p44 * lp44).sum(-1)).cpu().numpy())
        out["ent_46"].append((-(p46 * lp46).sum(-1)).cpu().numpy())
        out["ent_47"].append((-(p47 * lp47).sum(-1)).cpu().numpy())
        out["neg_pmax_46"].append((-p46.max(dim=-1).values).cpu().numpy())
        out["neg_pmax_47"].append((-p47.max(dim=-1).values).cpu().numpy())
        out["boiler_44"].append(p44[:, is_boiler].sum(-1).cpu().numpy())
        out["boiler_46"].append(p46[:, is_boiler].sum(-1).cpu().numpy())
        out["boiler_47"].append(p47[:, is_boiler].sum(-1).cpu().numpy())
        out["p_think_47"].append(p47[:, think_id].cpu().numpy())
        out["ent_36"].append((-(p36 * lp36).sum(-1)).cpu().numpy())
        out["boiler_36"].append(p36[:, is_boiler].sum(-1).cpu().numpy())
        out["w19_norm"].append(((c44 - c43).norm(dim=-1) / c44.norm(dim=-1).clamp(min=1e-6)).cpu().numpy())
        out["cos_b2_p23"].append(F.cosine_similarity(b2_p2, b2_p3, dim=-1).cpu().numpy())
        out["cos_c44_c47"].append(F.cosine_similarity(c44, c47, dim=-1).cpu().numpy())
        out["d2027_42"].append(rms_norm(b3_p3)[:, 2027].cpu().numpy())
        out["d2027_44"].append(rms_norm(c44)[:, 2027].cpu().numpy())
        out["kl_j44_47"].append((p47 * (lp47 - lp44j)).sum(-1).cpu().numpy())
    tec()
    return {k: np.concatenate(v) for k, v in out.items()}


chat_rows = []
for pos_label, Ha, Hr in [("@<|content_text|>", H_ans_ct, H_req_ct), ("@<|message_model|> (1-POS!)", H_ans_mm, H_req_mm)]:
    fa = chat_mode_features(Ha)
    fr = chat_mode_features(Hr)
    print(f"\n{cyan}--- Chat Mode Separation {pos_label} (Request=1 vs Answer=0, ZERO LABELS) ---{endc}")
    print(f"{'feature':16s} | {'ans_m':>7} {'req_m':>7} | {'AUROC':>7} | {'best_acc':>8} | per-family TPR at best_acc (um/umg/usr/top/emo/lng)")
    for k in fa:
        va, vr = fa[k], fr[k]
        s_all = np.concatenate([vr, va])
        y_all = np.concatenate([np.ones(len(vr)), np.zeros(len(va))])
        au = auroc(s_all, y_all)
        # Flip sign if au < 0.5
        sgn = 1.0 if au >= 0.5 else -1.0
        au_abs = max(au, 1.0 - au)
        # Check threshold maximizing balanced accuracy (50% ans + 50% req)
        qs_th = np.quantile(sgn * s_all, np.linspace(0.05, 0.95, 91))
        best_ba, best_th = 0.0, 0.0
        for th in qs_th:
            tpr = (sgn * vr >= th).mean()
            tnr = (sgn * va < th).mean()
            ba = 0.5 * (tpr + tnr)
            if ba > best_ba:
                best_ba, best_th = ba, th
        f_tprs = [float((sgn * vr[req_fams == f] >= best_th).mean()) for f in ["um", "umg", "g-user", "g-topic", "g-emo", "g-lang"]]
        ans_tnr = float((sgn * va < best_th).mean())
        if au_abs >= 0.70 or k in ("boiler_46", "boiler_47", "ent_46", "ent_47", "p_think_47", "cos_c44_c47"):
            print(f"{k:16s} | {va.mean():7.3f} {vr.mean():7.3f} | {au_abs:7.4f} | {best_ba:8.3f} (tnr={ans_tnr:.2f}) | " + "/".join(f"{x:.2f}" for x in f_tprs))
        chat_rows.append(dict(pos=pos_label, feature=k, ans_mean=float(va.mean()), req_mean=float(vr.mean()), auroc=au_abs, bal_acc=float(best_ba), ans_tnr=ans_tnr, fam_tprs=f_tprs))

    # ALSO test: Strict Leave-One-Family-Out linear probe AT <|message_model|> using Multi-Block [6, 36, 42, 44, 46] vs single v44!
    if "1-POS" in pos_label:
        print(f"\n{cyan}--- Bonus Check: Strict Leave-One-Family-Out Linear Probe STRICTLY AT <|message_model|> (1-pos compliant!) ---{endc}")
        for tag, vs in [("v44 only (E86 baseline)", [44]), ("MultiBlock [6,36,42,44,46]", [6, 36, 42, 44, 46]), ("All-coda [42,44,46,47]", [42, 44, 46, 47])]:
            Xa = rms_norm(Ha[:, vs]).flatten(1).cuda()
            Xr = rms_norm(Hr[:, vs]).flatten(1).cuda()
            # 2-fold split on answer prompts, LOFO on request families!
            half = len(Xa) // 2
            lofo_tprs, lofo_tnrs = {}, []
            for held_fam in ["um", "umg", "g-user", "g-topic", "g-emo", "g-lang"]:
                m_tr = req_fams != held_fam
                m_te = req_fams == held_fam
                Xtr = t.cat([Xa[:half], Xr[m_tr]], 0)
                Ytr = t.cat([t.zeros(half, device="cuda"), t.ones(int(m_tr.sum()), device="cuda")])
                # Ridge linear classifier with centering
                mx = Xtr.mean(0)
                Xc = Xtr - mx
                # Dual ridge (N x N is tiny: ~1100 x 1100 -> instant!)
                K = Xc @ Xc.T
                K.diagonal().add_(100.0)
                alpha_c = t.linalg.solve(K, Ytr - Ytr.mean())
                w_lin = Xc.T @ alpha_c
                b_lin = Ytr.mean() - (mx @ w_lin)
                # Evaluate on held-out half of answer prompts AND held-out request family
                sa = (Xa[half:] @ w_lin + b_lin).cpu().numpy()
                sr = (Xr[m_te] @ w_lin + b_lin).cpu().numpy()
                lofo_tprs[held_fam] = float((sr > 0.5).mean())
                lofo_tnrs.append(float((sa <= 0.5).mean()))
            print(f"  {tag:28s}: ans_TNR={np.mean(lofo_tnrs):.3f} | req_LOFO_TPR={np.mean(list(lofo_tprs.values())):.3f} | " + " ".join(f"{f}={v:.2f}" for f, v in lofo_tprs.items()))

with open(f"{OUT}/probe5_spatiotemporal.json", "w") as f:
    json.dump({"wb_rows": wb_rows, "seq_scan_rows": seq_scan_rows, "ov_rows": ov_rows, "chat_rows": chat_rows}, f, indent=2)
print(f"\n{green}Saved {OUT}/probe5_spatiotemporal.json{endc}", flush=True)
