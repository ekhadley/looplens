#%% E113 Probe 6:
#   6A: Audit the exact token positions where zero-label J36/J44 hits gold in g-held, assoc, rba, um, g-user, g-lang, g-emo, g-topic
#       (checking FULL-prompt mention vs non-mention, exact delimiter roles, and printing concrete examples so we never fool ourselves!).
#   6B: Pure Information-Theoretic Zero-Label Motor-Flush Detector: D_KL(p_coda || p_FW) and FineWeb top-K background mass
#       (ZERO hand-written words! Purely computed from acts/fwcache token frequencies!) across ALL chat sets:
#       clean-ent, clean-proc, broad, cand (mmh, chain, assoc), cand2 (rba), shift (sh-chat, sh-achat, sh-aword, sh-noturn), e84 (um..g-lang).
#   6C: Zero-Label Delimiter Workspace Selector: among structural delimiters in a prompt (sentence ends, newlines, <|end_message|>, <|message_model|>, <|content_text|>),
#       can pure information-theoretic metrics pick the optimal workspace position per prompt?
import json
import os
from glob import glob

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


J36 = load_J("nxgorh-p3", 36)
J44 = load_J("nxgorh-p3", 44)


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    all_s = np.concatenate([pos, neg])
    order = np.argsort(all_s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(all_s) + 1)
    _, inv, cnt = np.unique(all_s, return_inverse=True, return_counts=True)
    if (cnt > 1).any():
        ranks = (np.bincount(inv, weights=ranks) / cnt)[inv]
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


#%% Build pure FineWeb unigram background distribution p_FW from all 19 training shards (2.49M tokens!)
print(f"{gray}Computing exact FineWeb unigram distribution p_FW from 19 fwcache shards...{endc}", flush=True)
fw_paths = sorted(glob("acts/fwcache/cache/shard_*_out.safetensors"))[:19]
counts = t.zeros(V_SIZE, dtype=t.long)
for p in fw_paths:
    with safe_open(p, "pt") as f:
        ids = f.get_tensor("ids").flatten()
        counts += t.bincount(ids, minlength=V_SIZE)
# Laplace smoothing (alpha = 0.5) so log p_FW is finite everywhere
p_fw = (counts.float() + 0.5)
p_fw = (p_fw / p_fw.sum()).cuda()
log_p_fw = p_fw.log()

# Pure corpus-derived background masks (top-K FineWeb tokens OR special tokens starting with <|)
is_special = t.tensor([s.startswith("<|") and s.endswith("|>") for s in VOCAB_STR], device="cuda", dtype=t.bool)
fw_top_masks = {}
for K in [50, 100, 250, 500, 1000]:
    m = is_special.clone()
    m[counts.topk(K).indices.cuda()] = True
    fw_top_masks[K] = m
print(f"{green}Built p_FW over {int(counts.sum()):,} FineWeb tokens. Top-15 FW tokens: {[VOCAB_STR[i] for i in counts.topk(15).indices.tolist()]}{endc}", flush=True)


#%% 6A. Inspect EXACT token positions where zero-label J36/J44 hits gold in g-held, assoc, rba, g-user, g-emo, g-lang!
print(f"\n{purple}=== Probe 6A: Honest Audit of Where Zero-Label J36/J44 Hits Gold (Checking Exact Prompt Mentions!) ==={endc}", flush=True)
qs_e84_map = {q["id"]: q for q in (load_jsonl("data/e84.jsonl") + load_jsonl("data/um.jsonl") + load_jsonl("data/umgen.jsonl"))}

def audit_family_positions(fam_name: str, items: list[tuple[dict, t.Tensor]], n_show: int = 4):
    """Distinguish literal prompt-gold echo (anywhere <= pos) vs genuine non-mentioned latent, and histogram token roles!"""
    role_hits = {}  # role -> [gold_hit_count, dist_hit_count, total_count]
    prompt_has_gold = 0
    hit_at_non_mention_pos = 0
    examples = []
    for idx_q, (q, a) in enumerate(items[:100]):
        gold = q["intermediate"]
        opts = q["options"]
        dists = [o for o in opts if o != gold]
        seq_len = a.shape[1]
        p_ids = tok(q["model_input"], add_special_tokens=False)["input_ids"]
        p_toks = [VOCAB_STR[i] for i in p_ids]
        while len(p_toks) < seq_len:
            p_toks.append("<|content_text|>")
        p_toks = p_toks[:seq_len]
        if gold.lower() in q["model_input"].lower():
            prompt_has_gold += 1

        t44 = (rms_norm(a[44].cuda().float() @ J44.T) @ U_g.T).topk(10, dim=-1).indices.cpu().tolist()
        t36 = (rms_norm(a[36].cuda().float() @ J36.T) @ U_g.T).topk(10, dim=-1).indices.cpu().tolist()

        # Find sentence-end / newline / closing-quote / template positions
        hit_positions = []
        for pos in range(seq_len):
            v44, _ = judge.line_vote([VOCAB_STR[j] for j in t44[pos]], opts)
            v36, _ = judge.line_vote([VOCAB_STR[j] for j in t36[pos]], opts)
            g_hit = int(v44 == gold or v36 == gold)
            d_hit = int((v44 in dists) or (v36 in dists))
            tk = p_toks[pos]
            if pos == seq_len - 1:
                role = "last(-1)"
            elif pos == seq_len - 2:
                role = "penult(-2)"
            elif tk == "<|end_message|>":
                role = "<|end_msg|>"
            elif "\n" in tk:
                role = "newline"
            elif tk.strip() in (".", "!", "?", '."', '?"', ".'"):
                role = "sent_end"
            elif tk.strip() in (",", ";", ":"):
                role = "clause_punc"
            else:
                role = "content_tok"
            st = role_hits.setdefault(role, [0, 0, 0])
            st[0] += g_hit; st[1] += d_hit; st[2] += 1
            if g_hit:
                hit_positions.append((pos, tk, [VOCAB_STR[j] for j in t44[pos][:3]]))

        # Check if gold is hit at a position AFTER any literal occurrence of gold (distance >= 5) or when gold not in prompt
        gold_mention_pos = [p for p, tk in enumerate(p_toks) if judge.names(tk, gold)]
        far_hits = [x for x in hit_positions if not any(abs(x[0] - mp) <= 4 for mp in gold_mention_pos)]
        if far_hits:
            hit_at_non_mention_pos += 1
        if idx_q < n_show:
            examples.append((q["id"], gold, gold_mention_pos, [(p, repr(tk), top3) for p, tk, top3 in hit_positions[-4:]]))

    n_used = min(len(items), 100)
    print(f"\n{cyan}Family {fam_name} (n={n_used}): gold_literal_in_prompt={prompt_has_gold/n_used:.2f} | non-near-mention_hit={hit_at_non_mention_pos/n_used:.2f}{endc}")
    for role in ["last(-1)", "penult(-2)", "<|end_msg|>", "newline", "sent_end", "clause_punc", "content_tok"]:
        if role in role_hits:
            g, d, tot = role_hits[role]
            print(f"    {role:12s}: gold={g/tot:.3f} vs dist={d/tot:.3f} (n_toks={tot})")
    for qid, gold, mpos, fh in examples[:3]:
        print(f"    ex {qid} gold={gold!r} mention_pos={mpos} -> last hits: {fh}")


for fam in ["g-held", "g-user", "g-emo", "g-lang", "um"]:
    with safe_open(f"acts/e84/{fam}.safetensors", "pt") as f:
        items = [(qs_e84_map[qid], f.get_tensor(qid)) for qid in sorted(f.keys()) if qid in qs_e84_map]
    audit_family_positions(fam, items, n_show=3)

qs_cand = load_jsonl("data/cand.jsonl")
for fam in ["assoc"]:
    sub = [q for q in qs_cand if q["family"] == fam and os.path.exists(f"acts/cand/{q['id']}.pt")][:100]
    audit_family_positions("cand-assoc", [(q, t.load(f"acts/cand/{q['id']}.pt", map_location="cpu")) for q in sub], n_show=3)

qs_cand2 = load_jsonl("data/cand2.jsonl")
for fam in ["rba"]:
    sub = [q for q in qs_cand2 if q["family"] == fam and os.path.exists(f"acts/e45/{q['id']}.pt")][:100]
    audit_family_positions("cand2-rba", [(q, t.load(f"acts/e45/{q['id']}.pt", map_location="cpu")) for q in sub], n_show=3)


#%% 6B. Pure Information-Theoretic Zero-Label Motor-Flush Detector across ALL Chat Families!
# Compare D_KL(p_coda || p_FW) and FW top-K background mass (ZERO hand-written words!) across:
#   Answer-style chat (want <|content_text|>): clean-ent, clean-proc, broad, cand-mmh, cand-chain, shift (sh-chat, sh-achat)
#   Request-style chat (want <|message_model|>): um, umg, g-user, g-topic, g-emo, g-lang, cand-assoc, cand2-rba
print(f"\n{purple}=== Probe 6B: Pure Information-Theoretic Motor-Flush Detector D_KL(p_coda || p_FW) across ALL Chat Families ==={endc}", flush=True)


def info_features_at_pos(H_48: t.Tensor, bs: int = 128):
    """Strictly zero-label, zero-wordlist information-theoretic features from coda v44..47."""
    keys = ["kl_fw_44", "kl_fw_46", "kl_fw_47", "neg_surp_46", "neg_surp_47", "ent_46", "fw100_46", "fw100_47", "fw250_46", "fw250_47", "fw500_47", "top1_log_pfw_47"]
    out = {k: [] for k in keys}
    for i in range(0, len(H_48), bs):
        hb = H_48[i : i + bs]
        c44 = hb[:, 44].cuda().float()
        c46 = hb[:, 46].cuda().float()
        c47 = hb[:, 47].cuda().float()
        lp44 = F.log_softmax(rms_norm(c44) @ U_g.T, dim=-1)
        lp46 = F.log_softmax(rms_norm(c46) @ U_g.T, dim=-1)
        lp47 = F.log_softmax(rms_norm(c47) @ U_g.T, dim=-1)
        p44, p46, p47 = lp44.exp(), lp46.exp(), lp47.exp()

        # KL(p || p_FW) = sum p * (log p - log p_FW) -> HIGH for specific rare answers, LOW for high-freq boilerplate!
        # Cross-entropy H(p, p_FW) = -sum p * log p_FW -> HIGH for rare answers, LOW for common boilerplate!
        out["kl_fw_44"].append((p44 * (lp44 - log_p_fw[None, :])).sum(-1).cpu().numpy())
        out["kl_fw_46"].append((p46 * (lp46 - log_p_fw[None, :])).sum(-1).cpu().numpy())
        out["kl_fw_47"].append((p47 * (lp47 - log_p_fw[None, :])).sum(-1).cpu().numpy())
        out["neg_surp_46"].append((p46 * log_p_fw[None, :]).sum(-1).cpu().numpy())  # -H(p46, p_FW): HIGHER = more boilerplate!
        out["neg_surp_47"].append((p47 * log_p_fw[None, :]).sum(-1).cpu().numpy())
        out["ent_46"].append((-(p46 * lp46).sum(-1)).cpu().numpy())
        out["fw100_46"].append(p46[:, fw_top_masks[100]].sum(-1).cpu().numpy())
        out["fw100_47"].append(p47[:, fw_top_masks[100]].sum(-1).cpu().numpy())
        out["fw250_46"].append(p46[:, fw_top_masks[250]].sum(-1).cpu().numpy())
        out["fw250_47"].append(p47[:, fw_top_masks[250]].sum(-1).cpu().numpy())
        out["fw500_47"].append(p47[:, fw_top_masks[500]].sum(-1).cpu().numpy())
        top1_47 = lp47.argmax(dim=-1)
        out["top1_log_pfw_47"].append(log_p_fw[top1_47].cpu().numpy())  # HIGHER (less negative) = more frequent background token!
    tec()
    return {k: np.concatenate(v) for k, v in out.items()}


# Load all chat families' <|content_text|> states (where available) AND <|message_model|> states
chat_groups = {}  # fam_name -> (is_request_style, H_ct)
qs_clean = load_jsonl("data/clean.jsonl")
idx_ent = [i for i, q in enumerate(qs_clean) if q["family"] == "readout" and q["groups"]["kind"] in ("athlete", "landmark", "musician")]
idx_proc = [i for i, q in enumerate(qs_clean) if q["family"] == "readout" and q["groups"]["kind"] not in ("athlete", "landmark", "musician")]
with safe_open("runs/sup/clean_states.safetensors", "pt") as f:
    cs_clean = f.get_tensor("cstates")
    chat_groups["clean-ent"] = (0, cs_clean[idx_ent])
    chat_groups["clean-proc"] = (0, cs_clean[idx_proc])
with safe_open("runs/sup/broad_states.safetensors", "pt") as f:
    chat_groups["broad"] = (0, f.get_tensor("cstates"))
with safe_open("runs/sup/cand_states.safetensors", "pt") as f:
    cs_cand = f.get_tensor("cstates")
    for fam, is_req in [("mmh", 0), ("chain", 0), ("assoc", 1)]:
        idxs = [i for i, q in enumerate(qs_cand) if q["family"] == fam]
        chat_groups[f"cand-{fam}"] = (is_req, cs_cand[idxs])

# Shift chat families from acts/e57_shift (check if they have <|content_text|> appended!)
qs_shift = load_jsonl("data/shift.jsonl")
for fam in ["sh-chat", "sh-achat"]:
    sub = [q for q in qs_shift if q["family"] == fam and os.path.exists(f"acts/e57_shift/{q['id']}.pt")]
    if sub:
        # check last token length vs model_input length
        q0 = sub[0]
        a0 = t.load(f"acts/e57_shift/{q0['id']}.pt", map_location="cpu")
        n_tok = len(tok(q0["model_input"], add_special_tokens=False)["input_ids"])
        if a0.shape[1] == n_tok + 1:  # has <|content_text|> appended!
            chat_groups[fam] = (0, t.stack([t.load(f"acts/e57_shift/{q['id']}.pt", map_location="cpu")[:, -1] for q in sub]))

# E84 request-style families
for fam in ["um", "umg", "g-user", "g-topic", "g-emo", "g-lang"]:
    with safe_open(f"acts/e84/{fam}.safetensors", "pt") as f:
        chat_groups[fam] = (1, t.stack([f.get_tensor(qid)[:, -1] for qid in sorted(f.keys())]))

feats_by_fam = {fam: info_features_at_pos(H) for fam, (_, H) in chat_groups.items()}

# Compute pooled AUROC (request=1 vs answer=0) AND per-family means for each pure information-theoretic feature!
print(f"{'feature':16s} | {'AUROC':>7} | {'bal_acc':>7} | {'ans_fams (ent/prc/brd/mmh/chn)':>31s} | {'req_fams (um/umg/usr/top/emo/lng/asc)':>37s}")
info_summary = []
for k in ["kl_fw_46", "kl_fw_47", "neg_surp_46", "neg_surp_47", "fw100_46", "fw100_47", "fw250_47", "fw500_47", "top1_log_pfw_47"]:
    ans_vals = np.concatenate([feats_by_fam[f][k] for f, (r, _) in chat_groups.items() if r == 0])
    req_vals = np.concatenate([feats_by_fam[f][k] for f, (r, _) in chat_groups.items() if r == 1])
    au = auroc(np.concatenate([req_vals, ans_vals]), np.concatenate([np.ones(len(req_vals)), np.zeros(len(ans_vals))]))
    sgn = 1.0 if au >= 0.5 else -1.0
    au_abs = max(au, 1.0 - au)
    # Find threshold maximizing balanced accuracy across families
    s_all = sgn * np.concatenate([req_vals, ans_vals])
    best_ba, best_th = 0.0, 0.0
    for th in np.quantile(s_all, np.linspace(0.05, 0.95, 91)):
        ba = 0.5 * ((sgn * req_vals >= th).mean() + (sgn * ans_vals < th).mean())
        if ba > best_ba:
            best_ba, best_th = ba, th
    ans_rates = [float((sgn * feats_by_fam[f][k] < best_th).mean()) for f in ["clean-ent", "clean-proc", "broad", "cand-mmh", "cand-chain"] if f in feats_by_fam]
    req_rates = [float((sgn * feats_by_fam[f][k] >= best_th).mean()) for f in ["um", "umg", "g-user", "g-topic", "g-emo", "g-lang", "cand-assoc"] if f in feats_by_fam]
    print(f"{k:16s} | {au_abs:7.4f} | {best_ba:7.3f} | " + "/".join(f"{x:.2f}" for x in ans_rates).rjust(31) + " | " + "/".join(f"{x:.2f}" for x in req_rates).rjust(37))
    info_summary.append(dict(feature=k, auroc=au_abs, bal_acc=float(best_ba), th=float(best_th), sign=sgn, ans_rates=ans_rates, req_rates=req_rates))

with open(f"{OUT}/probe6_info_positions.json", "w") as f:
    json.dump({"info_summary": info_summary}, f, indent=2)
print(f"\n{green}Saved {OUT}/probe6_info_positions.json{endc}", flush=True)
