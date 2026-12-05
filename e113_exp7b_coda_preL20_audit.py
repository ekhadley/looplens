#%% E113 Experiment 7B: Complete Audit of Pre-L20 Swap-Faithful Coda Lineups (`42-44`, `42-43` vs `42-46`)
# and `E113-CodaAR` (pre-L20 swap-faithful coda + zero-label pre-coda lines + strict conversational-opener flush check)
# across ALL benchmarks in runs/e91/box/: S_one (broad, cand, cand2, shift), S_new (e84+um+umg), E92 (7-OOD),
# E62 same-type chains (ans-in-opt), Shift ans-in-opt, AND exact full-position swap faithfulness!
import json
import os

import numpy as np
import torch as t
import torch.nn.functional as F
from safetensors import safe_open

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


def load_e91(prefix: str, reader: str) -> dict:
    return json.load(open(f"runs/e91/box/{prefix}_{reader}_tokens.json"))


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


def load_J(arm: str, s: int, key: str = "J_mean") -> t.Tensor:
    ARMS = {"nxgorh-p3": ("weights/e73/nxgorh-p3-fw0-32", [0, 1])}
    folder, chunks = ARMS[arm]
    tot, n = 0.0, 0.0
    for c in chunks:
        with safe_open(f"{folder}/sums_{c:03d}.safetensors", "pt") as f:
            row = f.get_tensor("idx").tolist().index(s)
            cnt = float(f.get_tensor("count")[row].item())
            tot = tot + f.get_slice(key)[row]
            n += cnt
    return (tot / n).float().cuda()


JN = {s: load_J("nxgorh-p3", s) for s in [24, 32, 33, 34, 35, 36, 43, 44, 46]}


def j_read(H_v: t.Tensor, Jm: t.Tensor | None, bs: int = 1024) -> list[list[str]]:
    out = []
    for i in range(0, len(H_v), bs):
        x = H_v[i : i + bs].cuda().float()
        if Jm is not None:
            x = x @ Jm.T
        idxs = (rms_norm(x) @ U_g.T).topk(10, dim=-1).indices.cpu().tolist()
        out.extend([[VOCAB_STR[j] for j in row] for row in idxs])
    return out


#%% 1. Benchmark 4: E62 Same-Type Chains WITH FINAL ANSWER IN OPTIONS (385 q) — per visit & per lineup!
print(f"{purple}=== Benchmark 4: E62 Same-Type Chains WITH FINAL ANSWER IN OPTIONS (385 q) ==={endc}", flush=True)
qs_e62 = load_jsonl("data/e62_chain.jsonl")
m_codas = load_e91("e62_chain", "e91-codas")
m_coda = load_e91("e62_chain", "e91-coda")
m_jump0 = load_e91("e62_chain", "jump0")
m_model = load_e91("e62_chain", "model")

# Per-visit breakdown of e91-codas & e91-coda (gold vs answer vote rate!)
print(f"{cyan}Per-visit gold vs answer votes on E62 same-type chains:{endc}")
for rname, rmap in [("e91-codas", m_codas), ("e91-coda", m_coda), ("jump0", m_jump0)]:
    vs = sorted(next(iter(rmap.values())).keys(), key=int)
    parts = []
    for v in vs:
        sc = judge.score_readouts(qs_e62, [[rmap[q["id"]][v]] for q in qs_e62])
        parts.append(f"v{v}:{sc['gold_vote_rate']:.2f}/{sc['wrong_vote_rate']:.2f}")
    print(f"  {rname:10s}: " + " | ".join(parts))

e62_lineups = {
    "model (unedited)": [[m_model[q["id"]]["46"]] for q in qs_e62],
    "jump0 (36-41, 0-edit)": [[m_jump0[q["id"]][v] for v in ("36", "37", "38", "39", "40", "41")] for q in qs_e62],
    "e91-codas (42-46 orig)": [[m_codas[q["id"]][v] for v in ("42", "43", "44", "45", "46")] for q in qs_e62],
    "e91-codas (42-44 preL20)": [[m_codas[q["id"]][v] for v in ("42", "43", "44")] for q in qs_e62],
    "e91-codas (42-43 preL19)": [[m_codas[q["id"]][v] for v in ("42", "43")] for q in qs_e62],
    "e91-codas (43-44)": [[m_codas[q["id"]][v] for v in ("43", "44")] for q in qs_e62],
    "e91-coda  (42-46 orig)": [[m_coda[q["id"]][v] for v in ("42", "43", "44", "45", "46")] for q in qs_e62],
    "e91-coda  (42-44 preL20)": [[m_coda[q["id"]][v] for v in ("42", "43", "44")] for q in qs_e62],
    "e91-coda  (42-43 preL19)": [[m_coda[q["id"]][v] for v in ("42", "43")] for q in qs_e62],
}
e62_res = {}
for nm, lns in e62_lineups.items():
    sc = judge.score_readouts(qs_e62, lns)
    e62_res[nm] = (dict(pass_rate=sc["pass_rate"], gold_v=sc["gold_vote_rate"], wrong_v=sc["wrong_vote_rate"]), sc["passes"])
    print(f"  {nm:28s}: pass={sc['pass_rate']:.3f} | gold_v={sc['gold_vote_rate']:.3f} | wrong_v={sc['wrong_vote_rate']:.3f}")

for base_nm, cut_nm in [
    ("e91-codas (42-46 orig)", "e91-codas (42-44 preL20)"),
    ("e91-codas (42-46 orig)", "e91-codas (42-43 preL19)"),
    ("e91-coda  (42-46 orig)", "e91-coda  (42-44 preL20)"),
    ("e91-coda  (42-46 orig)", "e91-coda  (42-43 preL19)"),
]:
    d, lo, hi = paired_bootstrap_ci(e62_res[cut_nm][1], e62_res[base_nm][1])
    print(f"  CI E62 [{cut_nm} - {base_nm}]: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")


#%% 2. Benchmark 5: S_one (broad, cand, cand2 without conj, shift), Shift ans-in-opt, AND Cand ans-in-opt!
print(f"\n{purple}=== Benchmark 5: Full S_one (broad/cand/cand2/shift) & Answer-in-Options (Shift + Cand) ==={endc}", flush=True)
qs_broad = load_jsonl("data/broad.jsonl")
qs_cand = load_jsonl("data/cand.jsonl")
qs_cand2 = [q for q in load_jsonl("data/cand2.jsonl") if q["family"] != "conj"]
qs_shift = load_jsonl("data/shift.jsonl")
qs_all_s1 = qs_broad + qs_cand + qs_cand2 + qs_shift
# One-token golds (matching E51's S_one definition!)
def is_one_tok(q):
    g = q["intermediate"]
    return any(len(tok(s, add_special_tokens=False)["input_ids"]) == 1 for s in (g, " " + g))

s1_fams = np.array([q["family"] for q in qs_all_s1])
s1_1tok = np.array([is_one_tok(q) for q in qs_all_s1])
idx_shA, qs_shA = make_ans_in_opt(qs_shift)
idx_cndA, qs_cndA = make_ans_in_opt(qs_cand)

# Merge e91 maps across broad, cand, cand2, shift
maps_all = {}
for rname in ("e91-codas", "e91-coda", "jump0"):
    d = {}
    for pref in ("broad", "cand", "cand2", "shift"):
        d.update(load_e91(pref, rname))
    maps_all[rname] = d

s1_res = {}
print(f"{'method':28s} | {'S_one':>5} {'S_all':>5} | {'broad':>5} {'cand':>5} {'cand2':>5} {'shift':>5} | {'sh_A':>5} {'cnd_A':>5}")
for nm, rname, vs in [
    ("jump0 (36-41, 0-edit)", "jump0", ("36", "37", "38", "39", "40", "41")),
    ("e91-codas (42-46 orig)", "e91-codas", ("42", "43", "44", "45", "46")),
    ("e91-codas (42-44 preL20)", "e91-codas", ("42", "43", "44")),
    ("e91-codas (42-43 preL19)", "e91-codas", ("42", "43")),
    ("e91-codas (43-44)", "e91-codas", ("43", "44")),
    ("e91-coda  (42-46 orig)", "e91-coda", ("42", "43", "44", "45", "46")),
    ("e91-coda  (42-44 preL20)", "e91-coda", ("42", "43", "44")),
    ("e91-coda  (42-43 preL19)", "e91-coda", ("42", "43")),
]:
    mp = maps_all[rname]
    l_all = [[mp[q["id"]][v] for v in vs] for q in qs_all_s1]
    sc_all = judge.score_readouts(qs_all_s1, l_all)
    p = sc_all["passes"]
    # Unweighted mean over families (one-token golds, >=10 items per fam)
    u_fams = sorted(set(s1_fams))
    f_1t = [float(p[(s1_fams == f) & s1_1tok].mean()) for f in u_fams if ((s1_fams == f) & s1_1tok).sum() >= 10]
    f_all = [float(p[s1_fams == f].mean()) for f in u_fams if (s1_fams == f).sum() >= 10]
    s_one = float(np.mean(f_1t))
    s_all_m = float(np.mean(f_all))

    n_br, n_cn, n_c2, n_sh = len(qs_broad), len(qs_cand), len(qs_cand2), len(qs_shift)
    p_br = float(p[:n_br].mean())
    p_cn = float(p[n_br : n_br + n_cn].mean())
    p_c2 = float(p[n_br + n_cn : n_br + n_cn + n_c2].mean())
    p_sh = float(p[n_br + n_cn + n_c2 :].mean())

    shA_sc = judge.score_readouts(qs_shA, [[mp[q["id"]][v] for v in vs] for q in qs_shA])
    cndA_sc = judge.score_readouts(qs_cndA, [[mp[q["id"]][v] for v in vs] for q in qs_cndA])
    print(f"{nm:28s} | {s_one:5.3f} {s_all_m:5.3f} | {p_br:5.3f} {p_cn:5.3f} {p_c2:5.3f} {p_sh:5.3f} | {shA_sc['pass_rate']:5.3f} {cndA_sc['pass_rate']:5.3f}")
    s1_res[nm] = (dict(S_one=s_one, S_all=s_all_m, broad=p_br, cand=p_cn, cand2=p_c2, shift=p_sh, shift_A=shA_sc["pass_rate"], cand_A=cndA_sc["pass_rate"]), p, shA_sc["passes"], cndA_sc["passes"])

for base_nm, cut_nm in [
    ("e91-codas (42-46 orig)", "e91-codas (42-44 preL20)"),
    ("e91-coda  (42-46 orig)", "e91-coda  (42-44 preL20)"),
]:
    d_sh, lo_sh, hi_sh = paired_bootstrap_ci(s1_res[cut_nm][2], s1_res[base_nm][2])
    d_cn, lo_cn, hi_cn = paired_bootstrap_ci(s1_res[cut_nm][3], s1_res[base_nm][3])
    print(f"  CI [{cut_nm} - {base_nm}]: shift_A={d_sh:+.3f} [{lo_sh:+.3f},{hi_sh:+.3f}] | cand_A={d_cn:+.3f} [{lo_cn:+.3f},{hi_cn:+.3f}]")


#%% 3. Clean Swap-Faithful S_new Boost WITHOUT hurting E92 or g-art!
# Test STRICT conversational-opener flush detector (only fires when model starts a multi-sentence reply like Sure/Here/Certainly/Below/Of course/Dear/I/Yes/To, NOT 'The'/'A'/'It'!)
# AND check on S_new, E92, broad, clean!
print(f"\n{purple}=== Benchmark 6: Strict Opener-Flush Switch on e91-codas (42-44) vs orig (42-46) across S_new, E92, Broad ==={endc}", flush=True)
STRICT_OPENERS = {"sure", "here", "certainly", "below", "absolutely", "dear", "hello", "hi", "hey", "great", "happy", "of", "i", "yes", "to", "let", "once"}
is_strict_op = t.tensor(
    [(s.startswith("<|") and s.endswith("|>")) or (s.strip().lower() in STRICT_OPENERS) for s in VOCAB_STR],
    device="cuda", dtype=t.bool,
)

def op_prob(H_47: t.Tensor, bs: int = 256) -> np.ndarray:
    vals = []
    for i in range(0, len(H_47), bs):
        p = F.softmax(rms_norm(H_47[i : i + bs].cuda().float()) @ U_g.T, dim=-1)
        vals.append(p[:, is_strict_op].sum(-1).cpu().numpy())
    return np.concatenate(vals)

# Check strict opener fire rate on clean-chat (408), broad (268), E92-chat, g-art, and S_new 6 request fams!
qs_e84_all = load_jsonl("data/e84.jsonl") + load_jsonl("data/um.jsonl") + load_jsonl("data/umgen.jsonl")
qs_e84_map = {q["id"]: q for q in qs_e84_all}
SNEW_FAMS = ["um", "umg", "g-user", "g-topic", "g-emo", "g-lang", "g-art", "g-mlt", "g-held", "g-poem"]
e84_qs, e84_mm, e84_ct, e84_fam_arr, e84_is_chat = [], [], [], [], []
for fam in SNEW_FAMS:
    with safe_open(f"acts/e84/{fam}.safetensors", "pt") as f:
        for qid in sorted(f.keys()):
            if qid not in qs_e84_map: continue
            q = qs_e84_map[qid]; a = f.get_tensor(qid)
            is_c = "<|message_model|>" in q["model_input"]
            e84_qs.append(q); e84_ct.append(a[:, -1]); e84_mm.append(a[:, -2] if is_c else a[:, -1])
            e84_fam_arr.append(fam); e84_is_chat.append(is_c)
H_e84_ct, H_e84_mm = t.stack(e84_ct), t.stack(e84_mm)
e84_fam_arr, e84_is_chat = np.array(e84_fam_arr), np.array(e84_is_chat)

# Also check E92 test & broad
qs_e92_te = [q for q in load_jsonl("data/e92.jsonl") if q["split"] == "test"]
e92_idx_te = [i for i, q in enumerate(load_jsonl("data/e92.jsonl")) if q["split"] == "test"]
with safe_open("runs/e92/states.safetensors", "pt") as f:
    H_e92_ct = f.get_tensor("states")[e92_idx_te]
    H_e92_mm = f.get_tensor("mstates")[e92_idx_te]
e92_is_chat = np.array(["<|message_model|>" in q["model_input"] for q in qs_e92_te])
e92_kinds = np.array([q["groups"]["kind"] for q in qs_e92_te])

with safe_open("runs/sup/broad_states.safetensors", "pt") as f:
    H_br_ct = f.get_tensor("cstates")

op_e84 = op_prob(H_e84_ct[:, 47])
op_e92 = op_prob(H_e92_ct[:, 47])
op_br = op_prob(H_br_ct[:, 47])
print(f"{gray}Strict opener > 0.7 fire rate: broad={float((op_br>0.7).mean()):.3f}, E92-chat={float((op_e92[e92_is_chat]>0.7).mean()):.3f}, " +
      ", ".join(f"{f}:{float((op_e84[e84_fam_arr==f]>0.7).mean()):.2f}" for f in SNEW_FAMS[:8]) + f"{endc}")

# Check S_new and E92 if we use e91-codas (42-44) normally, AND ONLY when strict_opener > 0.7 AND e91-codas fails?
# Wait — NO cheating with oracle! Just strictly zero-label: when op_prob > 0.7, read <|message_model|> with zero-label J-lens (24, 32-36, 43-46)!
def mm_zero_10(H_mm_sub):
    slots = [j_read(H_mm_sub[:, v], JN[v] if v != 45 else None) for v in [24, 32, 33, 34, 35, 36, 43, 44, 45, 46]]
    return [[slots[l][i] for l in range(10)] for i in range(len(H_mm_sub))]

e91_codas_e84, e91_coda_e84 = {}, {}
for pref in ("e84", "um", "umgen"):
    e91_codas_e84.update(load_e91(pref, "e91-codas"))
    e91_coda_e84.update(load_e91(pref, "e91-coda"))
e91_codas_e92 = load_e91("e92", "e91-codas")
e91_coda_e92 = load_e91("e92", "e91-coda")

mm_e84 = mm_zero_10(H_e84_mm)
mm_e92 = mm_zero_10(H_e92_mm)

for th in [0.7, 0.9]:
    for rname, m84, m92, vs in [
        ("codas42-44", e91_codas_e84, e91_codas_e92, ("42", "43", "44")),
        ("coda42-44", e91_coda_e84, e91_coda_e92, ("42", "43", "44")),
    ]:
        fl84 = e84_is_chat & (op_e84 > th)
        fl92 = e92_is_chat & (op_e92 > th)
        l84 = [mm_e84[i] if fl84[i] else [m84[q["id"]][v] for v in vs] for i, q in enumerate(e84_qs)]
        l92 = [mm_e92[i] if fl92[i] else [m92[q["id"]][v] for v in vs] for i, q in enumerate(qs_e92_te)]
        p84 = judge.score_readouts(e84_qs, l84)["passes"]
        p92 = judge.score_readouts(qs_e92_te, l92)["passes"]
        snew_m = float(np.mean([p84[e84_fam_arr == f].mean() for f in SNEW_FAMS]))
        sreq_m = float(np.mean([p84[e84_fam_arr == f].mean() for f in SNEW_FAMS[:6]]))
        e92_m = float(np.mean([p92[e92_kinds == k].mean() for k in sorted(set(e92_kinds))]))
        print(f"  {rname} + strictOp>{th:.1f}: S_new={snew_m:.3f} (6req={sreq_m:.3f}, um={p84[e84_fam_arr=='um'].mean():.2f}, lng={p84[e84_fam_arr=='g-lang'].mean():.2f}, art={p84[e84_fam_arr=='g-art'].mean():.2f}) | E92_7={e92_m:.3f}")


#%% 4. Exact Swap Faithfulness Audit across ALL available swap files in runs/e91/box/!
print(f"\n{purple}=== Benchmark 7: Exact Full-Position Swap Faithfulness Audit (runs/e91/box/*_swap.json) ==={endc}", flush=True)
swap_all = {}
for set_nm, data_path in [("e62_abc", "data/e62_abc.jsonl"), ("cand", "data/cand.jsonl"), ("shift", "data/shift.jsonl")]:
    if not os.path.exists(data_path):
        continue
    qmap = {q["id"]: q for q in load_jsonl(data_path)}
    print(f"{cyan}Set: {set_nm}{endc}")
    for reader in ("e91-codas", "e91-coda", "jump0", "e91-jump22", "e91-jumps", "model"):
        sp = f"runs/e91/box/{set_nm}_{reader}_swap.json"
        if not os.path.exists(sp):
            continue
        d = json.load(open(sp))
        donor_map = d["donor"]
        per_v = {}
        for qid, by_v in d["full"].items():
            if qid not in qmap or donor_map.get(qid) not in qmap:
                continue
            hg = qmap[qid]["intermediate"]
            dg = qmap[donor_map[qid]]["intermediate"]
            for v_s, toks in by_v.items():
                dh = int(any(judge.names(x, dg) for x in toks))
                hh = int(any(judge.names(x, hg) for x in toks))
                per_v.setdefault(v_s, []).append((dh, hh))
        summ = {v: (float(np.mean([a for a, _ in ls])), float(np.mean([b for _, b in ls]))) for v, ls in sorted(per_v.items(), key=lambda kv: int(kv[0]))}
        swap_all[f"{set_nm}:{reader}"] = summ
        print(f"  {reader:12s}: " + " | ".join(f"v{v}: D={dh:.2f}/H={hh:.2f}" for v, (dh, hh) in summ.items()))

with open(f"{OUT}/exp7b_coda_audit.json", "w") as f:
    json.dump({
        "e62_chain": {k: v[0] for k, v in e62_res.items()},
        "s_one": {k: v[0] for k, v in s1_res.items()},
        "swap_all": swap_all,
    }, f, indent=2)
print(f"\n{green}Saved {OUT}/exp7b_coda_audit.json{endc}", flush=True)
