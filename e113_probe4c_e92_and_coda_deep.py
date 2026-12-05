#%% E113 Probe 4C (fixed val split + regularized multi-block/nonlinear + mstates) & Deep Geometric Anatomy of e91_codas.
# Answers two decisive scientific questions:
#   Q1: On E92's 22 kinds (15 train, 7 held-out), what is the IN-KIND ("val") vs OUT-OF-KIND ("test") ceiling
#       of stored-state lenses (single-block linear, regularized multi-block [bs, hs], nonlinear SwiGLU, J-lens base, mstates)?
#       This quantitatively partitions the +0.32 gap between stored-state lenses (0.52) and swap-faithful E91 codas (0.835)!
#   Q2: Exactly WHAT geometric subspaces does e91_codas's edit vector align with (coda writes L18..L23, output_query,
#       FineWeb mean & top PCs, top-15 outlier tags, unembedding content-vs-boilerplate axis, J_v SVD)?
import json
import os

import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from mechtools import *

from e113_local import get_judge, load_jsonl, load_tok, load_unembed, rms_norm

OUT = "runs/e113"
os.makedirs(OUT, exist_ok=True)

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


def top10_from_vec(vec: t.Tensor, k: int = 10, batch: int = 1024) -> list[list[str]]:
    out = []
    for i in range(0, len(vec), batch):
        x = vec[i : i + batch].cuda().float()
        idxs = (rms_norm(x) @ U_g.T).topk(k, dim=-1).indices.cpu().tolist()
        out.extend([[VOCAB_STR[j] for j in row] for row in idxs])
    return out


#%% Q1: E92 Fixed Ceiling Audit (in-kind val vs held-out 7 kinds test; states vs mstates; single vs multi-block; linear vs nonlinear)
print(f"{purple}=== Probe 4C-Fixed: E92 In-Kind (val) vs Out-of-Kind (7 held-out) Ceiling ==={endc}", flush=True)
qs_e92 = load_jsonl("data/e92.jsonl")
with safe_open("runs/e92/states.safetensors", "pt") as f:
    H_e92_s = f.get_tensor("states")   # [6373, 48, 2304]
    H_e92_m = f.get_tensor("mstates")  # [6373, 48, 2304]


def gold_tok_ids(q):
    g = q["intermediate"]
    cands = []
    for s in (g, " " + g, g.capitalize(), " " + g.capitalize(), g.lower(), " " + g.lower()):
        ids = tok(s, add_special_tokens=False)["input_ids"]
        if len(ids) == 1 and ids[0] not in cands:
            cands.append(ids[0])
    return cands


gold_ids_all = [gold_tok_ids(q) for q in qs_e92]
tr_idx = [i for i, q in enumerate(qs_e92) if q["split"] == "train" and gold_ids_all[i]]
val_idx = [i for i, q in enumerate(qs_e92) if q["split"] == "val" and gold_ids_all[i]]
te_idx = [i for i, q in enumerate(qs_e92) if q["split"] == "test" and gold_ids_all[i]]
primary_gold = t.tensor([gold_ids_all[i][0] if gold_ids_all[i] else 0 for i in range(len(qs_e92))], dtype=t.long)

# Check what mstates vs states differ on (probably chat <|message_model|> vs <|content_text|>, or plain!)
diff_sm = (H_e92_s[:, 44].float() - H_e92_m[:, 44].float()).norm(dim=-1)
n_diff = int((diff_sm > 1e-3).sum())
print(f"{gray}E92 rows: train={len(tr_idx)}, val(in-kind)={len(val_idx)}, test(7-heldout)={len(te_idx)} | rows where states!=mstates: {n_diff}/{len(qs_e92)}{endc}", flush=True)

J44 = load_J("nxgorh-p3", 44)
J43 = load_J("nxgorh-p3", 43)
J45 = load_J("nxgorh-p3", 45)


def eval_e92_split(preds_vec: t.Tensor, idxs: list[int]):
    toks = top10_from_vec(preds_vec)
    by_kind = {}
    for q_i, tk in zip(idxs, toks):
        q = qs_e92[q_i]
        k = q["groups"]["kind"]
        v, _ = judge.line_vote(tk, q["options"])
        g_low = q["intermediate"].strip().lower()
        exact_hit = int(any(x.strip().lower() == g_low for x in tk))
        by_kind.setdefault(k, []).append((int(v == q["intermediate"]), exact_hit))
    luna_m = {k: float(np.mean([a for a, _ in vs])) for k, vs in by_kind.items()}
    exact_m = {k: float(np.mean([b for _, b in vs])) for k, vs in by_kind.items()}
    return float(np.mean(list(luna_m.values()))), float(np.mean(list(exact_m.values()))), luna_m, exact_m


class RegStateLens(nn.Module):
    """Regularized single- or multi-block stored-state lens with optional J-lens base and optional SwiGLU."""
    def __init__(self, n_blocks: int, rank: int = 128, nonlinear: bool = False, dropout: float = 0.2):
        super().__init__()
        self.nonlinear = nonlinear
        self.alpha = nn.Parameter(t.tensor(1.0))
        self.block_w = nn.Parameter(t.zeros(n_blocks))
        self.block_w.data[-1] = 1.0
        d_in = n_blocks * 2304
        self.drop = nn.Dropout(dropout)
        if nonlinear:
            self.fc1 = nn.Linear(d_in, rank * 2)
            self.fc2 = nn.Linear(rank, 2304)
            nn.init.zeros_(self.fc2.weight); nn.init.zeros_(self.fc2.bias)
        else:
            self.A = nn.Linear(d_in, rank, bias=False)
            self.B = nn.Linear(rank, 2304, bias=True)
            nn.init.zeros_(self.B.weight); nn.init.zeros_(self.B.bias)

    def forward(self, xs: t.Tensor, base_vec: t.Tensor | None = None) -> t.Tensor:
        base = base_vec if base_vec is not None else (xs * self.block_w.view(1, -1, 1)).sum(dim=1)
        flat = self.drop(xs.flatten(1))
        if self.nonlinear:
            a, b = self.fc1(flat).chunk(2, dim=-1)
            delta = self.fc2(self.drop(F.silu(a) * b))
        else:
            delta = self.B(self.A(flat))
        return self.alpha * base + delta


def run_e92_arm(name: str, H_src: t.Tensor, visits_in: list[int], rank: int = 128, nonlinear: bool = False,
                wd: float = 5e-2, dropout: float = 0.2, use_jbase: bool = False, epochs: int = 12, lr: float = 1e-3):
    set_seed(42)
    Xtr = rms_norm(H_src[tr_idx][:, visits_in].float())
    Xva = rms_norm(H_src[val_idx][:, visits_in].float())
    Xte = rms_norm(H_src[te_idx][:, visits_in].float())
    Ytr, Yva = primary_gold[tr_idx], primary_gold[val_idx]

    if use_jbase:
        v_last = visits_in[-1]
        Jb = load_J("nxgorh-p3", v_last)
        with t.no_grad():
            Btr = rms_norm((H_src[tr_idx, v_last].cuda().float() @ Jb.T).cpu())
            Bva = rms_norm((H_src[val_idx, v_last].cuda().float() @ Jb.T).cpu())
            Bte = rms_norm((H_src[te_idx, v_last].cuda().float() @ Jb.T).cpu())
    else:
        Btr = Bva = Bte = None

    net = RegStateLens(len(visits_in), rank=rank, nonlinear=nonlinear, dropout=dropout).cuda()
    opt = t.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    best_val, best_ep, best_state = -1.0, 0, None
    bs = 128

    for ep in range(1, epochs + 1):
        net.train()
        perm = t.randperm(len(Xtr))
        for i in range(0, len(Xtr), bs):
            ii = perm[i : i + bs]
            xb = Xtr[ii].cuda()
            bb = Btr[ii].cuda() if Btr is not None else None
            yb = Ytr[ii].cuda()
            hp = net(xb, bb)
            loss = F.cross_entropy(rms_norm(hp) @ U_g.T, yb)
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with t.no_grad():
            hits = 0
            for i in range(0, len(Xva), 256):
                xb = Xva[i : i + 256].cuda()
                bb = Bva[i : i + 256].cuda() if Bva is not None else None
                top10 = (rms_norm(net(xb, bb)) @ U_g.T).topk(10, dim=-1).indices.cpu()
                hits += int((top10 == Yva[i : i + 256, None]).any(dim=-1).sum())
            acc = hits / len(Xva)
            if acc > best_val:
                best_val, best_ep = acc, ep
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict({k: v.cuda() for k, v in best_state.items()})
    net.eval()
    with t.no_grad():
        p_va = t.cat([net(Xva[i : i + 256].cuda(), Bva[i : i + 256].cuda() if Bva is not None else None).cpu() for i in range(0, len(Xva), 256)], 0)
        p_te = t.cat([net(Xte[i : i + 256].cuda(), Bte[i : i + 256].cuda() if Bte is not None else None).cpu() for i in range(0, len(Xte), 256)], 0)
    va_l, va_e, _, _ = eval_e92_split(p_va, val_idx)
    te_l, te_e, te_by_l, te_by_e = eval_e92_split(p_te, te_idx)
    print(f"  {name:34s} (ep{best_ep:2d}) | val(in-kind)={va_l:.3f}/{va_e:.3f} | test(7-OOD)={te_l:.3f}/{te_e:.3f} | " + " ".join(f"{k[:4]}={te_by_l[k]:.2f}" for k in sorted(te_by_l)), flush=True)
    del net, opt
    tec()
    return dict(name=name, best_ep=best_ep, val_luna=va_l, val_exact=va_e, test_luna=te_l, test_exact=te_e, test_by_kind_luna=te_by_l, test_by_kind_exact=te_by_e)


e92_rows = []
with t.no_grad():
    for tag, vec_va, vec_te in [
        ("untrained logit @v44 (states)", H_e92_s[val_idx, 44].float(), H_e92_s[te_idx, 44].float()),
        ("untrained J44 @v44 (states)", (H_e92_s[val_idx, 44].cuda().float() @ J44.T).cpu(), (H_e92_s[te_idx, 44].cuda().float() @ J44.T).cpu()),
        ("untrained J44 @v44 (mstates)", (H_e92_m[val_idx, 44].cuda().float() @ J44.T).cpu(), (H_e92_m[te_idx, 44].cuda().float() @ J44.T).cpu()),
        ("untrained logit @v45 (states)", H_e92_s[val_idx, 45].float(), H_e92_s[te_idx, 45].float()),
    ]:
        va_l, va_e, _, _ = eval_e92_split(vec_va, val_idx)
        te_l, te_e, te_by_l, te_by_e = eval_e92_split(vec_te, te_idx)
        print(f"  {tag:34s}        | val(in-kind)={va_l:.3f}/{va_e:.3f} | test(7-OOD)={te_l:.3f}/{te_e:.3f} | " + " ".join(f"{k[:4]}={te_by_l[k]:.2f}" for k in sorted(te_by_l)), flush=True)
        e92_rows.append(dict(name=tag, val_luna=va_l, val_exact=va_e, test_luna=te_l, test_exact=te_e, test_by_kind_luna=te_by_l))

e92_rows.append(run_e92_arm("1-blk lin @v44 (r64, wd=0.05)", H_e92_s, [44], rank=64, wd=0.05))
e92_rows.append(run_e92_arm("1-blk lin @v44 (r256, wd=0.05)", H_e92_s, [44], rank=256, wd=0.05))
e92_rows.append(run_e92_arm("1-blk lin @v44 J-base (r256)", H_e92_s, [44], rank=256, wd=0.05, use_jbase=True))
e92_rows.append(run_e92_arm("1-blk SwiGLU @v44 (r256, wd=0.1)", H_e92_s, [44], rank=256, nonlinear=True, wd=0.1, dropout=0.3))
e92_rows.append(run_e92_arm("MultiBlk [36,42,44] lin (r64)", H_e92_s, [36, 42, 44], rank=64, wd=0.1, dropout=0.3))
e92_rows.append(run_e92_arm("MultiBlk [0,6,36,42,44] lin r64", H_e92_s, [0, 6, 36, 42, 44], rank=64, wd=0.1, dropout=0.3))
e92_rows.append(run_e92_arm("MultiBlk [36,42,44] J-base r64", H_e92_s, [36, 42, 44], rank=64, wd=0.1, dropout=0.3, use_jbase=True))
e92_rows.append(run_e92_arm("MultiBlk [36,42,44] SwiGLU r128", H_e92_s, [36, 42, 44], rank=128, nonlinear=True, wd=0.1, dropout=0.3))
e92_rows.append(run_e92_arm("1-blk lin @v45 J-base (r256)", H_e92_s, [45], rank=256, wd=0.05, use_jbase=True))
e92_rows.append(run_e92_arm("1-blk lin @v44 mstates (r256)", H_e92_m, [44], rank=256, wd=0.05, use_jbase=True))

# ALSO test: IN-KIND ceiling on the 7 HELD-OUT KINDS themselves (5-fold CV inside test!) to prove the info IS linearly in v44!
print(f"\n{cyan}--- Oracle In-Kind 2-fold CV INSIDE the 7 held-out kinds (proves linear decodability when kind is known!) ---{endc}", flush=True)
te_a, te_b = te_idx[::2], te_idx[1::2]
set_seed(42)
X_a, Y_a = rms_norm(H_e92_s[te_a, [44]].float()), primary_gold[te_a]
X_b, Y_b = rms_norm(H_e92_s[te_b, [44]].float()), primary_gold[te_b]
net = RegStateLens(1, rank=128, nonlinear=False, dropout=0.2).cuda()
opt = t.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
for ep in range(12):
    net.train()
    perm = t.randperm(len(X_a))
    for i in range(0, len(X_a), 128):
        ii = perm[i : i + 128]
        loss = F.cross_entropy(rms_norm(net(X_a[ii].cuda())) @ U_g.T, Y_a[ii].cuda())
        opt.zero_grad(); loss.backward(); opt.step()
net.eval()
with t.no_grad():
    pb = t.cat([net(X_b[i : i + 256].cuda()).cpu() for i in range(0, len(X_b), 256)], 0)
in7_l, in7_e, in7_by_l, _ = eval_e92_split(pb, te_b)
print(f"  {'In-kind 50/50 CV on 7 test kinds':34s}        | test_half={in7_l:.3f}/{in7_e:.3f} | " + " ".join(f"{k[:4]}={in7_by_l[k]:.2f}" for k in sorted(in7_by_l)), flush=True)
del net, opt
tec()

#%% Q2: Deep Geometric Anatomy of e91_codas's edit vector!
# What EXACTLY is e_mean of e91_codas at v43..46 aligned with?
print(f"\n{purple}=== Probe 4D: Deep Anatomy of Swap-Faithful e91_codas (v42..46) ==={endc}", flush=True)
with t.no_grad():
    with safe_open("runs/e24/clean_sites.safetensors", "pt") as f:
        H_c145 = f.get_tensor("cstates").float()  # [1318, 145, 2304]
    out_q = load_file("weights/output_query.safetensors")["query"].float().cuda()
    w_codas = load_file("weights/e91_v12codas.safetensors")
    w_coda = load_file("weights/e91_v12coda.safetensors")

    # FineWeb shard 0 coda states & writes
    with safe_open("acts/fwcache/cache/shard_000_out.safetensors", "pt") as f:
        fw_src = f.get_tensor("sources").flatten(0, 1).float()  # [16384, 49, 2304]

    # Compute mean coda layer writes on clean & FineWeb
    fw_means = {s: fw_src[:, s].mean(0).cuda() for s in [36, 42, 43, 44, 45, 46, 47, 48]}
    fw_w19 = (fw_src[:, 44] - fw_src[:, 43]).mean(0).cuda()
    fw_w20 = (fw_src[:, 45] - fw_src[:, 44]).mean(0).cuda()
    fw_w21 = (fw_src[:, 46] - fw_src[:, 45]).mean(0).cuda()
    fw_w22 = (fw_src[:, 47] - fw_src[:, 46]).mean(0).cuda()
    fw_w23 = (fw_src[:, 48] - fw_src[:, 47]).mean(0).cuda()

    # Check which coordinates dominate e91_codas's e_mean!
    with open(f"{OUT}/probe1_geometry.json") as f:
        p1 = json.load(f)
    top15 = p1["top15_global_coords"]

    # Also build content-word vs formatting/whitespace/punctuation unembedding axis!
    is_content_tok = t.tensor([s.isalpha() and len(s) >= 3 and s[0].isupper() for s in VOCAB_STR], device="cuda")
    is_space_content = t.tensor([s.startswith(" ") and s[1:].isalpha() and len(s) >= 4 for s in VOCAB_STR], device="cuda")
    is_punct_ws = t.tensor([not any(ch.isalnum() for ch in s) for s in VOCAB_STR], device="cuda")
    u_bare_cap = U_g[is_content_tok].mean(0)
    u_space_word = U_g[is_space_content].mean(0)
    u_punct = U_g[is_punct_ws].mean(0)
    u_axis_bare_vs_space = u_bare_cap - u_space_word
    u_axis_word_vs_punct = u_bare_cap - u_punct

    def csim(a, b):
        return float(F.cosine_similarity(a[None], b[None]).item())

    codas_anatomy = []
    print(f"{'v':>2} | {'cos(q)':>7} {'cos(fw_m)':>9} {'cos(w19)':>8} {'cos(w20)':>8} {'cos(w23)':>8} {'cos(b-s)':>8} {'cos(w-p)':>8} {'top15%':>7} {'top5_coords (share%)':36s}")
    for v in [42, 43, 44, 45, 46]:
        X = w_codas[f"rsc.v{v}.X"].float().cuda()
        Y = w_codas[f"rsc.v{v}.Y"].float().cuda()
        z = w_codas[f"rsc.v{v}.z"].float().cuda()
        h = H_c145[:, v].cuda()
        s_rms = h.pow(2).mean(-1, keepdim=True).add(1e-12).sqrt()
        e = s_rms * ((h / s_rms) @ X @ Y + z[None, :])
        em = e.mean(0)

        shares = em.pow(2) / em.pow(2).sum()
        vals, idxs = shares.sort(descending=True)
        top15_sh = float(shares[top15].sum())
        top5_str = ", ".join(f"d{i}({100*v_s:.1f}%)" for i, v_s in zip(idxs[:5].tolist(), vals[:5].tolist()))

        row = {
            "v": v,
            "cos_out_q": csim(em, out_q),
            "cos_fw_mean_v": csim(em, fw_means[v]),
            "cos_fw_w19": csim(em, fw_w19),
            "cos_fw_w20": csim(em, fw_w20),
            "cos_fw_w21": csim(em, fw_w21),
            "cos_fw_w22": csim(em, fw_w22),
            "cos_fw_w23": csim(em, fw_w23),
            "cos_bare_vs_space_U": csim(em, u_axis_bare_vs_space),
            "cos_word_vs_punct_U": csim(em, u_axis_word_vs_punct),
            "top15_outlier_share": top15_sh,
            "top5_coords": [(int(i), float(v_s)) for i, v_s in zip(idxs[:5].tolist(), vals[:5].tolist())],
        }
        codas_anatomy.append(row)
        print(f"{v:2d} | {row['cos_out_q']:+7.4f} {row['cos_fw_mean_v']:+9.4f} {row['cos_fw_w19']:+8.4f} {row['cos_fw_w20']:+8.4f} {row['cos_fw_w23']:+8.4f} {row['cos_bare_vs_space_U']:+8.4f} {row['cos_word_vs_punct_U']:+8.4f} {100*top15_sh:6.1f}% {top5_str}")

    # CHECK THE BIG ONE: what happens if you add e91_codas's edit (OR just e_mean!) directly to h_44 and unembed via J_44 (NO coda forward pass!)?
    print(f"\n{cyan}--- Linearized test: J44 @ (h_44 + e_codas) vs J44 @ (h_44 + e_mean) on E92 7 held-out kinds! ---{endc}")
    X44 = w_codas["rsc.v44.X"].float().cuda()
    Y44 = w_codas["rsc.v44.Y"].float().cuda()
    z44 = w_codas["rsc.v44.z"].float().cuda()
    h44_te = H_e92_s[te_idx, 44].cuda().float()
    s_rms = h44_te.pow(2).mean(-1, keepdim=True).add(1e-12).sqrt()
    e44_te = s_rms * ((h44_te / s_rms) @ X44 @ Y44 + z44[None, :])
    for tag, vec in [
        ("J44 @ h44 (baseline)", (h44_te @ J44.T).cpu()),
        ("J44 @ (h44 + e_codas)", ((h44_te + e44_te) @ J44.T).cpu()),
        ("J44 @ (h44 + e_codas_mean)", ((h44_te + e44_te.mean(0, keepdim=True)) @ J44.T).cpu()),
        ("logit @ (h44 + e_codas)", (h44_te + e44_te).cpu()),
    ]:
        tl, te_e, by_l, _ = eval_e92_split(vec, te_idx)
        print(f"  {tag:30s}: heldout_7k={tl:.3f}/{te_e:.3f} | " + " ".join(f"{k[:4]}={by_l[k]:.2f}" for k in sorted(by_l)), flush=True)

with open(f"{OUT}/probe4cd_e92_codas.json", "w") as f:
    json.dump({"e92_rows": e92_rows, "in7_cv": {"luna": in7_l, "exact": in7_e, "by_kind": in7_by_l}, "codas_anatomy": codas_anatomy}, f, indent=2)
print(f"\n{green}Saved {OUT}/probe4cd_e92_codas.json{endc}", flush=True)
