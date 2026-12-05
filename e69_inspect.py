#%% Read the MTP head's weights: fuse_weight, norms, mask_embed, markov_w1 against the unembedding, rnn_proj's input blocks
from mechtools import *
from safetensors.torch import load_file

W = {k: v.float() for k, v in load_file("runs/e69/hub/mtp.safetensors").items()}
U = load_file("weights/unembed.safetensors"); print({k: v.shape for k, v in U.items()})
U = U["model.llm.unembed.weight"].float()
for k, v in sorted(W.items()): print(f"{k:45s} {tuple(v.shape)}  mean {v.mean():+.4f}  rms {v.pow(2).mean().sqrt():.4f}")

#%% fuse_weight: one row per draft layer's context K/V plus a last row for the markov head's f_rnn; columns are the four target features (visits 5, 23, 41, final norm output). The code softmaxes each row.
fw = W["fuse_weight"]
print("fuse_weight raw\n", fw)
print("softmax rows\n", fw.softmax(-1))

#%% norms
for k in sorted(W):
    if "norm" in k: v = W[k]; print(f"{k:40s} mean {v.mean():.3f} min {v.min():.3f} max {v.max():.3f} |w[2027]| {v[2027].item() if v.numel() > 2027 else float('nan'):.3f}")

#%% mask_embed
m = W["mask_embed"]; print("mask_embed rms", m.pow(2).mean().sqrt().item(), "norm", m.norm().item(), "top coords", m.abs().topk(5))

#%% markov_w1 [V, 256]: singular values, and how it relates to the unembedding
M = W["markov_head.markov_w1.weight"]
S = t.linalg.svdvals(M); print("markov_w1 svals top 10", S[:10].tolist(), "last", S[-5:].tolist())
# least-squares fit of markov_w1 from the unembedding rows (M ~ U X) on a random subset of rows, checked on others
idx = t.randperm(U.shape[0])[:60000]; tr, te = idx[:40000], idx[40000:]
X = t.linalg.lstsq(U[tr], M[tr]).solution
r2 = 1 - (U[te] @ X - M[te]).pow(2).sum() / (M[te] - M[te].mean(0)).pow(2).sum()
print("R2 of markov_w1 from unembed rows (linear map, held-out rows):", r2.item())
# fold: logit bias = U @ (hidden_out.W @ latent + b)
F = U @ W["markov_head.hidden_out.weight"]; print("fold U @ hidden_out.W shape", F.shape, "svals", t.linalg.svdvals(F)[:5].tolist())
fb = U @ W["markov_head.hidden_out.bias"]; print("fold bias: std", fb.std().item(), "top tokens", fb.topk(5).indices.tolist())

#%% rnn_proj [768, 5120] = [gate | cand | out] x [state 256 | markov_w1(prev) 256 | draft hidden 2304 | f_rnn 2304] (column order from the vLLM code)
R = W["markov_head.rnn_proj.weight"]
for name, sl in [("state", slice(0, 256)), ("prev", slice(256, 512)), ("hidden", slice(512, 2816)), ("f_rnn", slice(2816, 5120))]:
    print(f"{name:7s}", [f"{R[g * 256:(g + 1) * 256, sl].norm().item():.2f}" for g in range(3)], "(gate, cand, out)")

#%% markov_w1 against the trunk's input embedding (fetched by e69_fetch.py)
E = load_file("runs/e69/trunk_norms.safetensors")["model.llm.embed.weight"].float()
X = t.linalg.lstsq(E[tr], M[tr]).solution
print("R2 of markov_w1 from embed rows (linear map, held-out rows):", (1 - (E[te] @ X - M[te]).pow(2).sum() / (M[te] - M[te].mean(0)).pow(2).sum()).item())

#%% fuse_weight's effective weights: the four features have different scales, and the mix is taken before the RMS norm, so a feature's share is alpha_i * rms(F_i) / sum_j alpha_j * rms(F_j)
A0 = load_file("runs/e69/jlens-final-fw160/acts_000.safetensors")
NW = load_file("runs/e69/trunk_norms.safetensors")["model.llm.norm.weight"].float()
fin = A0["final"].float(); fin = fin * t.rsqrt(fin.pow(2).mean(-1, keepdim=True) + 1e-6) * NW
F = [A0["sources"][:, i].float() for i in (5, 23, 41)] + [fin]
r = t.tensor([f[:, 4:].pow(2).mean(-1).sqrt().mean().item() for f in F])  # skip the first 4 positions
print("feature rms (entering visits 5, 23, 41; llm.norm output):", r.tolist())
alpha = W["fuse_weight"].softmax(-1)
print("effective shares by rms (rows: draft layers 0-2, markov head)\n", alpha * r / (alpha * r).sum(-1, keepdim=True))
# share of the mixed vector's squared norm that each feature's term carries, projected on the mix (sums to 1 per row)
for row in range(4):
    terms = t.stack([alpha[row, i] * F[i][:, 4:] for i in range(4)])  # [4, N, T, d]
    mixv = terms.sum(0)
    print(row, "projection shares", ((terms * mixv).sum(-1) / mixv.pow(2).sum(-1)).mean((1, 2)).tolist())
