#%% Inkling 2 Mini's MTP head ("DSpark" block drafter in vLLM and sglang), as a plain torch forward pass over stored trunk states.
# Ported from vllm/models/inkling2/nvidia/dspark.py, ops/dspark.py, speculator.py and configs.py (vLLM main, 2026-11-18) and sglang's models/inkling2_mtp.py.
# A block is 8 slots at positions n .. n+7 after a context of n positions: slot 0 is the anchor token (the token at position n, which the trunk predicted from position n-1), slots 1-7 are mask_embed and predict the tokens at their own positions.
# Every slot attends to the whole block (bidirectional) and to context keys made from four trunk features at every context position (local layers 0 and 2 only the last 1024).
# Then a GRU-like "markov head" runs left to right over slots 1-7, adding a rank-256 logit bias that depends on the previous slot's token (the anchor for slot 1), which can be forced.
from mechtools import *
from safetensors.torch import load_file

MTP_PATH, UNEMBED_PATH, NORMS_PATH = "runs/e69/hub/mtp.safetensors", "weights/unembed.safetensors", "runs/e69/trunk_norms.safetensors"
D, H, KVH, HD, R, BLOCK, WINDOW, EPS, CAP, VOCAB = 2304, 24, 8, 128, 256, 8, 1024, 1e-6, 30.0, 200058
LOCAL = (0, 2)

# Choices the sources settle, kept as options so a test can try the alternatives.
# feats: run_visits sources for the first three features. vLLM captures the input (the attention-residual partial block) of visits 5, 23, 41, which is run_visits source 5, 23, 41 (the active block leaving visits 4, 22, 40).
# final_normed: the fourth feature is the final-norm output llm.norm(llm.final_input) (vLLM: "the last id ... is its final-norm output").
# rope: "neox" (rotate halves; vLLM's kernel) or "gptj" (rotate pairs).
# block_shift: the anchor sits at position n + block_shift (0 in vLLM's tests: the context fills 0..n-1 and the block n..n+7).
OPTS = dict(feats=(5, 23, 41), final_normed=True, rope="neox", theta=1e6, window=True, block_shift=0)

def rms(x, w=None):
    x = x.float() * t.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + EPS)
    return x if w is None else x * w.float()

def load_head(device="cuda"):
    W = {k: v.to(device) for k, v in load_file(MTP_PATH).items()}
    W["fuse_alpha"] = W["fuse_weight"].float().softmax(-1)  # [4 rows: draft layers 0-2 and the markov head, 4 columns: the features]
    W["unembed"] = load_file(UNEMBED_PATH)["model.llm.unembed.weight"].to(device)
    W |= {k.removeprefix("model.llm.").removesuffix(".weight"): v if k.endswith("embed.weight") else v.to(device) for k, v in load_file(NORMS_PATH).items()}  # the trunk's "norm", "embed_norm", "embed" (the table stays on the CPU)
    return W

def features(W, srcs, final, opts=OPTS):
    """srcs [145, T, d] (run_visits order, source 0 the normed embedding), final [T, d] (llm.final_input output) -> [T, 4, d] raw features."""
    last = rms(final, W["norm"]).bfloat16() if opts["final_normed"] else final
    return t.stack([*(srcs[i] for i in opts["feats"]), last], 1)

def mix(W, feats, row, norm_w):
    return rms((feats.float() * W["fuse_alpha"][row][:, None]).sum(-2), norm_w).bfloat16()

def rope(x, pos, opts):
    """x [..., n, heads, HD], pos [..., n]."""
    inv = 1.0 / opts["theta"] ** (t.arange(0, HD, 2, device=x.device).float() / HD)
    ang = pos.float()[..., None] * inv  # [..., n, HD/2]
    cos, sin = ang.cos()[..., None, :], ang.sin()[..., None, :]
    x = x.float()
    if opts["rope"] == "neox": x1, x2 = x[..., :HD // 2], x[..., HD // 2:]
    else: x1, x2 = x[..., 0::2], x[..., 1::2]
    o1, o2 = x1 * cos - x2 * sin, x2 * cos + x1 * sin
    out = t.cat([o1, o2], -1) if opts["rope"] == "neox" else t.stack([o1, o2], -1).flatten(-2)
    return out.bfloat16()

def head_norm(x, w): return rms(x, w).bfloat16()  # per head over HD

def draft(W, feats, ns, anchors, force=None, ctx_mask=None, opts=OPTS):
    """One document's blocks. feats [T, 4, d] trunk features at context positions 0..T-1. ns [B]: each block's context length n (it reads positions < n and sits at n..n+7).
    anchors [B]: the token at position n. force [B, 7] or None: the previous token fed to the markov head at slots 2-7 (slot 1 gets the anchor); None feeds back the head's own argmax.
    ctx_mask [B, T] bool or None: which context positions each block may see, on top of position < n (for one-position or ablation arms).
    Returns logits [B, 7, V] for slots 1-7 (positions n+1 .. n+7), the drafted tokens [B, 7], and the base logits before the markov bias."""
    T, B, dev = feats.shape[0], len(ns), feats.device
    cpos = t.arange(T, device=dev)
    bpos = ns[:, None] + opts["block_shift"] + t.arange(BLOCK, device=dev)  # [B, 8]
    x = W["mask_embed"].float().expand(B, BLOCK, D).clone()
    x[:, 0] = rms(W["embed"][anchors.cpu()].to(dev), W["embed_norm"]).bfloat16().float()  # the trunk's normed embedding (run_visits source 0)
    for l in range(3):
        p = f"layers.{l}."
        ctx = mix(W, feats, l, W[p + "dflare_norm.weight"])  # [T, d]
        kc = head_norm((ctx @ W[p + "self_attn.k_proj_ctx.weight"].T).view(T, KVH, HD), W[p + "self_attn.k_norm_ctx.weight"])
        kc, vc = rope(kc, cpos, opts), (ctx @ W[p + "self_attn.v_proj_ctx.weight"].T).view(T, KVH, HD)
        h = rms(x, W[p + "input_layernorm.weight"]).bfloat16()
        q = head_norm((h @ W[p + "self_attn.q_proj.weight"].T).view(B, BLOCK, H, HD), W[p + "self_attn.q_norm.weight"])
        k = head_norm((h @ W[p + "self_attn.k_proj.weight"].T).view(B, BLOCK, KVH, HD), W[p + "self_attn.k_norm.weight"])
        v = (h @ W[p + "self_attn.v_proj.weight"].T).view(B, BLOCK, KVH, HD)
        q, k = rope(q, bpos, opts), rope(k, bpos, opts)
        qg = q.float().view(B, BLOCK, KVH, H // KVH, HD)
        s_ctx = t.einsum("bqkgd,tkd->bkgqt", qg, kc.float()) * HD ** -0.5  # [B, KVH, G, 8, T]
        s_blk = t.einsum("bqkgd,bjkd->bkgqj", qg, k.float()) * HD ** -0.5  # [B, KVH, G, 8, 8]
        see = cpos[None] < ns[:, None]
        if opts["window"] and l in LOCAL: see &= cpos[None] >= ns[:, None] - WINDOW
        if ctx_mask is not None: see &= ctx_mask
        s_ctx = s_ctx.masked_fill(~see[:, None, None, None, :], float("-inf"))
        a = t.cat([s_ctx, s_blk], -1).softmax(-1)
        o = t.einsum("bkgqt,tkd->bqkgd", a[..., :T], vc.float()) + t.einsum("bkgqj,bjkd->bqkgd", a[..., T:], v.float())
        x = x + (o.reshape(B, BLOCK, H * HD).bfloat16() @ W[p + "self_attn.o_proj.weight"].T).float()
        h = rms(x, W[p + "post_attention_layernorm.weight"]).bfloat16()
        x = x + ((t.nn.functional.silu((h @ W[p + "mlp.gate_proj.weight"].T).float()) * (h @ W[p + "mlp.up_proj.weight"].T).float()).bfloat16() @ W[p + "mlp.down_proj.weight"].T).float()
    hid = rms(x, W["norm.weight"]).bfloat16()[:, 1:]  # [B, 7, d], slots 1-7
    base = (hid @ W["unembed"].T).float()[..., :VOCAB]  # [B, 7, V]
    f_rnn = mix(W, feats[ns - 1], 3, W["markov_head.dflare_norm.weight"])  # [B, d], the features at the last context position
    Rw, Rb = W["markov_head.rnn_proj.weight"].float(), W["markov_head.rnn_proj.bias"].float()
    state, prev, logits, toks = x.new_zeros(B, R), anchors, [], []
    for i in range(BLOCK - 1):
        raw = t.cat([state, W["markov_head.markov_w1.weight"][prev].float(), hid[:, i].float(), f_rnn.float()], -1) @ Rw.T + Rb
        g, c, o = raw.chunk(3, -1)
        g = g.sigmoid()
        state, latent = g * state + (1 - g) * c.tanh(), o.tanh()
        bias = ((latent @ W["markov_head.hidden_out.weight"].float().T + W["markov_head.hidden_out.bias"].float()).bfloat16() @ W["unembed"].T).float()[..., :VOCAB]
        lg = CAP * ((base[:, i] + bias) / CAP).tanh()
        logits.append(lg); toks.append(lg.argmax(-1))
        prev = toks[-1] if force is None or i == BLOCK - 2 else force[:, i]
    return t.stack(logits, 1), t.stack(toks, 1), base
