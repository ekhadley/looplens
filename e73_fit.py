#%% E73: J-lens fits on a box, with a choice of backward rules and of pass count. The target is the output of llm.final_input of the model run with that many passes.
#   python e73_fit.py check rules=nxgorh passes=3     the patched forward against the unpatched one, the Jacobian's first rows with and without the rules, timing
#   python e73_fit.py fit rules=nxgorh passes=3 start=0 n=32     sums over chunks of 16 prompts -> eekay/looplens-jlens e73/<name>/sums_<chunk>.safetensors
# rules is a string of letters. Each names a factor that the backward pass treats as a constant; the forward pass is unchanged.
#   n the scale of every RMS norm        x the softmax weights of every block mix and message read        g the message gates
#   o the attention output gate          r the router's weights                                            a the attention patterns
#   h is not a constant: the expert activation passes half its gradient (the product rule's two terms, each halved).
# passes below 3 sets llm.config.loop_num_passes: the coda then reads that pass's blocks, and the sources are the prelude and core visits that ran, which are the same states as in the 3-pass model.
# FineWeb documents start to start+n-1 (fit_jlens.py's jlens-final-fw160 used 0 to 159 with no rules and 3 passes).
import sys
import time
import types

import torch as t
import torch.nn.functional as F
import transformers.models.inkling2_loop.modeling_inkling2_loop as M
from huggingface_hub import HfApi
from safetensors.torch import load_file, save_file

from mechtools import *

import box_utils
from box_utils import load_model, fineweb_ids, experts_forward

STAGE = sys.argv[1]
CFG = dict(rules="", passes="3", start="0", n="32") | dict(a.split("=") for a in sys.argv[2:])
RULES, PASSES, START, N = CFG["rules"], int(CFG["passes"]), int(CFG["start"]), int(CFG["n"])
NV = 48 if PASSES == 3 else 6 + 12 * PASSES  # the visits whose states are sources
IDX = [0] + [k + v for k in (1, 49, 97) for v in range(NV)]  # their box_utils.run_visits indices: the embedding, then per visit the active block leaving it, its attention input, its MoE input
NAME = f"e73/{RULES or 'plain'}-p{PASSES}-fw{START}-{N}"
OUT = f"runs/{NAME}"
COT = 128  # output dimensions per backward pass
MIX = (M.Inkling2LoopBlockAttentionResidual, M.Inkling2LoopMessageAttentionResidual)

def run_visits(llm, ids, grad=False):
    """box_utils.run_visits for any pass count: (srcs in IDX order, final). With fewer than 3 passes the coda's 6 layer calls come last and are not sources."""
    outs, attn, moe, final = [], [], [], []
    hooks = [llm.final_input.register_forward_hook(lambda m, a, o: final.append(o[0]))]
    for layer in llm.layers:
        value_norm = layer.v_input_layernorm if layer.attention_type == "full_attention" else layer.input_layernorm
        hooks += [layer.register_forward_pre_hook(lambda m, a: attn.append(None)), value_norm.register_forward_pre_hook(lambda m, a: attn.__setitem__(-1, a[0])), layer.post_attention_layernorm.register_forward_pre_hook(lambda m, a: moe.append(a[0])), layer.register_forward_hook(lambda m, a, o: outs.append(o))]
    emb = llm.embed_tokens(ids).requires_grad_(grad)
    llm(inputs_embeds=emb, use_cache=False)
    for h in hooks: h.remove()
    assert len(outs) == 12 + 12 * PASSES and len(final) == 1, (len(outs), len(final))
    return [emb, *outs[:NV], *attn[:NV], *moe[:NV]], final[0]

def unweighted_norm(self, x):
    y = x.float()
    return (y * t.rsqrt(y.square().mean(-1, keepdim=True) + self.eps).detach()).to(x.dtype)

def weighted_norm(self, x):
    y = x.float()
    return (self.weight * (y * t.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.variance_epsilon).detach())).to(x.dtype)  # the model's order of operations, so that the forward pass is bit-identical

def message_gate(self, h, m):
    h, m = h.float(), m.float()
    z = self.down_proj(t.cat([self.norm(h), self.norm(m)], -1).to(self.down_proj.weight.dtype)).float()
    return (1 - t.tanh(self.forget_gate_proj(z)).detach()) * h + t.tanh(self.message_gate_proj(z)).detach() * m

def output_gate(self, attn_output, h):
    return self.linear((attn_output.float() * t.sigmoid(self.gate_proj(h).float()).detach()).to(attn_output.dtype))

def attention(module, query, key, value, attention_mask, scaling, dropout=0.0, position_bias=None, sinks=None, **kwargs):
    """The model's eager_attention_forward, with the softmax weights as constants in the block mixes (rule x) or in the layers' attention (rule a)."""
    k, v = M.repeat_kv(key, module.num_key_value_groups), M.repeat_kv(value, module.num_key_value_groups)
    w = query @ k.transpose(2, 3) * scaling
    if position_bias is not None: w = w + position_bias
    if attention_mask is not None: w = w + attention_mask
    w = F.softmax(w if sinks is None else t.cat([w, sinks], -1), dim=-1, dtype=t.float32)
    if sinks is not None: w = w[..., :-1]  # the sink is one extra logit per query with a zero value
    if ("x" if isinstance(module, MIX) else "a") in RULES: w = w.detach()
    return (w.to(query.dtype) @ v).transpose(1, 2).contiguous(), w

def apply_rules(llm):
    if "n" in RULES: M.Inkling2LoopUnweightedRMSNorm.forward, M.Inkling2LoopRMSNorm.forward = unweighted_norm, weighted_norm
    if "g" in RULES: M.Inkling2LoopMessageGate.forward = message_gate
    if "o" in RULES: M.Inkling2LoopGatedOutputProjection.forward = output_gate
    if "x" in RULES or "a" in RULES:
        llm.config._attn_implementation = "eager"
        M.eager_attention_forward = attention
    if "r" in RULES:
        route = M.Inkling2LoopTopKRouter.forward
        M.Inkling2LoopTopKRouter.forward = lambda self, h: (lambda logits, w, i: (logits, w.detach(), i))(*route(self, h))
    if "h" in RULES:
        act = M.Inkling2LoopSoftcappedSwiGLU.forward
        M.Inkling2LoopSoftcappedSwiGLU.forward = lambda self, gate, up: (lambda y: (y + y.detach()) / 2)(act(self, gate, up))

api = HfApi()
api.create_repo("eekay/looplens-jlens", private=True, exist_ok=True)  # before the model loads, so a token that cannot write fails at once
model, llm, tok = load_model()
for layer in llm.layers: layer.mlp.experts.forward = types.MethodType(experts_forward, layer.mlp.experts)
llm.config.loop_num_passes = PASSES
box_utils.run_visits = run_visits  # box_utils.jacobian calls it
print(f"{cyan}{NAME}: {len(IDX)} sources, attention kernel {llm.config._attn_implementation}, weights on the GPU {t.cuda.memory_allocated() / 1e9:.1f} GB{endc}", flush=True)

if STAGE == "check":
    ids = fineweb_ids(tok, 0, 1).cuda()
    groups = {"embedding": [0]} | {f"{site} {name}": [1 + 0 * NV + k * NV + v for v in range(a, min(b, NV))] for k, site in enumerate(("out", "attn in", "moe in")) for name, (a, b) in {"prelude": (0, 6), "pass 1": (6, 18), "pass 2": (18, 30), "pass 3": (30, 42), "coda": (42, 48)}.items() if a < NV}  # positions in IDX order
    with t.no_grad(): plain = model(input_ids=ids).logits[0].float()
    J0, L0, _, _ = box_utils.jacobian(llm, ids, COT, n_rows=COT)
    apply_rules(llm)
    with t.no_grad(): ruled = model(input_ids=ids).logits[0].float()
    print(f"{cyan}forward with the rules against without: max logit difference {(ruled - plain).abs().max().item():.4f}, top-1 agrees on {(ruled.argmax(-1) == plain.argmax(-1)).float().mean().item():.3f} of positions, next tokens {[tok.decode([i]) for i in ruled[-1].topk(5).indices.tolist()]}{endc}", flush=True)
    t.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    J1, L1, _, _ = box_utils.jacobian(llm, ids, COT, n_rows=COT)
    per_row = (time.perf_counter() - t0) / COT
    print(f"{cyan}{per_row:.3f} s per row, {per_row * 2304:.0f} s per prompt, {per_row * 2304 * N / 3600:.2f} h for {N} prompts, peak {t.cuda.max_memory_allocated() / 1e9:.1f} GB{endc}", flush=True)
    for name, g in groups.items():
        print(f"{gray}{name:16s} J_mean with rules against without: relative difference {((J1[g, :COT] - J0[g, :COT]).norm() / J0[g, :COT].norm()).item():.3f}, norm ratio {(J1[g, :COT].norm() / J0[g, :COT].norm()).item():.3f}{endc}")
    for name, L in (("without", L0), ("with", L1)):  # the last source visit's output is read by later sublayers only through RMS norm and a mix: with n and x it is a linear read, so its same-position Jacobian is a multiple of the identity
        blk = L[NV, :COT, :COT]
        print(f"{cyan}same-position Jacobian at the output of visit {NV - 1}, {name} rules: diagonal mean {blk.diag().mean().item():.4f}, off-diagonal norm over diagonal norm {((blk - blk.diag().diag()).norm() / blk.diag().norm()).item():.3f}{endc}")

if STAGE == "fit":
    apply_rules(llm)
    os.makedirs(OUT, exist_ok=True)
    ids = fineweb_ids(tok, START, N)
    norms = []  # per prompt, the norm of J_mean at each source
    for c in range(N // 16):
        path = f"{OUT}/sums_{c:03d}.safetensors"
        if os.path.exists(path):  # a restarted run picks up at the first chunk without a file
            norms += list(load_file(path)["norms"])
            continue
        sum_mean, sum_last, count = 0, 0, t.zeros(len(IDX))
        for i in range(c * 16, (c + 1) * 16):
            t0 = time.perf_counter()
            J_mean, J_last, _, _ = box_utils.jacobian(llm, ids[i:i + 1].cuda(), COT)
            norm = J_mean.norm(dim=(1, 2))
            keep = norm <= 5 * t.stack(norms).median(0).values if len(norms) >= 8 else t.ones(len(IDX), dtype=t.bool)  # a prompt is left out of a source's sum when its Jacobian there is over 5 times the median so far
            norms.append(norm)
            sum_mean, sum_last, count = sum_mean + J_mean * keep[:, None, None], sum_last + J_last * keep[:, None, None], count + keep
            print(f"{gray}prompt {i + 1}/{N}  {time.perf_counter() - t0:.0f} s  sources left out {(~keep).sum().item()}  largest norm over median {(norm / t.stack(norms).median(0).values).max().item():.1f}{endc}", flush=True)
        save_file({"J_mean": sum_mean, "J_last": sum_last, "count": count, "norms": t.stack(norms[-16:]), "idx": t.tensor(IDX)}, path, metadata=CFG)
        api.upload_file(path_or_fileobj=path, path_in_repo=f"{NAME}/sums_{c:03d}.safetensors", repo_id="eekay/looplens-jlens")
        print(f"{green}chunk {c} saved and uploaded{endc}", flush=True)
