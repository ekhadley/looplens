import torch as t
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForImageTextToText, AutoTokenizer

from mechtools import *

# Helpers for scripts that run the model from its weights, on a rented box. utils.py is the NDIF side and is not imported here.

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
SEQ_LEN = 128
SKIP_FIRST = 16  # the J-lens paper leaves the first 16 positions out of its averages

def load_model():
    """The model on this machine's GPU. transformers expands the 4-bit and 8-bit expert weights on load, so it takes about 53 GB in bf16. Returns (model, llm, tok)."""
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=t.bfloat16, device_map="cuda").eval().requires_grad_(False)
    return model, model.model.language_model, AutoTokenizer.from_pretrained(MODEL_ID)

def experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """Stands in for Inkling2LoopExperts.forward, with the same output: each token's 8 expert outputs, weighted and summed. Token-expert pairs are sorted by expert, each expert runs once on its own pairs, and the results go back to token order.
    For batched backward passes: torch.func.vmap has no rule for the grouped_mm kernel that transformers uses by default, and runs it one row at a time. Forward-only work is faster on the default."""
    k = top_k_index.shape[1]
    order = top_k_index.reshape(-1).argsort(stable=True)  # pair p is token p // k
    xs = hidden_states[order // k].split(t.bincount(top_k_index.reshape(-1), minlength=self.num_experts).tolist())
    out = t.cat([F.linear(self._apply_gate(F.linear(x, self.gate_up_proj[e])), self.down_proj[e]) for e, x in enumerate(xs) if len(x)])
    out = out * top_k_weights.reshape(-1)[order, None]  # fp32 from here on
    return out[order.argsort()].view(-1, k, out.shape[-1]).sum(1).to(hidden_states.dtype)

def fineweb_ids(tok, start, n):
    """Token ids [n, SEQ_LEN] of FineWeb documents start to start+n-1, counting only documents of at least SEQ_LEN tokens. Raw text, cut to the first SEQ_LEN tokens. The tokenizer has no BOS."""
    rows = []
    for doc in load_dataset("HuggingFaceFW/fineweb", "sample-10BT", split="train", streaming=True):
        ids = tok(doc["text"], add_special_tokens=False)["input_ids"]
        if len(ids) >= SEQ_LEN: rows.append(ids[:SEQ_LEN])
        if len(rows) == start + n: return t.tensor(rows[start:])

def run_visits(llm, ids, grad=False):
    """One forward pass over ids [batch, seq]. Returns (srcs, final).
    srcs is a list of 145 states [batch, seq, d]: the token embedding (0), then for each of the 48 visits in run order the active block leaving it (1+v), its attention input (49+v) and its MoE input (97+v).
    The attention input is the state entering the RMSNorm on the attention's value path. The MoE input is the state entering post_attention_layernorm. Both come after the message gate on passes 2 and 3. Visit 0's attention input is the embedding itself.
    final is the output of llm.final_input, which goes into llm.norm."""
    outs, attn, moe, final = [], [], [], []
    hooks = [llm.final_input.register_forward_hook(lambda m, a, o: final.append(o[0]))]
    for layer in llm.layers:
        value_norm = layer.v_input_layernorm if layer.attention_type == "full_attention" else layer.input_layernorm
        hooks += [
            layer.register_forward_pre_hook(lambda m, a: attn.append(None)),
            value_norm.register_forward_pre_hook(lambda m, a: attn.__setitem__(-1, a[0])),  # on passes 2 and 3 a sliding core layer calls this norm for the query, then the key, then the value, and the last call stays
            layer.post_attention_layernorm.register_forward_pre_hook(lambda m, a: moe.append(a[0])),
            layer.register_forward_hook(lambda m, a, o: outs.append(o)),
        ]
    emb = llm.embed_tokens(ids).requires_grad_(grad)
    llm(inputs_embeds=emb, use_cache=False)
    for h in hooks: h.remove()
    assert len(outs) == len(attn) == len(moe) == 48 and len(final) == 1, (len(outs), len(attn), len(moe), len(final))
    return [emb, *outs, *attn, *moe], final[0]

def jacobian(llm, ids, cot_batch, n_rows=None):
    """Jacobians of the final state with respect to the 145 sources of run_visits, for one prompt, ids [1, seq]. Scored positions are SKIP_FIRST to seq-2.
    J_mean is the J-lens paper's estimator: the effect of a source position on the final state at itself and every later scored position, summed, then averaged over source positions.
    J_last is the same-position Jacobian at the last scored position.
    n_rows computes only the first n_rows output dimensions (for timing).
    Returns (J_mean [145, d, d], J_last [145, d, d], sources [145, seq, d] in the embedding's dtype, final [seq, d]). Row i of a Jacobian is output dimension i."""
    srcs, final = run_visits(llm, ids, grad=True)
    seq, d = final.shape[1:]
    valid = t.arange(SKIP_FIRST, seq - 1, device=final.device)
    J_mean, J_last = t.zeros(len(srcs), d, d), t.zeros(len(srcs), d, d)
    for d0 in range(0, n_rows or d, cot_batch):
        n = min(cot_batch, d - d0)
        cot = t.zeros(n, *final.shape, dtype=final.dtype, device=final.device)
        cot[t.arange(n, device=final.device)[:, None], 0, valid[None, :], d0 + t.arange(n, device=final.device)[:, None]] = 1  # row i is a one-hot at output dimension d0+i, at every scored position
        grads = t.func.vmap(lambda v: t.autograd.grad(final, srcs, v, retain_graph=True))(cot)  # one backward pass carries all n rows. autograd.grad's is_grads_batched goes through the old vmap, which runs most of this model's backward ops one row at a time
        for i, g in enumerate(grads):
            J_mean[i, d0:d0 + n] = g[:, 0, valid].float().mean(1).cpu()
            J_last[i, d0:d0 + n] = g[:, 0, valid[-1]].float().cpu()
    return J_mean, J_last, t.stack([x[0].detach().to(srcs[0].dtype) for x in srcs]).cpu(), final[0].detach().cpu()
