import sys

import torch as t
from safetensors.torch import save_file

from mechtools import *

from box_utils import load_model

# E30, box side: states at the space-rule read token. The rule: a chat prompt (ending in <|message_model|>) gets <|content_text|> appended and is read there, as the v2 entry
# does; a plain-text prompt gets token 220 (a lone ' ') appended unless its last token already is 220, and is read at its last token after that. Ids are appended as ids, not as text.
#   python e30_box.py test <set> ...    runs/sup/<set>_e30c_states.safetensors (the current rule: chat at the appended token, plain text at its own last token) and
#                                       runs/sup/<set>_e30s_states.safetensors (the space rule), both from one forward pass of the space-rule ids: the model is causal, so the
#                                       state at the prompt's own last token is the same in both. Each file has states, qstates and cstates, all at that rule's token.
#   python e30_box.py train <set> ...   runs/sup/<set>sp_states.safetensors (cstates only, at the space rule's token) and data/<set>sp.jsonl (a copy of data/<set>.jsonl),
#                                       so box_sup.py train and gate read them as the sets <set>sp with pos=content.
#   python e30_box.py trainbd <set> ... the same under the boundary rule, as <set>bd: a plain-text prompt gets 220 appended only if its last token starts with a space and is not
#                                       whitespace, or is one of . , : ; ? ! (where a space would come next in spaced text); otherwise it is read at its own last token.
# test also writes runs/sup/<set>_e30_next.safetensors: the model's own 20 most likely next tokens and their log-probabilities at both tokens.
# The states are the active block entering each of the 48 visits, as box_sup.py states takes them. Prompts of one length run in one batch, so nothing is padded.

SPACE = 220
BATCH = 64
MODE = sys.argv[1]
model, llm, tok = load_model()
REPLY, CONTENT = (tok.convert_tokens_to_ids(x) for x in ("<|message_model|>", "<|content_text|>"))

def entering_states(ids, pos):
    """The active block entering each of the 48 visits, for ids [b, seq] at each row's positions pos [b, p]: [b, 48, p, d], and the model's own next-token
    distribution there, as its 20 most likely ids and their log-probabilities [b, p, 20] each."""
    got, rows = [], t.arange(len(ids))[:, None]
    hooks = [layer.register_forward_pre_hook(lambda m, a, kw: got.append((a[0] if a else kw["hidden_states"])[rows, pos].clone()), with_kwargs=True) for layer in llm.layers]
    with t.no_grad():
        logits = model(input_ids=ids.cuda(), use_cache=False).logits[rows, pos].float()
    for h in hooks: h.remove()
    assert len(got) == 48, len(got)
    top = logits.log_softmax(-1).topk(20)
    return t.stack(got, 1), top.indices.cpu(), top.values.cpu()

def space_rule(ids):
    """(the ids read under the space rule, the position of the current rule's token in them)."""
    if ids[-1] == REPLY: return ids + [CONTENT], len(ids)
    if ids[-1] == SPACE: return ids, len(ids) - 1
    return ids + [SPACE], len(ids) - 1

def boundary(ids):
    """Whether the boundary rule reads a plain-text prompt at an appended (or its own final) 220."""
    last = tok.decode([ids[-1]])
    return ids[-1] == SPACE or (last[:1] == " " and last.strip() != "") or last in (".", ",", ":", ";", "?", "!")

for name in sys.argv[2:]:
    rows = [json.loads(l) for l in open(f"data/{name}.jsonl")]
    enc = [space_rule(tok(q["model_input"], add_special_tokens=False)["input_ids"]) for q in rows]
    pos = [[len(ids) - 1, old] for ids, old in enc]  # [space rule, current rule]
    by_len = defaultdict(list)
    for k, (ids, _) in enumerate(enc): by_len[len(ids)].append(k)
    batches = [ks[i:i + BATCH] for ks in by_len.values() for i in range(0, len(ks), BATCH)]
    states = t.zeros(len(rows), 48, 2, llm.config.hidden_size, dtype=t.bfloat16)
    next_ids, next_lp = t.zeros(len(rows), 2, 20, dtype=t.long), t.zeros(len(rows), 2, 20)
    for ks in pbar(batches, desc=f"states {name}"):
        h, next_ids[ks], next_lp[ks] = entering_states(t.tensor([enc[k][0] for k in ks]), t.tensor([pos[k] for k in ks]))
        states[ks] = h.cpu()
    some = list(range(0, len(rows), max(1, len(rows) // 32)))[:32]  # how far a batched state is from the same prompt run alone
    alone = t.cat([entering_states(t.tensor([enc[k][0]]), t.tensor([pos[k]]))[0].cpu() for k in some])
    cos = t.cosine_similarity(alone.float(), states[some].float(), dim=-1)
    print(f"{cyan}{name}: batched against batch 1, cosine over {len(some)} prompts: median {cos.median():.4f}, lowest visit mean {cos.mean((0, 2)).min():.4f}; {sum(p[0] != p[1] for p in pos)} of {len(rows)} prompts read at a new token{endc}", flush=True)
    meta = {"ids": json.dumps([q["id"] for q in rows])}
    if MODE == "test":
        for k, tag in [(0, "e30s"), (1, "e30c")]:
            x = states[:, :, k].contiguous()
            save_file({"states": x, "qstates": x.clone(), "cstates": x.clone()}, f"runs/sup/{name}_{tag}_states.safetensors", metadata=meta)
        save_file({"ids": next_ids, "logprobs": next_lp}, f"runs/sup/{name}_e30_next.safetensors", metadata=meta | {"pos": "[space rule, current rule]"})
    if MODE == "trainbd":
        bd = t.tensor([q["model_input"].endswith("<|message_model|>") or boundary(tok(q["model_input"], add_special_tokens=False)["input_ids"]) for q in rows])
        print(f"{name}: the boundary rule reads {int(bd.sum())} of {len(rows)} at the space rule's token", flush=True)
        save_file({"cstates": t.where(bd[:, None, None], states[:, :, 0], states[:, :, 1]).contiguous()}, f"runs/sup/{name}bd_states.safetensors", metadata=meta)
        with open(f"data/{name}bd.jsonl", "w") as f:
            f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in rows)
    if MODE == "train":
        save_file({"cstates": states[:, :, 0].contiguous()}, f"runs/sup/{name}sp_states.safetensors", metadata=meta)
        with open(f"data/{name}sp.jsonl", "w") as f:
            f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in rows)
    print(f"{green}{name}: saved ({MODE}){endc}", flush=True)
    del states
