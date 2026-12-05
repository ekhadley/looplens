import sys

import torch as t
from safetensors import safe_open
from safetensors.torch import save_file

from mechtools import *

from box_utils import load_model

# E31, box side. From the repo root on a box with the weights:
#   python e31_box.py reply <set> [batch]   greedy chat replies (do_sample=False, 8 new tokens) to the asks in data/<set>_cands.jsonl -> runs/sup/<set>_replies.json
#   python e31_box.py states <set> ...     the active block entering each of the 48 visits at two read tokens, from one forward pass of the space-rule ids:
#       the current rule (a chat prompt's appended <|content_text|>, plain text's own last token) -> runs/e31/train/runs/sup/<set>_states.safetensors, key cstates
#       the space rule (E30: plain text gets token 220 appended unless its last token is 220; chat as above) -> runs/e31/train/runs/sup/<set>sp_states.safetensors, key cstates
#     and writes runs/e31/train/data/<set>.jsonl and <set>sp.jsonl (links to data/<set>.jsonl), so box_sup.py train and gate, run from runs/e31/train, read the sets <set>
#     and <set>sp with pos=content. Prompts of one length run in one batch, so nothing is padded. runs/e31/train/data/sup_targets2.json links to data/e31_targets.json.

SPACE, BATCH = 220, 64
MODE = sys.argv[1]
TRAIN = "runs/e31/train"
model, llm, tok = load_model()
tok.pad_token = tok.pad_token or tok.eos_token
REPLY, CONTENT = (tok.convert_tokens_to_ids(x) for x in ("<|message_model|>", "<|content_text|>"))

def replies(texts, batch, max_new_tokens=8):
    """Greedy replies, special tokens shown, from left-padded batches."""
    tok.padding_side = "left"
    out = []
    for i in pbar(range(0, len(texts), batch), desc="replies"):
        enc = tok(texts[i:i + batch], add_special_tokens=False, return_tensors="pt", padding=True).to("cuda")
        with t.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None)
        out += [tok.decode(row[enc["input_ids"].shape[1]:]).replace(tok.pad_token, "") for row in gen]
    return out

if MODE == "reply":
    name, batch = sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 256
    cands = [json.loads(l) for l in open(f"data/{name}_cands.jsonl")]
    asks = sorted(dict.fromkeys([c["ask"] for c in cands] + [c["hop_ask"] for c in cands]), key=len)  # batches of similar length need little padding
    batched = replies(asks, batch)
    os.makedirs("runs/sup", exist_ok=True)
    json.dump(dict(zip(asks, batched)), open(f"runs/sup/{name}_replies.json", "w"), ensure_ascii=False)
    some = list(range(0, len(asks), len(asks) // 48))[:48]
    agree = np.mean([a == b for a, b in zip(replies([asks[k] for k in some], 1), [batched[k] for k in some])])
    print(f"{cyan}batched replies are the same string as batch-1 replies on {agree:.0%} of 48 asks; first replies: {batched[:3]}{endc}", flush=True)
    assert agree >= 0.5, "batched generation is broken"

def entering_states(ids, pos):
    """The active block entering each of the 48 visits, for ids [b, seq] at each row's positions pos [b, p]: [b, 48, p, d]."""
    got, rows = [], t.arange(len(ids))[:, None]
    hooks = [layer.register_forward_pre_hook(lambda m, a, kw: got.append((a[0] if a else kw["hidden_states"])[rows, pos].clone()), with_kwargs=True) for layer in llm.layers]
    with t.no_grad():
        llm(input_ids=ids.cuda(), use_cache=False)
    for h in hooks: h.remove()
    assert len(got) == 48, len(got)
    return t.stack(got, 1)

def space_rule(ids):
    """(the ids read under the space rule, the position of the current rule's token in them). A chat prompt gets <|content_text|> under both rules."""
    if ids[-1] == REPLY: return ids + [CONTENT], len(ids)
    if ids[-1] == SPACE: return ids, len(ids) - 1
    return ids + [SPACE], len(ids) - 1

if MODE == "states":
    os.makedirs(f"{TRAIN}/runs/sup", exist_ok=True)
    os.makedirs(f"{TRAIN}/data", exist_ok=True)
    if not os.path.exists(f"{TRAIN}/data/sup_targets2.json"): os.symlink(os.path.abspath("data/e31_targets.json"), f"{TRAIN}/data/sup_targets2.json")
    for name in sys.argv[2:]:
        rows = [json.loads(l) for l in open(f"data/{name}.jsonl")]
        enc = [space_rule(tok(q["model_input"], add_special_tokens=False)["input_ids"]) for q in rows]
        pos = [[old, len(ids) - 1] for ids, old in enc]  # [current rule, space rule]
        by_len = defaultdict(list)
        for k, (ids, _) in enumerate(enc): by_len[len(ids)].append(k)
        batches = [ks[i:i + BATCH] for ks in by_len.values() for i in range(0, len(ks), BATCH)]
        cur, sp = (t.zeros(len(rows), 48, llm.config.hidden_size, dtype=t.bfloat16) for _ in range(2))
        for ks in pbar(batches, desc=f"states {name}"):
            h = entering_states(t.tensor([enc[k][0] for k in ks]), t.tensor([pos[k] for k in ks])).cpu()
            cur[ks], sp[ks] = h[:, :, 0], h[:, :, 1]
        some = list(range(0, len(rows), max(1, len(rows) // 32)))[:32]  # how far a batched state is from the same prompt run alone
        alone = t.cat([entering_states(t.tensor([enc[k][0]]), t.tensor([pos[k]])).cpu() for k in some])
        cos = t.cosine_similarity(alone.float(), t.stack([cur[some], sp[some]], 2).float(), dim=-1)
        print(f"{cyan}{name}: batched against batch 1, cosine over {len(some)} prompts: median {cos.median():.4f}, lowest visit mean {cos.mean((0, 2)).min():.4f}; {sum(p[0] != p[1] for p in pos)} of {len(rows)} prompts read at a new token under the space rule{endc}", flush=True)
        meta = {"ids": json.dumps([q["id"] for q in rows])}
        save_file({"cstates": cur}, f"{TRAIN}/runs/sup/{name}_states.safetensors", metadata=meta)
        save_file({"cstates": sp}, f"{TRAIN}/runs/sup/{name}sp_states.safetensors", metadata=meta)
        for s in (name, name + "sp"):
            if not os.path.exists(f"{TRAIN}/data/{s}.jsonl"): os.symlink(os.path.abspath(f"data/{name}.jsonl"), f"{TRAIN}/data/{s}.jsonl")
        print(f"{green}{name}: saved {tuple(cur.shape)} at both rules{endc}", flush=True)
        del cur, sp
