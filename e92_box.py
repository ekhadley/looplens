import random
import sys

import torch as t
from safetensors.torch import save_file

from mechtools import *

from box_utils import load_model

# E92, box side. From ~/looplens on a box with the weights:
#   python e92_box.py replies     greedy continuations of the asks in data/e92/asks.json ({ask: new tokens}) -> runs/e92/replies.json ({ask: continuation, special tokens shown})
#   python e92_box.py states      for every row of data/e92.jsonl, the active block entering all 48 visits at the read position -> runs/e92/states.safetensors
#                                 ("states" [n, 48, d] at the entries' position: a chat prompt's appended <|content_text|>, plain text's last token; "mstates" at a chat prompt's
#                                 <|message_model|>, plain text's last token again; metadata "ids")
# Batches hold prompts of one token length, so nothing is padded (E62: left-padded batches change the first word of a reply).
STAGE = sys.argv[1]
CT = "<|content_text|>"
model, llm, tok = load_model()
enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]

def gen(texts: list[str], n: int, rows: int = 256) -> list[str]:
    by_len, out = defaultdict(list), {}
    for k, x in enumerate(texts): by_len[len(enc(x))].append(k)
    parts = [ks[i:i + rows] for ks in by_len.values() for i in range(0, len(ks), rows)]
    for ks in pbar(parts, desc=f"replies n={n}"):
        ids = t.tensor([enc(texts[k]) for k in ks], device="cuda")
        with t.no_grad():
            g = model.generate(input_ids=ids, attention_mask=t.ones_like(ids), max_new_tokens=n, do_sample=False)
        for j, k in enumerate(ks): out[k] = tok.decode(g[j, ids.shape[1]:])
    return [out[k] for k in range(len(texts))]

def entering_states(ids, pos):
    """The active block entering each of the 48 visits, for ids [b, seq] at token positions pos [b, p]: [b, 48, p, d] (box_sup.py's)."""
    got, rows = [], t.arange(len(ids))[:, None]
    hooks = [layer.register_forward_pre_hook(lambda m, a, kw: got.append((a[0] if a else kw["hidden_states"])[rows, pos].clone()), with_kwargs=True) for layer in llm.layers]
    with t.no_grad():
        llm(input_ids=ids.cuda(), use_cache=False)
    for h in hooks: h.remove()
    assert len(got) == 48, len(got)
    return t.stack(got, 1)

if STAGE == "replies":
    asks = json.load(open("data/e92/asks.json"))
    reply = {}
    for n in sorted(set(asks.values())):
        part = [a for a, m in asks.items() if m == n]
        reply |= dict(zip(part, gen(part, n)))
    json.dump(reply, open("runs/e92/replies.json", "w"), ensure_ascii=False)
    some = random.Random(0).sample(list(asks), 32)
    alone = [gen([a], asks[a])[0] for a in some]
    print(f"{cyan}{len(asks)} asks; against batch 1 on 32 asks: same string {np.mean([a == reply[k] for a, k in zip(alone, some)]):.0%}{endc}", flush=True)
    print("E92_REPLIES_DONE", flush=True)

if STAGE == "states":
    rows = [json.loads(l) for l in open("data/e92.jsonl")]
    is_chat = [q["model_input"].endswith("<|message_model|>") for q in rows]
    ids = [enc(q["model_input"] + CT * c) for q, c in zip(rows, is_chat)]
    assert all(x[:len(x) - c] == enc(q["model_input"]) for q, c, x in list(zip(rows, is_chat, ids))[:300]), "appending <|content_text|> changed the prompt's tokens"
    pos = [[len(x) - 1, len(x) - 1 - c] for x, c in zip(ids, is_chat)]
    by_len = defaultdict(list)
    for k, x in enumerate(ids): by_len[len(x)].append(k)
    batches = [ks[i:i + 32] for ks in by_len.values() for i in range(0, len(ks), 32)]
    S = t.zeros(len(rows), 48, 2, llm.config.hidden_size, dtype=t.bfloat16)
    for ks in pbar(batches, desc="states"):
        S[ks] = entering_states(t.tensor([ids[k] for k in ks]), t.tensor([pos[k] for k in ks])).cpu()
    ks = random.Random(0).sample(range(len(rows)), 48)
    alone = t.cat([entering_states(t.tensor([ids[k]]), t.tensor([pos[k]])).cpu() for k in ks])
    cos = t.cosine_similarity(alone.float(), S[ks].float(), dim=-1)
    print(f"{cyan}batched against batch 1, cosine over 48 prompts: median {cos.median():.4f}, lowest visit mean {cos.mean((0, 2)).min():.4f}{endc}", flush=True)
    save_file({"states": S[:, :, 0].contiguous(), "mstates": S[:, :, 1].contiguous()}, "runs/e92/states.safetensors", metadata={"ids": json.dumps([q["id"] for q in rows])})
    print("E92_STATES_DONE", flush=True)
