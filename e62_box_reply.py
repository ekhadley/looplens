import sys

import torch as t

from mechtools import *

from box_utils import load_model

# E62, box side: python e62_box_reply.py <set> [batch]. The model's greedy 12-token replies to the asks of data/<set>_cands.jsonl (ask, hop_ask), as box_sup.py reply writes
# them (runs/sup/<set>_replies.json, special tokens shown), but in batches of asks with one token length, so nothing is padded. box_sup.py's left-padded batches give
# another first word than NDIF does on a quarter of this family's chat asks and most of its plain ones.
name, batch = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 48
model, llm, tok = load_model()
cands = [json.loads(l) for l in open(f"data/{name}_cands.jsonl")]
asks = list(dict.fromkeys([c["ask"] for c in cands] + [c["hop_ask"] for c in cands]))
enc = [tok(a, add_special_tokens=False)["input_ids"] for a in asks]

def replies(ks: list[int]) -> list[str]:
    """Greedy replies to asks of one token length."""
    ids = t.tensor([enc[k] for k in ks], device="cuda")
    with t.no_grad():
        out = model.generate(input_ids=ids, attention_mask=t.ones_like(ids), max_new_tokens=12, do_sample=False)
    return [tok.decode(row[ids.shape[1]:]) for row in out]

by_len = defaultdict(list)
for k, ids in enumerate(enc): by_len[len(ids)].append(k)
reply = {}
for ks in pbar([ks[i:i + batch] for ks in by_len.values() for i in range(0, len(ks), batch)], desc=f"replies {name}"):
    reply |= dict(zip([asks[k] for k in ks], replies(ks)))
json.dump(reply, open(f"runs/sup/{name}_replies.json", "w"), ensure_ascii=False)
some = list(range(0, len(asks), max(1, len(asks) // 48)))[:48]
first = lambda s: (s.replace("<|end_message|>", " ").split() or [""])[0].strip(".,").lower()
alone = [replies([k])[0] for k in some]
print(f"{cyan}{name}: {len(asks)} asks; against batch 1 on 48 asks, same string {np.mean([a == reply[asks[k]] for a, k in zip(alone, some)]):.0%}, same first word {np.mean([first(a) == first(reply[asks[k]]) for a, k in zip(alone, some)]):.0%}{endc}", flush=True)
