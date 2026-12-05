import random
import sys

import torch as t

from mechtools import *

from box_utils import load_model

# E110, box side. From ~/looplens on a box with the weights:
#   python e110_box.py replies <asks.json> <out.json>       greedy continuations of the prompts of a {model_input: new tokens} file -> {model_input: ids}
#   python e110_box.py samples <asks.json> <out.json> <n>   n sampled 72-token continuations (the model's generation config, temperature 1) of a list of prompts -> {model_input: [ids] * n}
# Batches hold prompts of one token length, so nothing is padded.
STAGE, SRC, OUT = sys.argv[1:4]
model, llm, tok = load_model()
enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]

def generate(texts: list[str], rows: int, new: int, **kw) -> list[list[list[int]]]:
    by_len, out = defaultdict(list), {}
    for k, x in enumerate(texts): by_len[len(enc(x))].append(k)
    for ks in pbar([ks[i:i + rows] for ks in by_len.values() for i in range(0, len(ks), rows)], desc=f"{STAGE} {new} tokens"):
        ids = t.tensor([enc(texts[k]) for k in ks], device="cuda")
        with t.no_grad():
            g = model.generate(input_ids=ids, attention_mask=t.ones_like(ids), max_new_tokens=new, **kw)[:, ids.shape[1]:]
        n = kw.get("num_return_sequences", 1)
        for j, k in enumerate(ks): out[k] = g[j * n:(j + 1) * n].tolist()
    return [out[k] for k in range(len(texts))]

if STAGE == "replies":
    asks = json.load(open(SRC))
    reply = {}
    for n in sorted(set(asks.values())):
        part = [a for a, m in asks.items() if m == n]
        reply |= {a: g[0] for a, g in zip(part, generate(part, 256, n, do_sample=False))}
    json.dump(reply, open(OUT, "w"))
    some = random.Random(0).sample(list(asks), 24)
    print(f"{cyan}{len(asks)} asks; against batch 1 on 24: same ids {np.mean([generate([a], 1, asks[a], do_sample=False)[0][0] == reply[a] for a in some]):.0%}{endc}", flush=True)

if STAGE == "samples":
    texts = json.load(open(SRC))
    json.dump(dict(zip(texts, generate(texts, 16, 72, do_sample=True, num_return_sequences=int(sys.argv[4])))), open(OUT, "w"))
print(f"E110_{STAGE.upper()}_DONE", flush=True)
