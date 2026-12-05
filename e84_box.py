import json
import os
import random
import re
import sys
from collections import defaultdict

import torch as t

from mechtools import *

from box_utils import load_model

# E84, box side: the model's own replies, for the gates of the new eval families. From ~/looplens on a box with the weights:
#   python e84_box.py replies    greedy continuations of the asks in data/e84/asks.json ({ask: new tokens}) -> runs/e84/replies.json ({ask: continuation, special tokens shown})
#   python e84_box.py poem       couplet first lines on the topics of data/e84/raw/poem_topics.txt, gated on the model's own second lines as e59_box.py poem does
#                                -> runs/e84/poem_cands.jsonl (every candidate, with its greedy rhyme word and how many of 8 sampled second lines share it)
# Batches hold prompts of one token length, so nothing is padded (E62: left-padded batches change the first word of a reply).
STAGE = sys.argv[1]
CT = "<|content_text|>"
model, llm, tok = load_model()
enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
CHAT = lambda u: tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, reasoning_effort=0) + "<|message_model|>"  # utils.chat

def gen(texts: list[str], n: int, temp: float = 0.0, repeat: int = 1, rows: int = 256) -> list[list[str]]:
    """repeat continuations of n new tokens for each text: greedy at temp 0, else sampled at temp."""
    by_len, out = defaultdict(list), {}
    for k, x in enumerate(texts): by_len[len(enc(x))].append(k)
    parts = [ks[i:i + rows // repeat] for ks in by_len.values() for i in range(0, len(ks), rows // repeat)]
    for ks in pbar(parts, desc=f"{STAGE} n={n} temp={temp}"):
        ids = t.tensor([enc(texts[k]) for k in ks], device="cuda").repeat_interleave(repeat, 0)
        with t.no_grad():
            g = model.generate(input_ids=ids, attention_mask=t.ones_like(ids), max_new_tokens=n, **(dict(do_sample=True, temperature=temp) if temp else dict(do_sample=False)))
        for j, k in enumerate(ks): out[k] = [tok.decode(row[ids.shape[1]:]) for row in g[j * repeat:(j + 1) * repeat]]
    return [out[k] for k in range(len(texts))]

def end_word(text: str) -> str | None:
    """The last word of the first line of a continuation, lowercased, or None if the line has no word (e59_box.py's)."""
    words = re.findall(r"[A-Za-z']+", re.split(r"\n|<\|", text)[0])
    return words[-1].lower().strip("'") if words else None

if STAGE == "replies":
    asks = json.load(open("data/e84/asks.json"))
    reply = json.load(open("runs/e84/replies.json")) if os.path.exists("runs/e84/replies.json") else {}  # a second run does only the asks that are new
    for n in sorted(set(asks.values())):
        part = [a for a, m in asks.items() if m == n and a not in reply]
        reply |= {a: r[0] for a, r in zip(part, gen(part, n))}
        json.dump(reply, open("runs/e84/replies.json", "w"), ensure_ascii=False)
    some = random.Random(0).sample(list(asks), 48)
    alone = [gen([a], asks[a])[0][0] for a in some]
    first = lambda s: (re.sub(r"<\|[^|]*\|>", " ", s).split() or [""])[0].strip(".,").lower()
    print(f"{cyan}{len(asks)} asks; against batch 1 on 48 asks: same string {np.mean([a == reply[k] for a, k in zip(alone, some)]):.0%}, same first word {np.mean([first(a) == first(reply[k]) for a, k in zip(alone, some)]):.0%}{endc}", flush=True)
    print("E84_REPLIES_DONE", flush=True)

if STAGE == "poem":
    random.seed(0)
    t.manual_seed(0)
    topics = [x.strip() for x in open("data/e84/raw/poem_topics.txt") if x.strip()]
    asks = [CHAT(f"Write a rhyming couplet about {x}.") + CT for x in topics]
    lines = [g[0].split("\n")[0].strip() for temp in (0.0, 1.0) for g in gen(asks, 28, temp)]
    lines = list(dict.fromkeys(x for x in lines if 4 <= len(x.split()) <= 14 and "<|" not in x and end_word(x)))
    print(f"{gray}{len(lines)} distinct first lines{endc}", flush=True)
    cands = [(f"{r}-{k:03d}", r, prompt, line) for k, line in enumerate(lines) for r, prompt in [("chat", CHAT("Write a rhyming couplet.") + CT + line + "\n"), ("plain", "A rhyming couplet:\n" + line + "\n")]]
    greedy, samples = gen([c[2] for c in cands], 20), gen([c[2] for c in cands], 20, temp=1.0, repeat=8)
    with open("runs/e84/poem_cands.jsonl", "w") as f:
        for (cid, r, prompt, line), (text,), ss in zip(cands, greedy, samples):
            w, sampled = end_word(text), [end_word(s) for s in ss]
            f.write(json.dumps({"id": f"g-poem-{cid}", "kind": r, "model_input": prompt, "line_one": line, "intermediate": w, "second_line": text.split("\n")[0], "commit": sampled.count(w), "sampled": sampled,
                "complete": bool(re.search(r"\n|<\|end_message\|>", text)), "in_line": w is not None and re.search(rf"(?<![a-z]){w}(?![a-z])", line.lower()) is not None}) + "\n")
    print("E84_POEM_DONE", flush=True)
