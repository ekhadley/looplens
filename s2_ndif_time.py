#%% E26 time check: what a restart readout costs on NDIF. A restart readout edits the active block at one visit at the read position and reads the model's final logits,
# so each restart visit needs its own run of the later layers. Two ways to get them, against the v2-style read-only trace, on 25 local two-hop questions per request:
#   plain       one forward pass per question, the logit lens at 9 visits (as the v2 entry's plain-text route, without its weights)
#   batched     one forward pass per question on R+1 copies of the prompt: row 0 is read as in plain, row k is edited at RESTART[k-1] and its last-token logits read
#   sequential  R+1 forward passes per question: the plain one, then one per restart visit
# The edit is a fixed scaling (h * 1.01), which costs what a rank-16 map costs; only the timing matters here. Wall time includes NDIF's queue, which the log's status lines show.
#   python s2_ndif_time.py
import time

import nnsight
from nnsight import CONFIG, TransformersModel

from mechtools import *

CONFIG.set_default_api_key(os.environ["NDIF_KEY"])
model = TransformersModel("thinkingmachines/Inkling-2-Mini", task="image-text-to-text")  # this task gives model.output.logits (scratch/ndif_edit_check.py)
tok = model.tokenizer
llm = model.model.language_model
READ = [12, 24, 36, 43, 44, 45, 46, 47]
RESTART = [37, 38, 39, 40, 41]  # the state entering visit v is the output of the visit before it, v - 1, on pass 3: layer 6 + (v - 1 - 30)
N = 25

def address(v):
    return (v, 0) if v < 6 else (6 + (v - 6) % 12, (v - 6) // 12) if v < 42 else (v - 24, 0)

qs = [json.loads(l) for l in open("data/clean.jsonl")]
prompts = [q["model_input"] for q in qs if q["family"] == "multihop"][:N]
ids_all = [tok(p, add_special_tokens=False, return_tensors="pt")["input_ids"] for p in prompts]
EDIT_ROW = {v - 1: k + 1 for k, v in enumerate(RESTART)}  # visit whose output is the state entering a restart visit -> the row edited there

def trace_one(ids, rows):
    """One forward pass on `rows` copies of ids: row 0 read with the logit lens at READ, row k edited at RESTART[k-1]. Returns the token ids saved."""
    x = ids.repeat(rows, 1)
    out = []
    with model.trace({"input_ids": x, "attention_mask": t.ones_like(x)}) as tracer:
        for v in sorted(set(READ) | (set(EDIT_ROW) if rows > 1 else set())):  # one block per visit: the input (the state entering v) is read before the output is edited
            layer, p = address(v)
            for _ in tracer.iter[p]:
                if v in READ:
                    h = llm.layers[layer].input[0, -1]
                    out.append(model.lm_head(llm.norm(h)).topk(10).indices.cpu())
                if v in EDIT_ROW and rows > 1:
                    o = llm.layers[layer].output
                    o[EDIT_ROW[v], -1] = o[EDIT_ROW[v], -1] * 1.01
        if rows > 1:
            out.append(model.output.logits[1:, -1].topk(10).indices.cpu())
    return out

for mode in ["plain", "batched", "sequential"]:
    t0 = time.time()
    with model.session(remote=True):
        got = []
        for ids in ids_all:
            if mode == "plain": got.append(trace_one(ids, 1))
            if mode == "batched": got.append(trace_one(ids, len(RESTART) + 1))
            if mode == "sequential":
                got.append(trace_one(ids, 1))
                for v in RESTART:
                    x = ids
                    with model.trace({"input_ids": x, "attention_mask": t.ones_like(x)}) as tracer:
                        layer, p = address(v - 1)
                        for _ in tracer.iter[p]:
                            o = llm.layers[layer].output
                            o[0, -1] = o[0, -1] * 1.01
                        got.append(model.output.logits[0, -1].topk(10).indices.cpu())
        nnsight.save(got)
    print(f"{cyan}TIMING {mode}: {time.time() - t0:.1f} s wall for {N} questions{endc}", flush=True)
