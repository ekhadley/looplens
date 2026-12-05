import json
import os
import sys
import time
from collections import defaultdict

import torch as t
from safetensors.torch import load_file

from mechtools import *

from box_utils import load_model

import lenses  # the v10 entry's lenses.py, copied beside this file: sup_lens, gate, restart and fetch are the entry's own code

# E85, box side: the v10 entry run from the weights, with its restart edits (rsg at visits 37-40 on every route) in three arms. From ~/looplens on a box with the weights:
#   python e85_box.py     data/e85/questions.jsonl (id, model_input) and data/e85/mean.safetensors (v37..v40: E82's fixed vectors) -> runs/e85/reads.json
#       {id: {"route": chat | plain | sum, "<lens>/<visit>": [top 10 token ids]}} with lens gen and a2 (stored-state lines, the same in every arm) and three restart arms:
#       rsg   the trained edit (lenses.restart)
#       fix   h + m_v, where m_v is E82's vector: the trained edit averaged over 450 questions of data/clean.jsonl, one vector per visit for every prompt
#       rfix  h + r_v, where r_v is the trained edit averaged over the other half (by parity of the question's index within its route) of this run's questions on the same route
# Pass 1 (batch 1) reads the state entering every visit at the read position; pass 2 runs 12 copies of the prompt (3 arms, 4 visits), each edited at one visit.
ROUTES = {  # the entry's (main.py)
    "chat": [("rsg", 37), ("rsg", 38), ("rsg", 39), ("rsg", 40), ("gen", 44), ("gen", 45), ("gen", 46), ("gen", 47)],
    "plain": [("gen", 12), ("gen", 24), ("gen", 36), ("rsg", 37), ("rsg", 38), ("rsg", 39), ("rsg", 40), ("gen", 44), ("gen", 45), ("gen", 46)],
    "sum": [("rsg", 37), ("rsg", 38), ("rsg", 39), ("rsg", 40), ("a2", 44)],
}
READ = {name: sorted({v for route in ROUTES.values() for lens, v in route if lens == name}) for name in ("gen", "a2")}
RV, ARMS, GATE_VISIT, GATE_SUM = [37, 38, 39, 40], ["rsg", "fix", "rfix"], 44, 1

model, llm, tok = load_model()
W = lenses.fetch("eekay/looplens-sup", "v9/lens.safetensors", token=os.environ["HF_TOKEN"])
M = load_file("data/e85/mean.safetensors")
REPLY, TEXT, END, USER = (tok.convert_tokens_to_ids(x) for x in ("<|message_model|>", "<|content_text|>", "<|end_message|>", "<|message_user|>"))
OPENERS = set(tok.convert_tokens_to_ids(["<|message_system|>", "<|message_user|>", "<|message_model|>", "<|message_tool|>"]))

def read_ids(ids):
    """The entry's read position (main.py's read_ids, NOTURN_APPEND on): (ids to run, read with the chat lineup)."""
    if ids[-1] == REPLY: return ids + [TEXT], True
    if ids[-2:] == [REPLY, TEXT]: return ids, True
    if ids[-1] == END and [i for i in ids if i in OPENERS][-1:] == [USER]: return ids + [REPLY, TEXT], True
    piece = lambda i: tok.decode([ids[i]])
    j = len(ids) - 1
    if not piece(j)[:1].isalnum(): return ids, False
    while j > 0 and not piece(j)[:1].isspace() and piece(j - 1)[-1:].isalnum(): j -= 1
    if j == 0 or not (piece(j)[:1].isspace() or piece(j - 1)[-1:].isspace()): return ids, False
    return ids[: j + 1], False

state = lambda a, kw: a[0] if a else kw["hidden_states"]
rows = [json.loads(l) for l in open("data/e85/questions.jsonl")]
res, D, IDS = {}, {}, {}

#%% pass 1: the gate, the stored-state lines and the trained edit's change of the state at each restart visit
t0 = time.time()
for q in pbar(rows, desc="pass 1"):
    ids, chat = read_ids(tok(q["model_input"], add_special_tokens=False)["input_ids"])
    got = []
    hooks = [layer.register_forward_pre_hook(lambda m, a, kw: got.append(state(a, kw)[0, -1].clone()), with_kwargs=True) for layer in llm.layers]
    with t.no_grad():
        llm(input_ids=t.tensor([ids]).cuda(), use_cache=False)
        for h in hooks: h.remove()
        assert len(got) == 48, len(got)  # hooks fire in visit order
        kind = lenses.gate(got[GATE_VISIT], {k: W[f"gate.{k}"] for k in ("W", "c")})
        r = {"route": "sum" if kind == GATE_SUM else "chat" if chat else "plain"}
        for name, visits in READ.items():
            for v in visits: r[f"{name}/{v}"] = lenses.sup_lens(model, got[v], {k: W[f"{name}.v{v}.{k}"] for k in ("A", "B", "b", "alpha")}).float().topk(10).indices.tolist()
        D[q["id"]] = t.stack([lenses.restart(got[v], {k: W[f"rsg.v{v}.{k}"] for k in ("X", "Y", "z")}).float() - got[v].float() for v in RV])  # [4, d]
    res[q["id"]], IDS[q["id"]] = r, ids
print(f"{gray}pass 1: {len(rows)} questions in {time.time() - t0:.0f} s; routes {({k: sum(r['route'] == k for r in res.values()) for k in ROUTES})}{endc}", flush=True)

#%% the route vectors, cross-fit: a question gets the mean edit of the questions on its route with the other index parity
by_route = defaultdict(list)
for q in rows: by_route[res[q["id"]]["route"]].append(q["id"])
RF = {}
for route, ids_ in by_route.items():
    for par in (0, 1):
        mean = t.stack([D[i] for i in ids_[1 - par :: 2]]).mean(0)
        for i in ids_[par::2]: RF[i] = mean
    full = t.stack([D[i] for i in ids_])
    m = full.mean(0)
    print(f"{gray}{route}: {len(ids_)} questions; per visit, share of the edit's squared norm in its route mean {[round((m[k].norm() ** 2 / full[:, k].pow(2).sum(-1).mean()).item(), 3) for k in range(4)]}, "
          f"cosine of the route mean with E82's vector {[round(t.cosine_similarity(m[k], M[f'v{v}'].cuda().float(), dim=0).item(), 3) for k, v in enumerate(RV)]}, norms {[round(m[k].norm().item()) for k in range(4)]} against {[round(M[f'v{v}'].norm().item()) for v in RV]}{endc}", flush=True)

#%% pass 2: copy 4 a + k of the prompt has arm a's edit of the state entering visit RV[k] at the last token; visit v is the third call of layer v - 24
t0 = time.time()
for q in pbar(rows, desc="pass 2"):
    ids = t.tensor([IDS[q["id"]]]).cuda().repeat(12, 1)
    calls = defaultdict(int)
    def edit(m, a, kw, k):
        calls[k] += 1
        if calls[k] != 3: return None
        h = state(a, kw).clone()
        v = RV[k]
        h[k, -1] = lenses.restart(h[k, -1], {x: W[f"rsg.v{v}.{x}"] for x in ("X", "Y", "z")})
        h[4 + k, -1] = (h[4 + k, -1].float() + M[f"v{v}"].cuda().float()).to(h.dtype)
        h[8 + k, -1] = (h[8 + k, -1].float() + RF[q["id"]][k]).to(h.dtype)
        return ((h, *a[1:]), kw) if a else (a, kw | {"hidden_states": h})
    hooks = [llm.layers[v - 24].register_forward_pre_hook(lambda m, a, kw, k=k: edit(m, a, kw, k), with_kwargs=True) for k, v in enumerate(RV)]
    with t.no_grad():
        top = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1].float().topk(10).indices.tolist()
    for h in hooks: h.remove()
    assert all(calls[k] == 3 for k in range(4)), calls
    for a, arm in enumerate(ARMS):
        for k, v in enumerate(RV): res[q["id"]][f"{arm}/{v}"] = top[4 * a + k]
print(f"{gray}pass 2: {len(rows)} questions in {time.time() - t0:.0f} s{endc}", flush=True)

os.makedirs("runs/e85", exist_ok=True)
json.dump(res, open("runs/e85/reads.json", "w"))
q0 = rows[0]
print(f"{cyan}{q0['id']} route {res[q0['id']]['route']}{endc}")
for key, top in res[q0["id"]].items():
    if key != "route": print(f"    {key:8s} {[tok.decode([i]) for i in top[:6]]}")
print("E85_DONE", flush=True)
