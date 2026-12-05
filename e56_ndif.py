#%% E56: rs-gen's restart lines 37-40 on one family, on NDIF, with the controls. One request per family; per question one trace of the prompt (the states entering 37-40 at the read position)
#   and traces of copies, one copy per (arm, visit). Arms: rsg (v10's lines), zero (no edit: the model's own output), swap (the donor's state put in), swap_rsg (the donor's state, then the edit),
#   ddelta (the edit computed on the donor's state, added to the host's), zonly (the edit's fixed part alone: h + rms(h) z). The donor is another question of the family (donors() below).
#   python e56_ndif.py <data file> <family> [n]    -> runs/e56/<family>_tops.json: {id: {"donor": id, "arm/visit": [top 10 ids]}}
import os
import sys
import json

import torch
import nnsight
from nnsight import CONFIG, TransformersModel

from mechtools import *

sys.path.insert(0, "looped-lens-challenge/submission_v10")
import lenses

CONFIG.set_default_api_key(os.environ["NDIF_KEY"])
HF_TOKEN = os.environ["HF_TOKEN"]
WEIGHTS = ("eekay/looplens-sup", "v9/lens.safetensors")  # v10's file
VISITS = [37, 38, 39, 40]
ARMS = ["rsg", "swap", "swap_rsg", "ddelta", "zonly"]
COPIES = [("zero", None)] + [(a, v) for v in VISITS for a in ARMS]
COPY_TOKENS = 2048
path, fam = sys.argv[1], sys.argv[2]
rows = [q for q in map(json.loads, open(path)) if q["family"] == fam][: int(sys.argv[3]) if len(sys.argv) > 3 else None]

nnsight.register(lenses)
model = TransformersModel("thinkingmachines/Inkling-2-Mini", task="image-text-to-text")
tok = model.tokenizer
REPLY, TEXT, END, USER = (tok.convert_tokens_to_ids(x) for x in ("<|message_model|>", "<|content_text|>", "<|end_message|>", "<|message_user|>"))
OPENERS = set(tok.convert_tokens_to_ids(["<|message_system|>", "<|message_user|>", "<|message_model|>", "<|message_tool|>"]))
edit_address = {v: lenses.visit_address(model.config.text_config, v - 1) for v in VISITS}  # the output of visit v - 1 is the state entering v

def read_ids(ids):
    """v10's read position (submission_v10/main.py read_ids, NOTURN_APPEND on): the ids to run, whose last token is read."""
    if ids[-1] == REPLY:
        return ids + [TEXT]
    if ids[-2:] == [REPLY, TEXT]:
        return ids
    if ids[-1] == END and [i for i in ids if i in OPENERS][-1:] == [USER]:
        return ids + [REPLY, TEXT]
    piece = lambda i: tok.decode([ids[i]])
    j = len(ids) - 1
    if not piece(j)[:1].isalnum():
        return ids
    while j > 0 and not piece(j)[:1].isspace() and piece(j - 1)[-1:].isalnum():
        j -= 1
    if j == 0 or not (piece(j)[:1].isspace() or piece(j - 1)[-1:].isspace()):
        return ids
    return ids[: j + 1]

def donors(rows):
    """Per question the index of its donor: for rba the mirror story (-ab and -ba swap who does what, so the donor's gold is the host's other role), else the next question
    (cyclically) whose gold differs from the host's gold and answer and is not among the host's options."""
    ids = [q["id"] for q in rows]
    out = []
    for k, q in enumerate(rows):
        mirror = q["id"][:-2] + {"ab": "ba", "ba": "ab"}.get(q["id"][-2:], "xx")
        if mirror in ids and rows[ids.index(mirror)]["intermediate"] != q["intermediate"]:
            out.append(ids.index(mirror))
            continue
        bad = {str(x).lower() for x in [q["intermediate"], q.get("answer")] + q["options"]}
        out.append(next(j % len(rows) for j in range(k + 1, k + len(rows)) if str(rows[j % len(rows)]["intermediate"]).lower() not in bad))
    return out

inputs = [torch.tensor([read_ids(tok(q["model_input"], add_special_tokens=False)["input_ids"])]) for q in rows]
donor = donors(rows)
print(f"{gray}{fam}: {len(rows)} questions, lengths {min(x.shape[1] for x in inputs)} to {max(x.shape[1] for x in inputs)}, {len(COPIES)} copies each{endc}")

with model.session(remote=True):
    weights = lenses.fetch(*WEIGHTS, token=HF_TOKEN)
    states = []
    for ids in inputs:  # the states entering 37-40 at the read position, for use as a donor
        with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}, logits_to_keep=1) as tracer:
            s = {}
            for v in VISITS:
                layer, run = edit_address[v]
                for _ in tracer.iter[run]:
                    s[v] = lenses.layers(model)[layer].output[0, -1].clone()
        states.append(s)
    best = []
    for k, ids in enumerate(inputs):
        d = states[donor[k]]
        step, tops = max(1, COPY_TOKENS // ids.shape[1]), []
        for c0 in range(0, len(COPIES), step):
            chunk = COPIES[c0 : c0 + step]
            copies = ids.repeat(len(chunk), 1)
            with model.trace({"input_ids": copies, "attention_mask": torch.ones_like(copies)}, logits_to_keep=1) as tracer:
                for v in VISITS:
                    js = [(j, a) for j, (a, vv) in enumerate(chunk) if vv == v]
                    if not js:
                        continue
                    layer, run = edit_address[v]
                    w = {x: weights[f"rsg.v{v}.{x}"] for x in ("X", "Y", "z")}
                    for _ in tracer.iter[run]:
                        out = lenses.layers(model)[layer].output
                        dv = d[v].to(out.device)
                        for j, a in js:
                            h = out[j, -1]
                            if a == "rsg":
                                out[j, -1] = lenses.restart(h, w)
                            elif a == "swap":
                                out[j, -1] = dv
                            elif a == "swap_rsg":
                                out[j, -1] = lenses.restart(dv, w)
                            elif a == "ddelta":
                                out[j, -1] = (h.float() + lenses.restart(dv, w).float() - dv.float()).to(h.dtype)
                            elif a == "zonly":
                                hf = h.float()
                                out[j, -1] = (hf + hf.pow(2).mean().sqrt() * w["z"].to(hf.device).float()).to(h.dtype)
                tops.append(model.output.logits[:, -1].float().topk(10).indices.cpu())
        best.append(torch.cat(tops))
    nnsight.save(best)

res = {q["id"]: {"donor": rows[donor[k]]["id"], **{f"{a}/{v}": best[k][j].tolist() for j, (a, v) in enumerate(COPIES)}} for k, q in enumerate(rows)}
os.makedirs("runs/e56", exist_ok=True)
json.dump(res, open(f"runs/e56/{fam}_tops{'_test' if len(sys.argv) > 3 else ''}.json", "w"))
q0 = rows[0]
print(f"{cyan}{q0['id']} gold {q0['intermediate']!r}, donor {res[q0['id']]['donor']}{endc}")
for key, top in list(res[q0["id"]].items())[1:]:
    print(f"    {key:12s} {[tok.decode([i]) for i in top[:6]]}")
print(f"{green}wrote runs/e56/{fam}_tops.json{endc}")
