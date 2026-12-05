#%% E82, NDIF half: is rs-gen's restart edit a fixed vector? Per question, copies of the prompt with the state entering visit v at the read position edited by: rsg (the trained edit),
#   mean (h + m_v, where m_v is the mean of the trained edit over 450 questions of data/clean.jsonl, the same for every prompt), half (h + 0.5 m_v), mean_n (h + m_v scaled by rms(h) over the mean rms(h) of those questions).
#   python scratch/synth_meanvec_ndif.py <data file> <family>    -> runs/e82/<family>_tops.json: {id: {"arm/visit": [top 10 ids]}}
import os, sys, json, random
import torch
import nnsight
from nnsight import CONFIG, TransformersModel
from mechtools import *

sys.path.insert(0, "looped-lens-challenge/submission_v10")
import lenses

CONFIG.set_default_api_key(os.environ["NDIF_KEY"])
HF_TOKEN = os.environ["HF_TOKEN"]
VISITS = [37, 38, 39, 40]
ARMS = ["rsg", "mean", "half", "mean_n"]
COPIES = [(a, v) for v in VISITS for a in ARMS]
COPY_TOKENS = 2048
path, fam = sys.argv[1], sys.argv[2]
rows = [q for q in map(json.loads, open(path)) if q["family"] == fam]

#%% the fixed vectors, from stored states of clean.jsonl (150 each of two-hop, typo and chat readout questions; the last token)
W = lenses.fetch("eekay/looplens-sup", "v9/lens.safetensors", token=HF_TOKEN)
crows = [json.loads(l) for l in open("data/clean.jsonl")]
random.Random(0).shuffle(crows)
fams = {"multihop": [], "typo": [], "readout": []}
for r in crows:
    if r["family"] in fams and len(fams[r["family"]]) < 150: fams[r["family"]].append(r["id"])
H = torch.stack([torch.load(f"acts/local/{i}.pt")[:, -1].float() for ids in fams.values() for i in ids])  # [450, 48, 2304]
MEAN, RMS = {}, {}
for v in VISITS:
    w = {x: W[f"rsg.v{v}.{x}"] for x in ("X", "Y", "z")}
    D = torch.stack([lenses.restart(h, w).float() - h for h in H[:, v]])
    MEAN[v], RMS[v] = D.mean(0), H[:, v].pow(2).mean(-1).sqrt().mean().item()
    print(f"{gray}visit {v}: |mean edit| {MEAN[v].norm():.0f}, mean rms(h) {RMS[v]:.3f}, share of the edit's squared norm in its mean {(MEAN[v].norm() ** 2 / D.pow(2).sum(-1).mean()):.3f}{endc}")

#%% NDIF
nnsight.register(lenses)
model = TransformersModel("thinkingmachines/Inkling-2-Mini", task="image-text-to-text")
tok = model.tokenizer
REPLY, TEXT, END, USER = (tok.convert_tokens_to_ids(x) for x in ("<|message_model|>", "<|content_text|>", "<|end_message|>", "<|message_user|>"))
OPENERS = set(tok.convert_tokens_to_ids(["<|message_system|>", "<|message_user|>", "<|message_model|>", "<|message_tool|>"]))
edit_address = {v: lenses.visit_address(model.config.text_config, v - 1) for v in VISITS}

def read_ids(ids):
    """v10's read position (as e56_ndif.py)."""
    if ids[-1] == REPLY: return ids + [TEXT]
    if ids[-2:] == [REPLY, TEXT]: return ids
    if ids[-1] == END and [i for i in ids if i in OPENERS][-1:] == [USER]: return ids + [REPLY, TEXT]
    piece = lambda i: tok.decode([ids[i]])
    j = len(ids) - 1
    if not piece(j)[:1].isalnum(): return ids
    while j > 0 and not piece(j)[:1].isspace() and piece(j - 1)[-1:].isalnum(): j -= 1
    if j == 0 or not (piece(j)[:1].isspace() or piece(j - 1)[-1:].isspace()): return ids
    return ids[: j + 1]

inputs = [torch.tensor([read_ids(tok(q["model_input"], add_special_tokens=False)["input_ids"])]) for q in rows]
print(f"{gray}{fam}: {len(rows)} questions, lengths {min(x.shape[1] for x in inputs)} to {max(x.shape[1] for x in inputs)}, {len(COPIES)} copies each{endc}")

with model.session(remote=True):
    weights = lenses.fetch("eekay/looplens-sup", "v9/lens.safetensors", token=HF_TOKEN)
    best = []
    for ids in inputs:
        step, tops = max(1, COPY_TOKENS // ids.shape[1]), []
        for c0 in range(0, len(COPIES), step):
            chunk = COPIES[c0 : c0 + step]
            copies = ids.repeat(len(chunk), 1)
            with model.trace({"input_ids": copies, "attention_mask": torch.ones_like(copies)}, logits_to_keep=1) as tracer:
                for v in VISITS:
                    js = [(j, a) for j, (a, vv) in enumerate(chunk) if vv == v]
                    if not js: continue
                    layer, run = edit_address[v]
                    w = {x: weights[f"rsg.v{v}.{x}"] for x in ("X", "Y", "z")}
                    for _ in tracer.iter[run]:
                        out = lenses.layers(model)[layer].output
                        m = MEAN[v].to(out.device)
                        for j, a in js:
                            h = out[j, -1]
                            hf = h.float()
                            if a == "rsg": out[j, -1] = lenses.restart(h, w)
                            elif a == "mean": out[j, -1] = (hf + m).to(h.dtype)
                            elif a == "half": out[j, -1] = (hf + 0.5 * m).to(h.dtype)
                            elif a == "mean_n": out[j, -1] = (hf + m * (hf.pow(2).mean().sqrt() / RMS[v])).to(h.dtype)
                tops.append(model.output.logits[:, -1].float().topk(10).indices.cpu())
        best.append(torch.cat(tops))
    nnsight.save(best)

res = {q["id"]: {f"{a}/{v}": best[k][j].tolist() for j, (a, v) in enumerate(COPIES)} for k, q in enumerate(rows)}
os.makedirs("runs/e82", exist_ok=True)
json.dump(res, open(f"runs/e82/{fam}_tops.json", "w"))
q0 = rows[0]
print(f"{cyan}{q0['id']} gold {q0['intermediate']!r}{endc}")
for key, top in res[q0["id"]].items(): print(f"    {key:12s} {[tok.decode([i]) for i in top[:6]]}")
print(f"{green}wrote runs/e82/{fam}_tops.json{endc}")
