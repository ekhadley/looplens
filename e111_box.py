import random
import sys

import torch as t
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from mechtools import *

from box_utils import load_model

# E111: the plain lenses on E107's held-out rows, scored as E107 scored its restart readers, so that a lens's gold-vote rate at visit v sits beside a restart reader edited at v.
# The rows: data/e107_tr.jsonl's sel rows, at most 120 per kind (e55kind), drawn as e101_box_restart.py draws them (random.Random(kind).sample). The read position is v5's (a chat prompt
# that stops at <|message_model|> gets <|content_text|> appended; plain text's last token). The state at visit v is the output of visit v - 1, the state a restart edit at v changes.
# Lenses: logit lm_head(norm(h)); jlens lm_head(norm(J_v h)) with J_v jlens-final-fw160's J_mean source v (source v is the output of visit v - 1); gen = sup-logit-tr21522-r256oa and
# supj = sup-jlens-tr3271-r256o: lm_head(alpha base + B A rms(h) + b), their visit-v weights (trained on acts/local's numbering, where the state entering 18 and 30 is the prelude output,
# so at 18 and 30 they read another state than they were trained on). "model" is the model's own final logits, E107's no-edit rate.
# Vote (E107's): the first of the top 10 tokens that is a token of any option votes for the first option holding it; the row passes when that option is the gold.
#   python e111_box.py    -> runs/e111/votes.safetensors {lens: [rows, 48] bool, visit 0 unused; model: [rows]}, runs/e111/rows.json (ids and kinds), runs/e111/rates.json

OUT = "runs/e111"
os.makedirs(OUT, exist_ok=True)
CT = "<|content_text|>"
model, llm, tok = load_model()
U, norm = model.lm_head, llm.norm

def address(v):
    """Visit 0-47 -> (layer, pass)."""
    return (v, 0) if v < 6 else (6 + (v - 6) % 12, (v - 6) // 12) if v < 42 else (v - 24, 0)

items = [q for q in map(json.loads, open("data/e107_tr.jsonl"))]
targets = json.load(open("data/e107_targets.json"))
KINDS = sorted({q["e55kind"] for q in items})
sel = []
for kd in KINDS:
    pool = [k for k, q in enumerate(items) if q["split"] == "sel" and q["e55kind"] == kd]
    sel += random.Random(kd).sample(pool, min(120, len(pool)))
rows = [items[k] for k in sel]
ids = [tok(q["model_input"] + CT * q["model_input"].endswith("<|message_model|>"), add_special_tokens=False)["input_ids"] for q in rows]
print(f"{len(rows)} rows in {len(KINDS)} kinds", flush=True)

with safe_open(hf_hub_download("eekay/looplens-jlens", "jlens-final-fw160/jlens.safetensors"), "pt") as f:
    J = t.stack([f.get_slice("J_mean")[v] for v in range(48)]).cuda().float()  # [visit, final, state]
SUP = {n: {k: v.cuda().float() for k, v in load_file(hf_hub_download("eekay/looplens-sup", f"{n}/all_visits.safetensors")).items()} for n in ["sup-logit-tr21522-r256oa", "sup-jlens-tr3271-r256o"]}

def readouts(H):
    """H [b, 48, d] float (visit 0 unused) -> {lens: [b, 48, 10] top-10 token ids}."""
    rms = H * H.pow(2).mean(-1, keepdim=True).rsqrt()
    nH = norm(H.bfloat16()).float()
    nJ = norm(t.einsum("vij,bvj->bvi", J, H).bfloat16()).float()
    pre = {"logit": nH, "jlens": nJ}
    for name, base, P in [("gen", nH, SUP["sup-logit-tr21522-r256oa"]), ("supj", nJ, SUP["sup-jlens-tr3271-r256o"])]:
        pre[name] = P["alpha"][:, None] * base + t.einsum("vdr,bvr->bvd", P["B"], t.einsum("vre,bve->bvr", P["A"], rms)) + P["b"]
    return {k: U(x.bfloat16()).float().topk(10).indices for k, x in pre.items()}

def votes(top, q):
    """top [..., 10] token ids -> [...] whether the first option token among them belongs first to the gold option."""
    T = targets[q["id"]]
    opt_of = {}
    for i, o in enumerate(T["options"]):
        for tk in o: opt_of.setdefault(tk, i)
    flat = top.reshape(-1, 10).tolist()
    out = []
    for r in flat:
        v = next((opt_of[tk] for tk in r if tk in opt_of), -1)
        out.append(v == T["gold_index"])
    return t.tensor(out).reshape(top.shape[:-1])

groups = defaultdict(list)
for k, x in enumerate(ids): groups[len(x)].append(k)
batches = [ks[i:i + 16] for ks in groups.values() for i in range(0, len(ks), 16)]
V = {n: t.zeros(len(rows), 48, dtype=t.bool) for n in ["logit", "jlens", "gen", "supj"]}
V["model"] = t.zeros(len(rows), dtype=t.bool)
for bi, ks in enumerate(batches):
    cap, calls = {}, defaultdict(int)
    def make(L):
        def hook(m, a, o):
            p = calls[L]
            calls[L] += 1
            cap[(L, p)] = o[:, -1].float()
        return hook
    hs = [llm.layers[L].register_forward_hook(make(L)) for L in range(24)]
    with t.no_grad():
        logits = model(input_ids=t.tensor([ids[k] for k in ks]).cuda(), use_cache=False, logits_to_keep=1).logits[:, -1]
        for h in hs: h.remove()
        assert len(cap) == 48, len(cap)
        H = t.stack([t.zeros_like(cap[(0, 0)])] + [cap[address(v - 1)] for v in range(1, 48)], 1)  # [b, 48, d]: visit v holds the output of visit v - 1
        tops = readouts(H)
        mtop = logits.float().topk(10).indices
    for j, k in enumerate(ks):
        for n, tp in tops.items(): V[n][k] = votes(tp[j].cpu(), rows[k])
        V["model"][k] = votes(mtop[j].cpu(), rows[k])
    if bi % 20 == 0: print(f"batch {bi + 1}/{len(batches)}", flush=True)

save_file({k: v.contiguous() for k, v in V.items()}, f"{OUT}/votes.safetensors")
json.dump([{"id": q["id"], "kind": q["e55kind"]} for q in rows], open(f"{OUT}/rows.json", "w"))
kind = np.array([q["e55kind"] for q in rows])
rates = {n: {kd: (V[n][t.tensor(kind == kd)].float().mean(0).tolist()) for kd in KINDS} for n in V}
json.dump(rates, open(f"{OUT}/rates.json", "w"))
for kd in KINDS:
    print(f"{kd:14s} model {rates['model'][kd]:.2f} | " + " | ".join(f"{n} " + " ".join(f"{rates[n][kd][v]:.2f}" for v in (6, 17, 29, 38, 44, 47)) for n in ["logit", "jlens", "gen", "supj"]), flush=True)
print("E111_DONE", flush=True)
