#%% E29: can an NDIF session choose the second pass's restart weights from the gate's answer in the first pass? Two arithmetic prompts ({e} = ) and two two-hop prompts.
# First trace: the gate at visit 44 (v3's weights). Second trace: if the gate says sum, no edit (stands in for the rs-a2 weights), else v3's rs edit at 37-40. The branch is
# a Python if on the server; if it works, each prompt comes back with its gate answer, the branch taken, and logits that match that branch.
import sys

import nnsight
import torch
from nnsight import CONFIG, TransformersModel

from mechtools import *

sys.path.insert(0, "looped-lens-challenge/submission_v3_rs")
import lenses

CONFIG.set_default_api_key(os.environ["NDIF_KEY"])
HF_TOKEN = os.environ["HF_TOKEN"]
nnsight.register(lenses)
model = TransformersModel("thinkingmachines/Inkling-2-Mini", task="image-text-to-text")
tok = model.tokenizer
cfg = model.config.text_config
prompts = ["(24 + 30) * 8 = ", "abs(696 - 997) * 16 = ", "The currency of the country where the Eiffel Tower is located is", "The capital of the country where the Colosseum is located is"]
RESTART = [37, 38, 39, 40]
gate_at = lenses.visit_address(cfg, 44)
edit_at = [lenses.visit_address(cfg, v - 1) for v in RESTART]
with model.session(remote=True):
    weights = lenses.fetch("eekay/looplens-sup", "v3-rs/lens.safetensors", token=HF_TOKEN)
    got = []
    for p in prompts:
        ids = tok(p, add_special_tokens=False, return_tensors="pt")["input_ids"]
        with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
            for _ in tracer.iter[gate_at[1]]:
                kind = lenses.gate(lenses.layers(model)[gate_at[0]].input[0, -1], {k: weights[f"gate.{k}"] for k in ("W", "c")})
        branch = "a2" if kind == 1 else "plain"
        copies = ids.repeat(len(RESTART), 1)
        with model.trace({"input_ids": copies, "attention_mask": torch.ones_like(copies)}) as tracer:
            if branch == "plain":
                for j, ((layer, run), v) in enumerate(zip(edit_at, RESTART)):
                    for _ in tracer.iter[run]:
                        out = lenses.layers(model)[layer].output
                        out[j, -1] = lenses.restart(out[j, -1], {k: weights[f"rs.v{v}.{k}"] for k in ("X", "Y", "z")})
            top = model.output.logits[:, -1].float().topk(5).indices.cpu()
        got.append((kind, branch, top))
    nnsight.save(got)

for p, (kind, branch, top) in zip(prompts, got):
    rows = [[tok.decode([i]) for i in r] for r in top.tolist()]
    same = all(r == rows[0] for r in rows)
    print(f"{p!r}: gate {kind}, branch {branch}; the four copies agree: {same} (expected {branch == 'a2'}); first copy {rows[0]}, last {rows[-1]}")
