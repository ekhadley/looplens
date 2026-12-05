import sys

import torch as t
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoTokenizer
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopRMSNorm

from mechtools import *

# E62, box side: python e62_box_gate.py <set> ...: what submission_v10's gate says of each question of runs/sup/<set>_states.safetensors (the index of the largest of
# W rms(h) + c on the state entering visit 44 at the read position; 1 is a two-step sum), and the top 10 tokens of its a2 lens at visits 42-47, which the sum route reads.
# Weights eekay/looplens-sup v9/lens.safetensors. -> runs/sup/<set>_a2gate.json {id: {"kind": gate index, "a2": {visit: top 10}}}
w = {k: v.cuda().float() for k, v in load_file(hf_hub_download("eekay/looplens-sup", "v9/lens.safetensors")).items() if k.startswith(("gate.", "a2."))}
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
with safe_open(hf_hub_download("thinkingmachines/Inkling-2-Mini", "model-00001-of-00001.safetensors"), "pt", device="cuda") as f:
    U = f.get_tensor("model.llm.unembed.weight")[:200058].to(t.bfloat16)
    norm = Inkling2LoopRMSNorm(U.shape[1]).cuda()
    norm.weight.data = f.get_tensor("model.llm.norm.weight").to(t.bfloat16)
visits = [v for v in range(42, 48) if f"a2.v{v}.A" in w]
print(f"a2 visits in the file: {visits}", flush=True)
for s in sys.argv[1:]:
    with safe_open(f"runs/sup/{s}_states.safetensors", "pt") as f:
        ids, X = json.loads(f.metadata()["ids"]), f.get_tensor("cstates").cuda().float()
    rms = lambda H: H * H.pow(2).mean(-1, keepdim=True).rsqrt()
    kind = (rms(X[:, 44]) @ w["gate.W"].T + w["gate.c"]).argmax(-1).tolist()
    out = {i: {"kind": k, "a2": {}} for i, k in zip(ids, kind)}
    with t.no_grad():
        for v in visits:
            H = X[:, v]
            x = w[f"a2.v{v}.alpha"] * norm(H.bfloat16()).float() + (rms(H) @ w[f"a2.v{v}.A"].T) @ w[f"a2.v{v}.B"].T + w[f"a2.v{v}.b"]
            for i, row in zip(ids, (x.bfloat16() @ U.T).float().topk(10).indices.tolist()): out[i]["a2"][v] = [tok.decode([j]) for j in row]
    json.dump(out, open(f"runs/sup/{s}_a2gate.json", "w"), ensure_ascii=False)
    print(f"{s}: {len(ids)} questions, gate kinds {dict(Counter(kind))}", flush=True)
