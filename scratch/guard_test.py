#%% Does a try/except around one question's trace work inside a remote nnsight session? The second prompt's read raises on NDIF (index 3 of 3 tokens).
#   set -a; . ~/.env; set +a; NDIF_API_KEY=$NDIF_KEY NDIF_HOST=https://api.ndif.us looped-lens-challenge/.venv/bin/python scratch/guard_test.py
import nnsight
import torch
from nnsight import TransformersModel

model = TransformersModel("thinkingmachines/Inkling-2-Mini", task="image-text-to-text")
prompts = [torch.tensor([[1000, 2000, 3000, 4000]]), torch.tensor([[1000, 2000, 3000]]), torch.tensor([[1000, 2000, 3000, 4000, 5000]])]

out = []
with model.session(remote=True):
    for ids in prompts:
        try:
            with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                h = model.model.language_model.layers[20].input[0, 3]
                top = h.float().topk(3).indices.cpu()
            out.append(top)
        except Exception as error:
            out.append(f"{type(error).__name__}: {error}"[:300])
    nnsight.save(out)

print(out)
assert isinstance(out[1], str) and not isinstance(out[0], str) and not isinstance(out[2], str), "the guard did not isolate the failing prompt"
print("guard works: the failing prompt came back as an error string, the others as readouts")
