#%%
from mechtools import *
import torch as t
from nnsight import CONFIG, TransformersModel

CONFIG.set_default_api_key(os.environ["NDIF_KEY"])
model = TransformersModel("thinkingmachines/inkling-2-mini", task="image-text-to-text")
llm = model.model.language_model
prompt = "Fact: The capital of France is"

with model.trace(prompt, remote=True):
    clean = model.output.logits[0, -1].save()

with model.trace(prompt, remote=True):
    h = llm.layers[18].output
    h[0, -1] = h[0, -1] * 0.0  # zero the active block leaving visit 42 at the last token; the coda runs on from there
    edited = model.output.logits[0, -1].save()

with model.trace(prompt, remote=True) as tracer:
    for _ in tracer.iter[2]:
        h = llm.layers[13].output  # layer 13 on pass 3 = visit 37
        h[0, -1] = h[0, -1] * 3.0
    edited37 = model.output.logits[0, -1].save()

tok = model.tokenizer
for name, x in [("clean", clean), ("edit v42", edited), ("edit v37", edited37)]:
    print(name, [tok.decode(i) for i in x.float().topk(5).indices.tolist()])
print("max abs diff v42:", (clean - edited).abs().max().item(), " v37:", (clean - edited37).abs().max().item())
