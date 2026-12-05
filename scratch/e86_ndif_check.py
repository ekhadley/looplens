#%% E86: do the box's states (acts/e84) match NDIF's for the same prompt? Three questions, cosine per visit at the last two tokens.
import json

from safetensors import safe_open

from mechtools import *

from utils import harvest

rows = {q["id"]: q for q in map(json.loads, open("data/e84.jsonl"))}
for i, fam in (("g-user-002", "g-user"), ("g-lang-002", "g-lang"), ("g-held-001", "g-held")):
    text = rows[i]["model_input"] + "<|content_text|>" * rows[i]["model_input"].endswith("<|message_model|>")
    a = harvest(text).float()
    with safe_open(f"acts/e84/{fam}.safetensors", "pt") as f: b = f.get_tensor(i).float()
    assert a.shape == b.shape, (a.shape, b.shape)
    cos = t.cosine_similarity(a, b, dim=-1)  # [48, tokens]
    print(i, tuple(a.shape), f"median cosine {cos.median():.4f}, min over visits at the last two tokens {cos[:, -2:].min():.4f}, share above 0.99 {(cos > 0.99).float().mean():.3f}")
