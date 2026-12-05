import json
import sys
from collections import defaultdict

import torch as t
from huggingface_hub import HfApi
from safetensors.torch import save_file

from mechtools import *

from box_utils import load_model

# E86, box side: the active block entering each of the 48 visits at every token, for the visible questions of data/e84.jsonl and for data/um.jsonl and data/umgen.jsonl.
#   python e86_box.py    -> acts/e84/<family>.safetensors ({question id: [48, tokens, 2304] bf16}, utils.harvest's numbering), uploaded to eekay/looplens-acts under e84/
# A chat prompt that ends in <|message_model|> gets <|content_text|> appended (the entries' read position), so its last two tokens are the two read positions.
# Batches hold prompts of one token length, so nothing is padded. data/frozen/ is not read.
CT, BATCH = "<|content_text|>", 16
model, llm, tok = load_model()

def entering_states(ids: t.Tensor) -> t.Tensor:
    """The active block entering each visit, [batch, 48, seq, d] (box_sup.entering_states at every position: layer.input[0], as utils.harvest reads on NDIF)."""
    got = []
    hooks = [layer.register_forward_pre_hook(lambda m, a, kw: got.append((a[0] if a else kw["hidden_states"]).clone()), with_kwargs=True) for layer in llm.layers]
    with t.no_grad(): llm(input_ids=ids.cuda(), use_cache=False)
    for h in hooks: h.remove()
    assert len(got) == 48, len(got)
    return t.stack(got, 1).cpu()

rows = [json.loads(l) for f in ("data/e84.jsonl", "data/um.jsonl", "data/umgen.jsonl") for l in open(f)]
fams = defaultdict(list)
for q in rows: fams[q["family"]].append(q)
os.makedirs("acts/e84", exist_ok=True)
for fam, qs in fams.items():
    by_len, out = defaultdict(list), {}
    for q in qs: by_len[len(tok(q["model_input"] + CT * q["model_input"].endswith("<|message_model|>"), add_special_tokens=False)["input_ids"])].append(q)
    for part in pbar([v[i:i + BATCH] for v in by_len.values() for i in range(0, len(v), BATCH)], desc=fam):
        ids = t.tensor([tok(q["model_input"] + CT * q["model_input"].endswith("<|message_model|>"), add_special_tokens=False)["input_ids"] for q in part])
        for q, s in zip(part, entering_states(ids)): out[q["id"]] = s.clone()
    save_file(out, f"acts/e84/{fam}.safetensors")
    print(fam, len(out), flush=True)
HfApi().upload_folder(folder_path="acts/e84", repo_id="eekay/looplens-acts", repo_type="dataset", path_in_repo="e84")
print("E86_BOX_DONE", flush=True)
