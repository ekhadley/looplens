import sys

import torch as t
from safetensors.torch import save_file

from mechtools import *

from box_utils import load_model

# E22, box side: python space_c_box.py acts <set> ... for data/<set>.jsonl (made on Tav by space_c.py) writes acts/<set>/<id>.pt, the active block entering all 48 visits
# at every token [48, seq, d] in bf16, as acts/local holds them, and runs/sup/<set>_states.safetensors in box_sup.py's format (states, qstates, cstates at the last token, the last
# "?" and the last token again, since every prompt here is plain text). Prompts of one length run in one batch, so nothing is padded.

BATCH = 16
model, llm, tok = load_model()

def entering_states(ids):
    """The active block entering each of the 48 visits for ids [b, seq], at every position: [b, 48, seq, d]."""
    got = []
    hooks = [layer.register_forward_pre_hook(lambda m, a, kw: got.append((a[0] if a else kw["hidden_states"]).clone()), with_kwargs=True) for layer in llm.layers]
    with t.no_grad():
        llm(input_ids=ids.cuda(), use_cache=False)
    for h in hooks: h.remove()
    assert len(got) == 48, len(got)
    return t.stack(got, 1)

for name in sys.argv[2:]:
    rows = [json.loads(l) for l in open(f"data/{name}.jsonl")]
    assert not any(q["model_input"].endswith("<|message_model|>") for q in rows), "chat prompts are for box_sup.py states"
    enc = [tok(q["model_input"], add_special_tokens=False)["input_ids"] for q in rows]
    assert all(len(ids) - 1 == q["read_position"] for ids, q in zip(enc, rows))
    has_q = {j for ids in enc for j in set(ids) if "?" in tok.decode([j])}
    qpos = [max((k for k, j in enumerate(ids) if j in has_q), default=len(ids) - 1) for ids in enc]
    by_len = defaultdict(list)
    for k, ids in enumerate(enc): by_len[len(ids)].append(k)
    os.makedirs(f"acts/{name}", exist_ok=True)
    last = t.zeros(len(rows), 48, 3, llm.config.hidden_size, dtype=t.bfloat16)
    for ks in pbar([ks[i:i + BATCH] for ks in by_len.values() for i in range(0, len(ks), BATCH)], desc=f"acts {name}"):
        H = entering_states(t.tensor([enc[k] for k in ks])).cpu()
        for b, k in enumerate(ks):
            t.save(H[b].clone(), f"acts/{name}/{rows[k]['id']}.pt")
            last[k] = H[b][:, [len(enc[k]) - 1, qpos[k], len(enc[k]) - 1]]
    save_file({key: last[:, :, i].contiguous() for i, key in enumerate(["states", "qstates", "cstates"])}, f"runs/sup/{name}_states.safetensors", metadata={"ids": json.dumps([q["id"] for q in rows])})
    print(f"{green}{name}: {len(rows)} questions, states {tuple(last.shape)} saved{endc}", flush=True)
