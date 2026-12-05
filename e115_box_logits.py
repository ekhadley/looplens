# E115, on a box: the scores behind submission_e112j's ten lines, for rules that re-rank a line's tokens (e115_rerank.py on Tav).
#   python e115_box_logits.py    -> runs/restart/e115_logits.safetensors, e115_logits_rows.json
# For every held-out row of data/e112f_tr.jsonl, eleven lines: the entry's nine restart lines, its gen line at 44 and the unedited model's own output. Per line the top K token ids and
# their log-probabilities (ids, lp: [rows, 11, K]), and the unedited model's log-probability of each restart and gen line's tokens (mlp: [rows, 10, K]).
# prior_mean and prior_sq ([11, vocabulary]) are each line's mean log-probability and mean squared log-probability per token over PRIOR training rows drawn at random.
# The read position is e101_box_restart.py's (a chat prompt's appended <|content_text|>, plain text's last token), as in every box readout.
import random

import huggingface_hub
import torch as t
from safetensors.torch import load_file, save_file

from mechtools import *

from box_utils import load_model

RESTART = [("rsa", 26), ("rsb", 27), ("rsa", 28), ("rsb", 29), ("rsw", 37), ("rsw", 38), ("rsa", 39), ("rsb", 40), ("rsa", 41)]
GEN, K, PRIOR, CT = 44, 100, 3000, "<|content_text|>"
model, llm, tok = load_model()
w = {k: v.cuda().float() for k, v in load_file(huggingface_hub.hf_hub_download("eekay/looplens-sup", "e112/e112j/lens.safetensors", token=os.environ["HF_TOKEN"])).items()}
nr = len(RESTART)

def address(v):
    """Visit 0-47 -> (layer, pass)."""
    return (v, 0) if v < 6 else (6 + (v - 6) % 12, (v - 6) // 12) if v < 42 else (v - 24, 0)

def run(ids, fns):
    """The model's log-probabilities at the last token [b, vocab] for ids [b, seq], with fns {visit u: f(output) -> output or None} applied to the output of visit u."""
    calls = defaultdict(int)
    def make(L):
        def hook(m, a, o):
            p = calls[L]
            calls[L] += 1
            for u, f in fns.items():
                if address(u) == (L, p): return f(o)
        return hook
    handles = [llm.layers[L].register_forward_hook(make(L)) for L in {address(u)[0] for u in fns}]
    logits = model(input_ids=ids.cuda(), use_cache=False, logits_to_keep=1).logits[:, -1]
    for h in handles: h.remove()
    return logits.float().log_softmax(-1)

def restart(k, b):
    """The hook that edits copy k of a batch of b prompts at its line's visit: h + rms(h) ((h / rms(h)) X Y + z) at the last token."""
    reader, visit = RESTART[k]
    X, Y, z = (w[f"{reader}.v{visit}.{n}"] for n in ("X", "Y", "z"))
    def fn(o):
        o = o.clone()
        x = o[k * b:(k + 1) * b, -1].float()
        s = x.pow(2).mean(-1, keepdim=True).sqrt()
        o[k * b:(k + 1) * b, -1] = (x + s * ((x / s) @ X @ Y + z)).to(o.dtype)
        return o
    return fn

def lines(ids):
    """Log-probabilities of the eleven lines for a batch of prompts of one length: [b, 11, vocab] (restart lines, gen, the unedited model)."""
    b = len(ids)
    edited = run(ids.repeat(nr, 1), {v - 1: restart(k, b) for k, (_, v) in enumerate(RESTART)}).view(nr, b, -1)
    state = {}
    plain = run(ids, {GEN - 1: lambda o: state.update(h=o[:, -1])})
    h = state["h"]
    x = h.float()
    A, B, bias, alpha = (w[f"gen.v{GEN}.{n}"] for n in ("A", "B", "b", "alpha"))
    gen = model.lm_head((alpha * llm.norm(h).float() + (x * x.pow(2).mean(-1, keepdim=True).rsqrt()) @ A.T @ B.T + bias).to(h.dtype)).float().log_softmax(-1)
    return t.cat([edited.transpose(0, 1), gen[:, None], plain[:, None]], 1)

def batches(items):
    """Batches of positions whose prompts have equal token counts: at most 8 prompts and 1,200 tokens."""
    groups = defaultdict(list)
    for k, ids in enumerate(items): groups[len(ids)].append(k)
    return [ks[i:i + max(1, min(8, 1200 // n))] for n, ks in groups.items() for i in range(0, len(ks), max(1, min(8, 1200 // n)))]

rows = [json.loads(l) for l in open("data/e112f_tr.jsonl")]
ids_of = lambda q: tok(q["model_input"] + CT * q["model_input"].endswith("<|message_model|>"), add_special_tokens=False)["input_ids"]
sel = [q for q in rows if q["split"] == "sel"]
prior = random.Random(0).sample([q for q in rows if q["split"] != "sel"], PRIOR)
out = {"ids": t.zeros(len(sel), 11, K, dtype=t.int32), "lp": t.zeros(len(sel), 11, K, dtype=t.float16), "mlp": t.zeros(len(sel), 10, K, dtype=t.float16)}
s1, s2 = 0, 0
with t.no_grad():
    items = [ids_of(q) for q in prior]
    for ks in pbar(batches(items), desc="prior"):
        lp = lines(t.tensor([items[k] for k in ks]))
        s1 += lp.sum(0)
        s2 += lp.pow(2).sum(0)
    items = [ids_of(q) for q in sel]
    for ks in pbar(batches(items), desc="held-out rows"):
        lp = lines(t.tensor([items[k] for k in ks]))
        top = lp.topk(K, -1)
        out["ids"][ks], out["lp"][ks] = top.indices.int().cpu(), top.values.half().cpu()
        out["mlp"][ks] = lp[:, -1:].expand(-1, 10, -1).gather(-1, top.indices[:, :10]).half().cpu()
save_file(out | {"prior_mean": (s1 / PRIOR).cpu(), "prior_sq": (s2 / PRIOR).cpu()}, "runs/restart/e115_logits.safetensors")
json.dump([q["id"] for q in sel], open("runs/restart/e115_logits_rows.json", "w"))
print(f"{green}{len(sel)} rows, {PRIOR} prior rows{endc}", flush=True)
