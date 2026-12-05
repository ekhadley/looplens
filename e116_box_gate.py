# E116, on a box: a linear detector of two-step fact sentences on the state entering visit 44 at the read position, for choosing submission_e116g's lineup per prompt.
#   python e116_box_gate.py    -> runs/restart/e116_gate.safetensors (W [2, hidden], c [2]: index 1 is "a two-step fact sentence"), runs/restart/e116_gate.json (rates)
# Positives: the plain-text two-hop rows of data/e112f_tr.jsonl (kind hop), each with and without its "Fact: " opening, so that the detector does not rest on that word.
# Negatives: rows of every other kind that do not open with "Fact:" (at most CAP training rows per kind). Trained on the training split, as box_sup.py's gate
# (logistic regression on rms-normalised states, Adam). Reported on the held-out split and on data/clean.jsonl: the share of prompts the detector marks, per kind,
# as written and with a "Fact: " opening removed.
import random

import torch as t
from safetensors.torch import save_file

from mechtools import *

from box_utils import load_model

VISIT, CT, CAP = 44, "<|content_text|>", 300
model, llm, tok = load_model()

def states(texts):
    """The state entering VISIT at the last token of each text (a chat prompt that stops at <|message_model|> gets <|content_text|> appended): [n, hidden], fp32, on the CPU."""
    ids = [tok(x + CT * x.endswith("<|message_model|>"), add_special_tokens=False)["input_ids"] for x in texts]
    groups, out = defaultdict(list), [None] * len(ids)
    for k, x in enumerate(ids): groups[len(x)].append(k)
    got = {}
    handle = llm.layers[VISIT - 1 - 24].register_forward_hook(lambda m, a, o: got.update(h=o[:, -1].float().cpu()))  # the output of visit 43 (layer 19) is the state entering 44
    with t.no_grad():
        for n, ks in pbar(sorted(groups.items()), desc="states"):
            for i in range(0, len(ks), 32):
                model(input_ids=t.tensor([ids[k] for k in ks[i:i + 32]]).cuda(), use_cache=False, logits_to_keep=1)
                for k, h in zip(ks[i:i + 32], got["h"]): out[k] = h
    handle.remove()
    return t.stack(out)

strip = lambda x: x[len("Fact: "):] if x.startswith("Fact: ") else x
rows = [json.loads(l) for l in open("data/e112f_tr.jsonl")]
plain = lambda q: "<|message" not in q["model_input"]
pos = [q for q in rows if q["e55kind"] == "hop" and plain(q)]
neg = [q for q in rows if q["e55kind"] != "hop" and not q["model_input"].startswith("Fact:")]
rng, per = random.Random(0), defaultdict(list)
for q in neg:
    if q["split"] != "sel": per[q["e55kind"]].append(q)
train = [(q["model_input"], 1) for q in pos if q["split"] != "sel"] + [(strip(q["model_input"]), 1) for q in pos if q["split"] != "sel"]
train += [(q["model_input"], 0) for qs in per.values() for q in rng.sample(qs, min(CAP, len(qs)))]
X, y = states([x for x, _ in train]).cuda(), t.tensor([l for _, l in train], device="cuda")
X = X * X.pow(2).mean(-1, keepdim=True).rsqrt()
t.manual_seed(0)
W, c = t.zeros(2, X.shape[1], device="cuda", requires_grad=True), t.zeros(2, device="cuda", requires_grad=True)
opt = t.optim.Adam([W, c], lr=1e-3)
weight = (1 / t.bincount(y, minlength=2).float()) * len(y) / 2
for epoch in range(5):
    for idx in t.randperm(len(y), device="cuda").split(256):
        loss = t.nn.functional.cross_entropy(X[idx] @ W.T + c, y[idx], weight=weight)
        opt.zero_grad(); loss.backward(); opt.step()
print(f"train: {len(y)} prompts, {int(y.sum())} positive, accuracy {((X @ W.T + c).argmax(-1) == y).float().mean():.4f}", flush=True)

def marked(texts):
    """The detector's margin for each text (positive: a two-step fact sentence)."""
    x = states(texts).cuda()
    s = (x * x.pow(2).mean(-1, keepdim=True).rsqrt()) @ W.T + c
    return (s[:, 1] - s[:, 0]).tolist()

sel = [q for q in rows if q["split"] == "sel"]
clean = [json.loads(l) for l in open("data/clean.jsonl")]
tests = [(f"sel:{q['e55kind']}" + ("" if plain(q) else " (chat)"), q["model_input"]) for q in sel] + [(f"clean:{q['family']}:{q['source']}", q["model_input"]) for q in clean]
tests += [(name + " without Fact:", strip(x)) for name, x in tests if x.startswith("Fact: ")]
margins = marked([x for _, x in tests])
by = defaultdict(list)
for (name, _), m in zip(tests, margins): by[name].append(m)
report = {name: {"n": len(ms), "marked": float(np.mean([m > 0 for m in ms])), "margin_median": float(np.median(ms)), "margin_min": float(min(ms)), "margin_max": float(max(ms))} for name, ms in sorted(by.items())}
for name, r in report.items(): print(f"{name:44s} n {r['n']:5d}  marked {r['marked']:.3f}  margin median {r['margin_median']:7.2f}  min {r['margin_min']:7.2f}  max {r['margin_max']:7.2f}", flush=True)
save_file({"W": W.detach().cpu().contiguous(), "c": c.detach().cpu().contiguous()}, "runs/restart/e116_gate.safetensors")
json.dump({"report": report, "margins": {name: ms for name, ms in by.items()}}, open("runs/restart/e116_gate.json", "w"))
print(f"{green}saved{endc}", flush=True)
