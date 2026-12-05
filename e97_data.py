#%% E97: training prompts for the future lens. python e97_data.py -> data/e97_prompts.jsonl, data/e97_eval.jsonl
# Training prompts: chat and plain rows of our training sets (none from an eval set) and FineWeb prefixes. Each row: id, src, model_input, chat (ends <|message_model|>), split (train or held, 10% held by prompt text).
# Eval rows: every row of v11m's harness runs (runs/*_v11m/rows.jsonl, without the smoke and timing runs), the questions the lineup recount uses.
# Overlap check: no training prompt's model_input or user text equals one of any eval set's (the sets in EVAL, every row of the runs above, data/e92.jsonl split test).
import glob
import random
import re

from datasets import load_dataset
from transformers import AutoTokenizer

from mechtools import *

R = random.Random(0)
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
rows = lambda f: [json.loads(l) for l in open(f)]
is_chat = lambda q: q["model_input"].endswith("<|message_model|>")
RUNS = [d for d in sorted(glob.glob("runs/*_v11m")) if "smoke" not in d and "time" not in d]

def pick(qs, n, chat):
    qs = [q for q in qs if is_chat(q) == chat]
    assert len(qs) >= n, (len(qs), n)
    return R.sample(qs, n)

v2 = [q for f in ("v2a", "v2b", "v2c") for q in rows(f"data/{f}.jsonl") if q["split"] == "train"]
e92 = [q for q in rows("data/e92.jsonl") if q["split"] in ("train", "val")]
e55a = [q for q in rows("data/e55tr.jsonl") if q["family"] == "arith2"]
PLAN = [  # (source, rows, n chat, n plain)
    ("v2", v2, 1200, 300),
    ("train", rows("data/train.jsonl"), 400, 400),
    ("e87tr", rows("data/e87tr.jsonl"), 800, 300),
    ("e92", e92, 1000, 700),
    ("e62tr", rows("data/e62tr.jsonl"), 200, 200),
    ("v2h", rows("data/v2h.jsonl"), 0, 400),
    ("e55arith2", e55a, 0, 200),
]
out = []
for src, qs, nc, np_ in PLAN:
    for q in pick(qs, nc, True) + pick(qs, np_, False):
        out.append({"id": f"e97-{src}-{q['id']}", "src": src, "model_input": q["model_input"], "prompt": q.get("prompt", q["model_input"]), "chat": is_chat(q)})

# FineWeb prefixes: documents 0 to 599 of sample-10BT, cut after a random 24 to 96 tokens at the end of a word
docs = []
for doc in load_dataset("HuggingFaceFW/fineweb", "sample-10BT", split="train", streaming=True):
    ids = tok(doc["text"], add_special_tokens=False)["input_ids"]
    if len(ids) < 128: continue
    n = R.randint(24, 96)
    while n < 120 and not tok.decode(ids[n:n + 1]).startswith(" "): n += 1
    text = tok.decode(ids[:n])
    docs.append({"id": f"e97-fw-{len(docs):04d}", "src": "fw", "model_input": text, "prompt": text, "chat": False})
    if len(docs) == 600: break
out += docs

# overlap with eval prompts
EVAL = ["clean", "cand", "cand2", "broad", "shift", "e84", "um", "umgen", "e62_chain", "e62_abc", "arith2", "arith2b", "arith2eq"]
ev = [q for f in EVAL for q in rows(f"data/{f}.jsonl")] + [q for q in rows("data/e92.jsonl") if q["split"] == "test"] + [q for d in RUNS for q in rows(f"{d}/rows.jsonl")]
ev_inputs, ev_prompts = {q["model_input"] for q in ev}, {q.get("prompt", "").strip() for q in ev}
clash = [q["id"] for q in out if q["model_input"] in ev_inputs or q["prompt"].strip() in ev_prompts]
print(f"{len(clash)} training prompts equal an eval prompt: {clash[:10]}")
out = [q for q in out if q["id"] not in set(clash)]
assert len({q["id"] for q in out}) == len(out)

# held out: 10% of prompt texts (a chat and a plain render of one question share the text)
texts = sorted({q["prompt"] for q in out})
held = set(R.sample(texts, len(texts) // 10))
for q in out: q["split"] = "held" if q["prompt"] in held else "train"
with open("data/e97_prompts.jsonl", "w") as f:
    for q in out: f.write(json.dumps(q, ensure_ascii=False) + "\n")
print(f"{len(out)} training prompts, {sum(q['chat'] for q in out)} chat, {sum(q['split'] == 'held' for q in out)} held out; by source {Counter(q['src'] for q in out)}")

seen, evr = set(), []
for d in RUNS:
    for q in rows(f"{d}/rows.jsonl"):
        if q["id"] in seen: continue
        seen.add(q["id"])
        evr.append({"id": q["id"], "family": q["family"], "run": os.path.basename(d), "model_input": q["model_input"]})
with open("data/e97_eval.jsonl", "w") as f:
    for q in evr: f.write(json.dumps(q, ensure_ascii=False) + "\n")
print(f"{len(evr)} eval rows from {len(RUNS)} runs: {Counter(q['run'] for q in evr)}")
