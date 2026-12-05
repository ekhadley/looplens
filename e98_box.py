import random
import sys

import torch as t
from safetensors.torch import save_file

from mechtools import *

from box_utils import load_model

# E98, box side. From ~/looplens on a box with the weights:
#   python e98_box.py greedy            for every candidate of data/e98/cands.jsonl: the greedy 24-token continuation -> runs/e98/greedy.json ({model_input: ids})
#   python e98_box.py samples           for the prompts of runs/e98/sample_asks.json (e98_data.py pick): 8 sampled 24-token continuations (the model's generation config,
#                                       temperature 1) -> runs/e98/samples.json ({model_input: [ids] * 8})
#   python e98_box.py states <set> ...  the active block entering all 48 visits at the last token of every row of data/<set>.jsonl -> runs/e98/<set>_states.safetensors
#                                       ("states" [n, 48, d] bf16, metadata "ids"). Every E98 prompt and both rhyme families are read at their last token.
# Batches hold prompts of one token length, so nothing is padded.
STAGE = sys.argv[1]
NEW, SAMPLES = 24, 8
model, llm, tok = load_model()
enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
os.makedirs("runs/e98", exist_ok=True)

def batches(texts: list[str], rows: int) -> list[list[int]]:
    by_len = defaultdict(list)
    for k, x in enumerate(texts): by_len[len(enc(x))].append(k)
    return [ks[i:i + rows] for ks in by_len.values() for i in range(0, len(ks), rows)]

def generate(texts: list[str], rows: int, **kw) -> dict[int, list[list[int]]]:
    out = {}
    for ks in pbar(batches(texts, rows), desc=f"generate {kw}"):
        ids = t.tensor([enc(texts[k]) for k in ks], device="cuda")
        with t.no_grad():
            g = model.generate(input_ids=ids, attention_mask=t.ones_like(ids), max_new_tokens=NEW, **kw)[:, ids.shape[1]:]
        n = kw.get("num_return_sequences", 1)
        for j, k in enumerate(ks): out[k] = g[j * n:(j + 1) * n].tolist()
    return out

if STAGE == "greedy":
    texts = sorted({json.loads(l)["model_input"] for l in open("data/e98/cands.jsonl")})
    greedy = generate(texts, 256, do_sample=False)
    json.dump({x: greedy[k][0] for k, x in enumerate(texts)}, open("runs/e98/greedy.json", "w"))
    some = random.Random(0).sample(range(len(texts)), 24)
    alone = [generate([texts[k]], 1, do_sample=False)[0][0] for k in some]
    print(f"{cyan}{len(texts)} prompts; greedy against batch 1 on 24: same ids {np.mean([a == greedy[k][0] for a, k in zip(alone, some)]):.0%}{endc}", flush=True)
    print("E98_GREEDY_DONE", flush=True)

if STAGE == "samples":
    texts = json.load(open("runs/e98/sample_asks.json"))
    samples = generate(texts, 32, do_sample=True, num_return_sequences=SAMPLES)
    json.dump({x: samples[k] for k, x in enumerate(texts)}, open("runs/e98/samples.json", "w"))
    print("E98_SAMPLES_DONE", flush=True)

if STAGE == "states":
    for s in sys.argv[2:]:
        rows = [json.loads(l) for l in open(f"data/{s}.jsonl")]
        ids = [enc(q["model_input"]) for q in rows]
        S = t.zeros(len(rows), 48, llm.config.hidden_size, dtype=t.bfloat16)
        for ks in pbar(batches([q["model_input"] for q in rows], 32), desc=f"states {s}"):
            got = []
            hooks = [layer.register_forward_pre_hook(lambda m, a, kw: got.append((a[0] if a else kw["hidden_states"])[:, -1].clone()), with_kwargs=True) for layer in llm.layers]
            with t.no_grad():
                llm(input_ids=t.tensor([ids[k] for k in ks]).cuda(), use_cache=False)
            for h in hooks: h.remove()
            assert len(got) == 48, len(got)
            S[ks] = t.stack(got, 1).cpu()
        save_file({"states": S.contiguous()}, f"runs/e98/{s}_states.safetensors", metadata={"ids": json.dumps([q["id"] for q in rows])})
        print(f"{green}{s}: {len(rows)} states{endc}", flush=True)
    print("E98_STATES_DONE", flush=True)
