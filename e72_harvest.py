#%% E72: NDIF harvest for the MTP head. Per item: the four features the head reads at every position (active block entering visits 5, 23, 41, and llm.norm's output) and/or a greedy continuation.
#   python e72_harvest.py [k n]     (shard k of n of) everything not yet on disk -> runs/e72/states/<name>.pt  {feats [T, 4, d] bf16, ids [T], gen [n]}
# Items: fw<doc> (the 32 FineWeb documents of jlens-final-fw160 acts 000-001, trace only), fw<doc>_<p> (the prefix up to p, greedy 9 tokens only),
# and every M4 question (trace and greedy 16 tokens, 24 for poem) at the entry's input: model_input + "<|content_text|>" for chat, else model_input.
import random
import sys
from mechtools import *
import nnsight
from safetensors.torch import load_file
from utils import model, tok, to_ids, stratum, data

OUT = "runs/e72/states"
os.makedirs(OUT, exist_ok=True)
llm = model.model.language_model
CUTS = [16, 33, 50, 67, 84, 101]  # read positions p in each FineWeb document

def read_text(q): return q["model_input"] + "<|content_text|>" if q["model_input"].endswith("<|message_model|>") else q["model_input"]

def m4_questions():
    """{set: {id: question}} for M4, fixed by seed 0 where a family is sampled."""
    rnd = random.Random(0)
    cand, cand2 = data.read_questions("data/cand.jsonl"), data.read_questions("data/cand2.jsonl")
    clean, broad = data.read_questions("data/clean.jsonl"), data.read_questions("data/broad.jsonl")
    pick = lambda qs, n: dict(rnd.sample(sorted(qs.items()), n))
    return {
        "cand": {i: q for i, q in cand.items() if q["family"] in ("assoc", "mmh", "mlh") or (q["family"] == "chain" and q["groups"]["kind"] == "d3")},
        "cand2": {i: q for i, q in cand2.items() if q["family"] in ("poem", "rba", "dm")},
        "clean": pick({i: q for i, q in clean.items() if stratum(q) == "readout-processing"}, 100),
        "broad": pick(broad, 100),
    }

def items():
    fw = t.cat([load_file(f"runs/e69/jlens-final-fw160/acts_00{i}.safetensors")["ids"] for i in range(2)])
    out = [(f"fw{d}", fw[d][None], True, 0) for d in range(len(fw))]
    out += [(f"fw{d}_{p}", fw[d][None, :p + 1], False, 9) for d in range(len(fw)) for p in CUTS]
    for s, qs in m4_questions().items():
        out += [(i, to_ids(read_text(q)), True, 24 if q["family"] == "poem" else 16) for i, q in qs.items()]
    return out

def run(batch):
    got = []
    with model.session(remote=True):
        for name, ids, trace, n_gen in batch:
            res = {}
            if trace:
                with model.trace({"input_ids": ids, "attention_mask": t.ones_like(ids)}) as tracer:
                    f = []
                    for layer, p in ((5, 0), (11, 1), (17, 2)):
                        for _ in tracer.iter[p]:
                            f.append(llm.layers[layer].input[0].cpu())
                    f.append(llm.norm.output[0].cpu())
                res["feats"] = f
            if n_gen:
                with model.generate({"input_ids": ids, "attention_mask": t.ones_like(ids)}, max_new_tokens=n_gen, do_sample=False) as tracer:
                    res["gen"] = tracer.result.cpu()
            got.append(res)
        nnsight.save(got)
    for (name, ids, trace, n_gen), res in zip(batch, got):
        row = {"ids": ids[0]}
        if trace: row["feats"] = t.stack(res["feats"], 1).to(t.bfloat16)
        if n_gen: row["gen"] = res["gen"][0, ids.shape[1]:]
        t.save(row, f"{OUT}/{name}.pt")

if __name__ == "__main__":
    todo = [x for x in items() if not os.path.exists(f"{OUT}/{x[0]}.pt")]
    if sys.argv[1:] == ["test"]: todo = [todo[0], todo[32], todo[-1]]
    elif sys.argv[1:]: todo = todo[int(sys.argv[1])::int(sys.argv[2])]  # shard k of n, for parallel units
    print(len(todo), "items to harvest", flush=True)
    for i in range(0, len(todo), 32):
        run(todo[i:i + 32]); print(f"{min(i + 32, len(todo))} of {len(todo)}", flush=True)

