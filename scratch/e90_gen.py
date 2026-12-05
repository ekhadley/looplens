# Greedy replies to a few e90 prompts in shapes s0, s1, s3 and s4: does the model think first at effort 0.9, and how long before the answer.
import json
from utils import gen_cached
qs = [json.loads(l) for l in open("data/e90_s0.jsonl")][::25]
texts = [json.loads(l)["model_input"] for s in ("s0", "s1", "s3", "s4") for l in list(open(f"data/e90_{s}.jsonl"))[::25]]
out = gen_cached(texts, "runs/e90/gen.json", max_new_tokens=120, per_request=4, do_sample=False)
for i, (t, o) in enumerate(zip(texts, out)):
    print(["s0", "s1", "s3", "s4"][i // len(qs)], qs[i % len(qs)]["family"], "gold", qs[i % len(qs)]["intermediate"], "|", repr(o[:300]))
