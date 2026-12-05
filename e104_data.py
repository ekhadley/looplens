#%% E104: the questions for the check of submission_e102afwp with its sum route off.
#   python e104_data.py
# data/e104_sums.jsonl   every question of v11m's stored NDIF runs that its gate sent to the sum route (a 5-line readout), which e102afwp reads the same way
# data/e104_eq.jsonl     the arith2-eq items (plain "{e} = ") that are not in the A stand-in
# data/e104_renders.jsonl  50 items of each of the bank's other eight renders
# data/e104_smoke.jsonl    30 chat and 30 plain questions of the three files, for checking one entry's readouts against another's
import random

from mechtools import *

RUNS = ["e87_abc_v11m", "e87_chain_v11m", "e87_shift_v11m", "e87_cand_v11m", "e92_v11m"]
rows = lambda f: [json.loads(l) for l in open(f)]
write = lambda name, qs: (open(f"data/{name}.jsonl", "w").writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in qs), print(name, len(qs), dict(Counter(q["family"] for q in qs))))

sums = []
for r in RUNS:
    n = {x["id"]: len(x["readouts"]) for x in map(json.loads, open(f"runs/{r}/out/readouts.jsonl"))}
    sums += [q for q in rows(f"runs/{r}/rows.jsonl") if n[q["id"]] == 5]
assert len({q["id"] for q in sums}) == len(sums)
write("e104_sums", sums)

seen = {q["model_input"] for q in sums}
write("e104_eq", [q for q in rows("data/arith2eq.jsonl") if q["model_input"] not in seen])

random.seed(0)
bank = [q for f in ("arith2", "arith2b") for q in rows(f"data/{f}.jsonl") if q["family"] != "arith2-eq"]
write("e104_renders", [q for fam in dict.fromkeys(q["family"] for q in bank) for q in random.sample([q for q in bank if q["family"] == fam], 50)])

random.seed(1)
every = [q for f in ("sums", "eq", "renders") for q in rows(f"data/e104_{f}.jsonl")]
chat = [q for q in every if "<|message_user|>" in q["model_input"]]
write("e104_smoke", random.sample(chat, 30) + random.sample([q for q in every if q not in chat], 30))
