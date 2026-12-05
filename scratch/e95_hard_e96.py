#%% E96's restart readers on E95's hard version of g-poem (the gold against the 4 other endings that 64 samples of the model end on most often), string match.
import glob, json, os, re
from collections import Counter
import numpy as np
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
ev = [q for q in map(json.loads, open("data/e84.jsonl")) if q["family"] == "g-poem"]
S = json.load(open("runs/e95/samples64.json"))
n_sp = lambda w: len(tok(" " + w, add_special_tokens=False)["input_ids"])
has_word = lambda text, w: re.search(rf"(?<!\w){re.escape(w.lower())}s?(?!\w)", text.lower()) is not None
hard = {}
for q in ev:
    line = q["prompt"].rstrip("\n").split("\n")[-1]
    alts = [w for w, _ in Counter(x for x in S[q["id"]]["sampled"] if x).most_common() if w != q["intermediate"] and w.isalpha() and len(w) >= 2 and n_sp(w) == 1 and not has_word(line, w)][:4]
    if len(alts) == 4: hard[q["id"]] = [q["intermediate"], *alts]
commit = {q["id"]: min(q["commit"], 5) for q in ev}
tl = {json.loads(l)["line_one"].strip().lower() for l in open("data/e96_tr.jsonl")}
leak = {q["id"] for q in ev if any(l in q["model_input"].lower() for l in tl)}
print(f"hard questions: {len(hard)}; of them {len(leak & set(hard))} have a first line in E96's training rows")
def vote(tokens, options):
    for x in tokens:
        hit = [k for k, o in enumerate(options) if x.strip().lower() == o.lower()]
        if hit: return hit[0]
    return -1
c = json.load(open("runs/e95/results.json"))["control"]
for k, v in c.items():
    if k.startswith("hard") and "10 words" in k: print(f"text control  {k:55s} all {v['all']:.3f}  c3 {v['3']:.2f} c4 {v['4']:.2f} c5+ {v['5+']:.2f}")
print("oracle (model's most frequent ending)", json.load(open("runs/e95/results.json"))["hard"]["oracle_ranked"])
for f in sorted(glob.glob("runs/e96/box/*/e96_eval_*_tokens.json")):
    name = os.path.basename(f)[9:-12]
    if name.startswith("model"): continue
    T = json.load(open(f))
    visits = sorted({v for i in hard for v in T[i]}, key=int)
    P = {v: {i: vote(T[i][v], hard[i]) == 0 for i in hard} for v in visits}
    rate = lambda d, ids: np.mean([d[i] for i in ids])
    best = max(visits, key=lambda v: rate(P[v], hard))
    plur = {i: (lambda vs: Counter(vs).most_common(1)[0][0] == 0 and (len(set(vs)) == 1 or Counter(vs).most_common(2)[1][1] < Counter(vs)[0]))([x for x in (vote(T[i][v], hard[i]) for v in visits) if x >= 0] or [-1]) for i in hard}
    print(f"{name:20s} per line " + " ".join(f"{v}:{rate(P[v], hard):.2f}" for v in visits) + f" | all lines plurality {rate(plur, hard):.3f} (c3 {rate(plur, [i for i in hard if commit[i] == 3]):.2f} c4 {rate(plur, [i for i in hard if commit[i] == 4]):.2f} c5+ {rate(plur, [i for i in hard if commit[i] == 5]):.2f}; clean {rate(plur, [i for i in hard if i not in leak]):.3f} leaked {rate(plur, [i for i in hard if i in leak]):.3f})")
