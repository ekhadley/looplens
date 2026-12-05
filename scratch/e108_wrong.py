# What the wrong votes of split B's lines (sums left out) name: the row's final answer, or another option. Also pattern: the next item or another.
from transformers import AutoTokenizer
from mechtools import *
D = "runs/e108_dl/e108/box"
rows = [q for q in map(json.loads, open("data/e107_tr.jsonl")) if q["split"] == "sel"]
T = json.load(open("data/e107_targets.json"))
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
dec = tok.batch_decode([[i] for i in range(len(tok))])
for kinds in (["a2", "a2c", "wp", "chain"], ["hop"], ["x-pattern"], ["plan", "dplan", "poem"]):
    R = [q for q in rows if q["e55kind"] in kinds]
    ans_in = np.mean([str(q.get("answer")) in [str(o) for o in q["options"]] for q in R])
    print(f"\n{kinds}: {len(R)} rows; the answer is among the options on {ans_in:.2f}; example {R[0]['prompt'][:150]!r} gold {R[0]['intermediate']!r} answer {R[0].get('answer')!r} options {R[0]['options']}")
    for name, vs in (("e107-B-v3-r16", ["26", "29"]), ("e107-B-v4-r16", ["38"]), ("e107-A-v4-r16", ["38"]), ("entry", ["38"]), ("model", ["38"])):
        d = json.load(open(f"{D}/e55sel_{name}_tokens.json"))
        for v in vs:
            c = Counter()
            for q in R:
                o = [{dec[j] for j in x} for x in T[q["id"]]["options"]]
                j = next((j for w in d[q["id"]][v] for j, x in enumerate(o) if w in x), -1)
                g = T[q["id"]]["gold_index"]
                top = d[q["id"]][v][0].strip()
                c["gold" if j == g else "silent" if j < 0 else "answer option" if str(q["options"][j]) == str(q.get("answer")) else "other option"] += 1
                c["top token is the answer"] += top == str(q.get("answer")).strip() and j != g
            print(f"  {name} at {v}: " + ", ".join(f"{k} {n / len(R):.2f}" for k, n in sorted(c.items())))
