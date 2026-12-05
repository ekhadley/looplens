import json, sys
rows = []
for l in open(sys.argv[1]):
    if not l.strip(): continue
    g, q, p, d = l.rstrip("\n").split("||")
    gs = g.split(",")
    rows.append({"gold": gs[0], "accept": "|".join(gs), "question": q, "prefill": p, "distractors": d.split(",")})
with open("data/e98/raw/defn.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print(len(rows))
