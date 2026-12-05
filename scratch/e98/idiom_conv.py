import json, sys
out = open("data/e98/raw/idiom.jsonl", "a")
for line in open(sys.argv[1]):
    if not line.strip(): continue
    text, gold, extra, d = [x.strip() for x in line.split("|")]
    acc = "|".join([gold] + [e for e in extra.split(",") if e])
    out.write(json.dumps({"gold": gold, "accept": acc, "text": text, "distractors": d.split()}) + "\n")
