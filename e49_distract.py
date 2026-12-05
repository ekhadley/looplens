#%% E49 part 3: on the questions v5 fails in mmh, kc, kcd and chain (gpt-6-luna votes from v5's NDIF runs), which distractor wins and what it is:
# a word of the prompt, what the logit lens's top token entering visit 47 at the appended token names (close to, but not, the model's reply token), or a near number.
from mechtools import *

from utils import tok, data, TableJudge
from lineups import VOCAB

RUNS = {"cand": "runs/cand_v5-rsa2_ndif", "cand2": "runs/cand2_v5"}
FAMS = ("mmh", "kc", "kcd", "chain")
JUDGE = TableJudge()

for s, run in RUNS.items():
    qs = data.read_questions(f"data/{s}.jsonl")
    tab = {r["id"]: r for r in map(json.loads, open(f"{run}/table.jsonl"))}
    res = {r["id"]: r for r in map(json.loads, open(f"{run}/results.jsonl"))}
    for fam in FAMS:
        fails = [i for i, q in qs.items() if q["family"] == fam and not tab[i]["pass"]]
        if not fails: continue
        c, ex = Counter(), []
        for i in fails:
            q, lv = qs[i], res[i]["layer_votes"]
            votes = Counter(lv.values())
            g = votes.get(q["intermediate"], 0)
            rivals = [o for o in q["options"] if o != q["intermediate"]]
            top = max(votes.get(o, 0) for o in rivals)
            win = [o for o in rivals if votes.get(o, 0) == top and top > 0]
            reply = VOCAB[t.load(f"runs/e45/tops/logit/{i}.pt")["top"][47, -1, 0].item()]
            c["gold votes 0" if g == 0 else "gold tied" if g == top else "gold outvoted"] += 1
            c["no distractor vote"] += not win
            for w in win[:1]:
                c["winner in prompt"] += w.lower() in q["prompt"].lower()
                c["logit@47 top token names winner"] += JUDGE.names(reply, w)
                c["logit@47 top token names gold"] += JUDGE.names(reply, q["intermediate"])
                c["logit@47 top token is the final answer"] += reply.strip().lower() == str(q["answer"]).strip().lower()
                if fam == "chain":
                    d = abs(int(w) - int(q["intermediate"]))
                    c["winner = final answer"] += w == q["answer"]
                    c["winner within 3 of gold"] += d <= 3
                    c["winner is a number in the prompt"] += w in q["prompt"].replace(".", " ").split()
                num = [o for o in q["options"] if o.isdigit()] == q["options"]
                c["winner is the option nearest the gold"] += num and min(rivals, key=lambda o: abs(int(o) - int(q["intermediate"]))) == w
            ex.append((i, q["intermediate"], dict(votes), lv, repr(reply), q.get("gate", "")))
        print(f"{bold}{fam}{endc} v5 fails {len(fails)}: " + ", ".join(f"{k} {v}" for k, v in c.items()))
        print("   lines voting for a distractor, by visit:", Counter(v for _, gold, votes, lv, _, _ in ex for v, o in lv.items() if o != gold).most_common())
        for e in ex[:8]: print("   ", e)
