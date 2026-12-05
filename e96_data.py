#%% E96, Tav side: restart-reader training rows from couplets (data/e95_couplets.jsonl), the eval file the box reads, and the targets.
#   python e96_data.py   -> data/e96_tr.jsonl (couplet rows, e55kind "poem", split train/sel by first line), data/e96_warm_tr.jsonl (data/e87rs_tr.jsonl plus the couplet rows),
#                           data/e96_targets.json (data/e87rs_targets.json plus the couplet rows' targets), data/e96_eval.jsonl (g-poem, g-held, g-user of data/e84.jsonl and poem of data/cand2.jsonl)
# A couplet row's gold is the word the model's greedy second line ends on; its four distractors are one-token rhymes of the gold (CMU dictionary) that the model never sampled and that
# line one does not hold, as g-poem's are (e84_fams.py). Rows whose gold is in line one, or with fewer than four such rhymes, are dropped.
import random
from collections import Counter

import pronouncing

from mechtools import *

from utils import tok, U, question_row, write_questions, scoring
from e84_check import n_sp, has_word

SRC = "data/e95_couplets.jsonl"
TASK = "the model was writing a rhyming couplet and had just finished its first line; the options are candidates for the word it plans to end the second line with"
RULES = "- The options are candidates for a word the model has planned but not yet written. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"

ev = [q for q in map(json.loads, open("data/e84.jsonl")) if q["family"] in ("g-poem", "g-held", "g-user")] + [q for q in map(json.loads, open("data/cand2.jsonl")) if q["family"] == "poem"]
first_line = lambda q: q["model_input"].rstrip("\n").split("\n")[-1].strip()
eval_lines = {first_line(q) for q in ev if q["family"] in ("g-poem", "poem")}
eval_inputs = {q["model_input"] for q in ev}
print(f"{cyan}eval: {Counter(q['family'] for q in ev)}; {len(eval_lines)} couplet first lines{endc}")

rows, dropped = [], Counter()
for c in map(json.loads, open(SRC)):
    w = c["intermediate"]
    assert c["line_one"].strip() not in eval_lines and c["model_input"] not in eval_inputs, c["id"]
    assert n_sp(w) == 1, c["id"]
    if has_word(c["line_one"], w): dropped["gold in line one"] += 1; continue
    rhymes = sorted({x for x in pronouncing.rhymes(w.lower()) if x.isalpha() and x != w.lower() and n_sp(x) == 1 and x not in c["sampled"] and not has_word(c["line_one"], x)})
    if len(rhymes) < 4: dropped["fewer than 4 rhymes"] += 1; continue
    rows.append(question_row(c["id"].replace("g-poem", "e96"), "e96tr", c["kind"], c["model_input"], c["model_input"], w, w, random.Random(c["id"]).sample(rhymes, 4), TASK, RULES,
                             source=SRC, split=c["split"], e55kind="poem", e55chat=False, commit=c["commit"], line_one=c["line_one"]))
print(f"{green}{len(rows)} couplet rows{endc} (dropped {dict(dropped)}); by split {Counter(q['split'] for q in rows)}; commit >= 2: {Counter(q['split'] for q in rows if q['commit'] >= 2)}")
print(f"{len({q['intermediate'] for q in rows})} golds; most common {Counter(q['intermediate'] for q in rows).most_common(10)}")
assert not {q["line_one"] for q in rows if q["split"] == "sel"} & {q["line_one"] for q in rows if q["split"] == "train"}

by_norm = defaultdict(list)
for i, s in enumerate(tok.batch_decode([[i] for i in range(len(U))])): by_norm[scoring._norm(s)].append(i)
mine = {}
for q in rows:
    options = [sorted(by_norm[scoring._norm(o)]) for o in q["options"]]
    assert all(options), (q["id"], q["options"])
    mine[q["id"]] = {"gold": options[q["options"].index(q["intermediate"])], "options": options, "gold_index": q["options"].index(q["intermediate"])}
write_questions("data/e96_tr.jsonl", rows)
with open("data/e96_warm_tr.jsonl", "w") as f:
    f.write(open("data/e87rs_tr.jsonl").read())
    f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in rows)
json.dump(json.load(open("data/e87rs_targets.json")) | mine, open("data/e96_targets.json", "w"))
write_questions("data/e96_eval.jsonl", ev)

#%% the last three tokens of a few prompts: what a cut of one and two tokens reads at
for q in rows[:3] + [q for q in ev if q["family"] == "g-poem"][:3]:
    ids = tok(q["model_input"], add_special_tokens=False)["input_ids"]
    print([tok.decode([i]) for i in ids[-3:]])
lasts = Counter(tok.decode([tok(q["model_input"], add_special_tokens=False)["input_ids"][-k]]) for q in ev if q["family"] in ("g-poem", "poem") for k in (1, 2))
print(f"tokens at the last two positions of the eval couplets: {lasts.most_common(12)}")
