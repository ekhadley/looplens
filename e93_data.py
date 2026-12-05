#%% E93, Tav side: training rows whose gold is the word the model plans to end its next line with, in kinds that are not rhymes (the poem families stay held out by kind).
#   python e93_data.py asks <kind> ...   the two renders of the kinds' written first lines (data/e93/raw/<kind>.txt) -> the model's greedy second lines from NDIF, kept in runs/e93/replies_<kind>.json
#   python e93_data.py build    gates them and writes data/e93tr.jsonl (the new rows), data/e93rs_tr.jsonl (data/e87rs_tr.jsonl plus the new rows) and data/e93rs_targets.json
# A candidate is an instruction and the first of two lines; the prompt stops after the first line's newline, inside the model's reply, where poem and g-poem stop.
# Renders: chat (the instruction as the user turn, the reply opened with the first line) and plain ("<instruction>\n<first line>\n").
# The gate: the greedy second line is complete, has at least 3 words, and ends on a word of one token (as written or in lower case) and at least 3 letters that the prompt does not hold. That word is the gold;
# the distractors are four other golds of the same kind that the prompt does not hold.
# The kinds in SEL are held out of training whole and used to choose each visit's epoch.
import random
import re
import sys
from collections import Counter, defaultdict

from mechtools import *

from utils import tok, U, chat, gen_cached, question_row, write_questions, scoring

STAGE = sys.argv[1]
CT = "<|content_text|>"
END = "Write two short lines. The second line must end with {}."
KINDS = {
    "parallel": "Write two lines with the same sentence structure, about two different things.",
    "contrast": "Write two lines that say opposite things.",
    "sequence": "Write two lines. The second continues the pattern of the first.",
    "saying": "Write a well-known saying, split across two lines.",
    "riddle": "Write a one-line riddle, then on the next line a full sentence that ends with the answer.",
    "qa": "Write a question on one line, then on the next line a full sentence that ends with the answer.",
    "group": "Write two lines. The first lists three things; the second is a sentence that ends with what they all are.",
    "endcolor": END.format("the name of a color"), "endanimal": END.format("the name of an animal"), "endfood": END.format("the name of a food"),
    "endplace": END.format("the name of a country or a city"), "endnumber": END.format("a number written as a word"),
    "endtime": END.format("a day of the week, a month or a season"), "endjob": END.format("the name of a job"),
}
SEL = ["contrast", "endjob"]
TASK = "the model was writing two lines and had just finished the first; the options are candidates for the word it plans to end the second line with"
RULES = "- The options are candidates for a word the model has planned but not yet written. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"
NEW = 24  # tokens of second line asked for
raw = {k: [l.strip() for l in open(f"data/e93/raw/{k}.txt") if l.strip()] for k in KINDS if os.path.exists(f"data/e93/raw/{k}.txt")}
renders = lambda k, line: {"chat": chat(KINDS[k]) + CT + line + "\n", "plain": f"{KINDS[k]}\n{line}\n"}
n_tok = lambda w: len(tok(" " + w, add_special_tokens=False)["input_ids"])
has = lambda text, w: re.search(rf"\b{re.escape(w)}\b", text, re.I) is not None

if STAGE == "asks":
    for k in sys.argv[2:]: gen_cached([m for line in raw[k] for m in renders(k, line).values()], f"runs/e93/replies_{k}.json", max_new_tokens=NEW, do_sample=False)

if STAGE == "build":
    replies = {m: out for k in raw for m, out in json.load(open(f"runs/e93/replies_{k}.json")).items()}
    cands, why = [], Counter()
    for k, lines in raw.items():
        for n, line in enumerate(lines):
            for r, m in renders(k, line).items():
                out = replies[m]
                second = re.split(r"\n|<\|", out)[0].strip()
                words = re.findall(r"[A-Za-z']+", second)
                reason = ("not complete" if second == out.strip() else "under 3 words" if len(words) < 3 else "end word short or not letters" if len(words[-1]) < 3 or not words[-1].isalpha()
                          else "end word in the prompt" if has(KINDS[k] + " " + line, words[-1]) else "end word over one token" if min(n_tok(words[-1]), n_tok(words[-1].lower())) != 1 else None)
                why[k, reason or "kept"] += 1
                if not reason: cands.append(dict(kind=k, n=n, render=r, line=line, model_input=m, gold=words[-1].lower(), second=second))
    rows = []
    for c in cands:
        pool = sorted({x["gold"] for x in cands if x["kind"] == c["kind"]} - {c["gold"]})
        pool = [w for w in pool if not has(KINDS[c["kind"]] + " " + c["line"] + " " + c["second"], w)]
        if len(pool) < 4:
            why[c["kind"], "kept"] -= 1; why[c["kind"], "under 4 distractors"] += 1
            continue
        id = f"e93-{c['kind']}-{c['n']:03d}-{c['render']}"
        prompt = f"{KINDS[c['kind']]}\n\n{c['line']}\n" if c["render"] == "chat" else c["model_input"]
        rows.append(question_row(id, "e93tr", c["kind"], prompt, c["model_input"], c["gold"], c["gold"], random.Random(id).sample(pool, 4), TASK, RULES, source="e93tr",
                                 split="sel" if c["kind"] in SEL else "train", group="plan", e55kind="plan", e55chat=False, render=c["render"], reply=c["second"]))
    for k in raw:
        print(f"{k:10s} " + ", ".join(f"{r} {n}" for (kk, r), n in sorted(why.items(), key=lambda x: -x[1]) if kk == k and n) + f"; golds {len({r['intermediate'] for r in rows if r['groups']['kind'] == k})}")
    print(f"{green}{len(rows)} rows ({sum(r['split'] == 'train' for r in rows)} train, {sum(r['split'] == 'sel' for r in rows)} sel){endc}; commonest golds: {Counter(r['intermediate'] for r in rows).most_common(12)}")
    write_questions("data/e93tr.jsonl", rows)
    old = [json.loads(l) for l in open("data/e87rs_tr.jsonl")]
    write_questions("data/e93rs_tr.jsonl", old + rows)
    by_norm = defaultdict(list)
    for i, piece in enumerate(tok.batch_decode([[i] for i in range(len(U))])): by_norm[scoring._norm(piece)].append(i)
    targets = json.load(open("data/e87rs_targets.json"))
    for q in rows:
        options = [sorted(by_norm[scoring._norm(o)]) for o in q["options"]]
        assert all(options), (q["id"], q["options"])
        targets[q["id"]] = {"gold": options[q["options"].index(q["intermediate"])], "options": options, "gold_index": q["options"].index(q["intermediate"])}
    json.dump(targets, open("data/e93rs_targets.json", "w"))
    print(f"data/e93rs_tr.jsonl: {len(old) + len(rows)} rows")
