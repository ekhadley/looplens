#%% E62, Tav side of stage 2: the training rows of the leave-kinds-out test (claudelog/experiments/E62_same_type_chains.md).
#   python e62_train.py gate     the box's greedy replies to the test family's candidates (runs/sup/e62_replies.json, from e62_box_reply.py) into logs/e62_gate.json
#   python e62_train.py cands    data/e62tr_cands.jsonl: training chains and number bridges with their gate questions (ask, hop_ask), for `e62_box_reply.py e62tr`
#   python e62_train.py build    gates them on runs/sup/e62tr_replies.json and writes data/e62tr.jsonl (rows in clean.jsonl's format with group, split and e55kind),
#                                data/e62_targets.json (data/sup_targets2.json plus these rows) and, for the restart reader, data/e62rs_tr.jsonl and
#                                data/e62rs_targets.json (data/e55tr.jsonl and its targets plus these rows, a chat prompt with <|content_text|> appended)
# Chains (e62_lists.py), the gold the first step and the final answer among the options: pure chains of day and letter (the half of each kind's chains that the test
# family does not draw from), ordinal, digit and note, and bridged chains b-letter (other words than the test family's) and b-count (other counts). The test family's
# month, b-month, b-planet, b-element and b-president chains, and its few numword, planet, element, greek, rainbow and roman chains, are in no training row. A chain
# is written in each render the model answers it in, in the test family's wording, and for a pure chain in a second wording in up to two renders. A sixth of the
# chains are held out for choosing epochs (split sel).
# Number bridges: a count (a fact about a thing) used as a position or doubled, the gold the count, as shift's sh-num has them. None of sh-num's things.
import random
import shutil
import string
import sys
from collections import Counter, defaultdict

from mechtools import *

from items import DAYS, MONTHS
from utils import tok, U, chat, answer_prompt, says, question_row, write_questions, scoring
from e62_lists import LISTS, SEEN, PLANETS, NEW_COUNTS, TRAIN_WORDS, bridged, pure_chains, bridged_chains, renders, hop_question, is_test, cap, slug

STAGE = sys.argv[1]
CT = "<|content_text|>"
PER_KIND = 90  # chains kept per kind
TASK = "the model was asked a question that takes two steps; the options are candidates for the result of the first step, which the model works out silently"
BRIDGE_TASK = "the model was completing a short factual sentence whose answer needs one fact it has to work out silently first; the options are candidates for that silent fact"
RULES = "- The options are candidates for a fact the model works out on the way to its answer, not for the answer itself. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"
# relation: (answer for count n or None, the sentence up to " is", the question, what the chat question asks for)
POSITIONS = {
    "month": (lambda n: MONTHS[n - 1] if n <= 12 else None, "the month whose number in the calendar equals the number of {t}", "Which month's number in the calendar equals the number of {t}?", "Answer in one word."),
    "planet": (lambda n: PLANETS[n - 1] if n <= 8 else None, "counting outward from the Sun, the planet in the position equal to the number of {t}", "Counting outward from the Sun, which planet is in the position equal to the number of {t}?", "Answer in one word."),
    "letter": (lambda n: string.ascii_uppercase[n - 1], "the letter of the alphabet in the position equal to the number of {t}", "Which letter of the alphabet is in the position equal to the number of {t}?", "Answer with one letter."),
    "day": (lambda n: DAYS[n - 1] if n <= 7 else None, "counting from Monday as the first day, the day of the week in the position equal to the number of {t}", "Counting from Monday as the first day, which day of the week is in the position equal to the number of {t}?", "Answer in one word."),
    "double": (lambda n: str(2 * n), "twice the number of {t}", "What is twice the number of {t}?", "Answer with a number only."),
}

if STAGE == "gate":
    shutil.copy("runs/sup/e62_replies.json", "logs/e62_gate.json")
    print(f"{green}logs/e62_gate.json: {len(json.load(open('logs/e62_gate.json')))} replies{endc}")
    sys.exit()

#%% the candidates

chains = [c | {"wording": 0} for kind in ("day", "letter", "ordinal", "digit", "note") for c in pure_chains(kind) if kind not in SEEN or not is_test(c["key"])]
chains += [c | {"wording": 0} for kind, spec in bridged(TRAIN_WORDS, NEW_COUNTS).items() if kind in ("b-letter", "b-count") for c in bridged_chains(kind, spec)]
alt = {c["key"]: c for kind in ("day", "letter", "ordinal", "digit", "note") for c in pure_chains(kind, wording=1)}  # the same chains in the second wording
for c in chains:
    c["hop_ask"], text = answer_prompt(hop_question(c)), renders(c)
    c["asks"] = {"chat": answer_prompt(text["chat"]), "fact": text["fact"], "qa": text["qa"]}
bridges = []
for thing, n in NEW_COUNTS:
    for rel, (f, sentence, question, word) in POSITIONS.items():
        answer = f(n)
        if answer is None: continue
        key = f"{rel}-{slug(thing)}"
        pool = [str(m) for m in range(2, 13) if str(m) not in (str(n), answer)]
        same_type = [answer] if answer.isdigit() else []  # a doubled count is a number too: it goes among the options
        bridges.append(dict(rel=rel, key=key, gold=str(n), answer=answer, distractors=same_type + random.Random(key).sample(pool, 4 - len(same_type)),
                            text={"chat": f"{question.format(t=thing)} {word}", "fact": "Fact: " + cap(f"{sentence.format(t=thing)} is")},
                            ask=answer_prompt(f"{question.format(t=thing)} {word}"), hop_ask=answer_prompt(f"How many {thing} are there? Answer with a number only.")))
print(f"{cyan}{len(chains)} chains{endc}", dict(Counter(c["kind"] for c in chains)), f"{cyan}{len(bridges)} bridges{endc}", dict(Counter(b["rel"] for b in bridges)))

if STAGE == "cands":
    with open("data/e62tr_cands.jsonl", "w") as f:
        f.writelines(json.dumps({"id": f"{c['key']}-{r}", "ask": ask, "hop_ask": c["hop_ask"]}) + "\n" for c in chains for r, ask in c["asks"].items())
        f.writelines(json.dumps({"id": b["key"], "ask": b["ask"], "hop_ask": b["hop_ask"]}) + "\n" for b in bridges)
    print(f"{green}data/e62tr_cands.jsonl{endc}")

#%% the rows: a chain in each render in which the model's greedy reply starts with the final answer, if it also answers the first step asked alone

if STAGE == "build":
    reply = json.load(open("runs/sup/e62tr_replies.json"))
    starts_with = lambda ask, word: bool(says(reply[ask].strip().split("\n")[0], word, first=True))
    test_inputs = {q["model_input"].strip() for s in ["e62_chain", "clean", "broad", "cand", "cand2", "shift", "e22_hop", "arith2", "arith2b"] for q in map(json.loads, open(f"data/{s}.jsonl"))}
    rows = []
    for kind in dict.fromkeys(c["kind"] for c in chains):
        group = [c for c in chains if c["kind"] == kind]
        for c in group: c["ok"] = [r for r, ask in c["asks"].items() if starts_with(ask, c["answer"])] if starts_with(c["hop_ask"], c["gold"]) else []
        passed = [c for c in group if c["ok"]]
        kept = random.Random(kind).sample(passed, min(PER_KIND, len(passed)))
        print(f"{cyan}{kind:9s}{endc} {len(group)} chains, first step right {sum(starts_with(c['hop_ask'], c['gold']) for c in group)}, pass in some render {len(passed)}, kept {len(kept)}; renders {dict(Counter(r for c in kept for r in c['ok']))}")
        for c in kept:
            R = random.Random(c["key"])
            split = "sel" if R.random() < 1 / 6 else "train"
            versions = [(0, c, c["ok"])]
            if c["key"] in alt: versions.append((1, alt[c["key"]], R.sample(c["ok"] + ["bare"] * ("fact" in c["ok"]), min(2, len(c["ok"])))))
            for wording, v, rs in versions:
                text = renders(v)
                for r in rs:
                    rows.append(question_row(f"e62tr-{c['key']}-w{wording}-{r}", "e62tr", kind, text[r], chat(text[r]) if r == "chat" else text[r], c["gold"], c["answer"], [c["answer"], c["near"], *c["others"][:2]], TASK, RULES,
                                             source="e62tr", split=split, group="chain", e55kind="chain", render=r, wording=wording))
    passed = [b for b in bridges if starts_with(b["ask"], b["answer"]) and starts_with(b["hop_ask"], b["gold"])]
    print(f"{cyan}bridges{endc} {len(bridges)}, pass the gate {len(passed)}", dict(Counter(b["rel"] for b in passed)))
    for b in passed:
        for r in ("chat", "fact"):
            rows.append(question_row(f"e62tr-bridge-{b['key']}-{r}", "e62tr", "bridge-" + b["rel"], b["text"][r], chat(b["text"][r]) if r == "chat" else b["text"][r], b["gold"], b["answer"], b["distractors"], BRIDGE_TASK, RULES,
                                     source="e62tr", split="train", group="hop", e55kind="hop", render=r, wording=0))
    assert not [q["id"] for q in rows if q["model_input"].strip() in test_inputs]
    write_questions("data/e62tr.jsonl", rows)

    by_norm = defaultdict(list)
    for i, s in enumerate(tok.batch_decode([[i] for i in range(len(U))])): by_norm[scoring._norm(s)].append(i)
    mine = {}
    for q in rows:
        options = [sorted(by_norm[scoring._norm(o)]) for o in q["options"]]
        assert all(options), q["id"]
        mine[q["id"]] = {"gold": options[q["options"].index(q["intermediate"])], "options": options, "gold_index": q["options"].index(q["intermediate"])}
    json.dump(json.load(open("data/sup_targets2.json")) | mine, open("data/e62_targets.json", "w"))
    is_chat = lambda q: q["model_input"].endswith("<|message_model|>")
    with open("data/e62rs_tr.jsonl", "w") as f:
        f.write(open("data/e55tr.jsonl").read())
        f.writelines(json.dumps(q | {"model_input": q["model_input"] + CT * is_chat(q), "e55chat": is_chat(q)}, ensure_ascii=False) + "\n" for q in rows)
    json.dump(json.load(open("data/e55_targets.json")) | mine, open("data/e62rs_targets.json", "w"))
    print(f"{green}data/e62tr.jsonl: {len(rows)} rows{endc}", dict(Counter((q["groups"]["kind"], q["split"]) for q in rows)))
