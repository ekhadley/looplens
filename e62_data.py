#%% E62: same-type chains (claudelog/experiments/E62_same_type_chains.md). A chain takes two steps and ends on a member of an ordered list; its first step (the
# gold) is another member of the same list, so gold and final answer have one type. Pure chains take both steps through the list ("the day after the day after
# Monday": gold Tuesday, answer Wednesday); bridged chains (kinds b-*) take the first step by a fact ("the planet after the planet known as the Red Planet": gold
# Mars, answer Jupiter). Three renders (families sc-chat, sc-fact, sc-qa), gated on the model's own greedy reply. data/e62_chain.jsonl has the final answer among the
# five options, data/e62_chain_noans.jsonl the same questions with one more list member in its place. The lists and facts are in e62_lists.py.
# .venv/bin/python e62_data.py [dry|cands|-v]: dry prints the candidates; cands writes data/e62_cands.jsonl for a box's `e62_box_reply.py e62` (e62_train.py gate
# puts its replies in logs/e62_gate.json); with no argument it gates on logs/e62_gate.json and writes the files; -v also prints the gate by step pattern.
import random
import sys
from collections import Counter

from mechtools import *

from utils import tok, chat, answer_prompt, says, question_row, write_questions, split_of
from e62_lists import LISTS, SEEN, COUNTS, TEST_WORDS, bridged, pure_chains, bridged_chains, renders, hop_question, is_test

STAGE = sys.argv[1] if len(sys.argv) > 1 else "all"
GATE, CAP = "logs/e62_gate.json", 24  # {text: the model's greedy continuation on the box}, and questions kept per kind and render
PURE = ["day", "month", "letter", "numword", "planet", "element", "greek", "rainbow", "roman"]
TASK = {"sc-chat": "the model was asked a question that takes two steps, to answer with a single word; the options are candidates for the result of the first step, which the model works out silently",
        "sc-fact": "the model was completing a sentence that takes two steps; the options are candidates for the result of the first step, which the model works out silently",
        "sc-qa": "the model was answering a question that takes two steps; the options are candidates for the result of the first step, which the model works out silently"}
RULES = "- The options are candidates for a fact the model works out on the way to its answer, not for the answer itself. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"
DIGITS = {w: str(i + 1) for i, w in enumerate(LISTS["numword"][0])}
accept = lambda x: f"{x}|{DIGITS[x]}" if x in DIGITS else x

def single_token(word: str) -> bool:
    return any(len(tok(w, add_special_tokens=False)["input_ids"]) == 1 for w in (word, " " + word))

#%% the candidates: every chain whose first step and final answer are one token each. The pure kinds that are also trained on (SEEN) give the test family half their chains.

chains = [c for kind in PURE for c in pure_chains(kind) if kind not in SEEN or is_test(c["key"])]
chains += [c for kind, spec in bridged(TEST_WORDS, [(thing, n) for thing, n in COUNTS if n <= 12]).items() for c in bridged_chains(kind, spec)]
chains = [c for c in chains if single_token(c["gold"]) and single_token(c["answer"])]
cands = []
for c in chains:
    text = renders(c)
    c["hop"] = answer_prompt(hop_question(c))
    for render in ("chat", "fact", "qa"):
        model_input = chat(text[render]) if render == "chat" else text[render]
        cands.append(c | dict(render=render, family=f"sc-{render}", id=f"sc-{render}-{c['key']}", prompt=text[render], model_input=model_input, ask=model_input + "<|content_text|>" * (render == "chat")))
print(f"{cyan}{len(chains)} chains, {len(cands)} candidates{endc}", dict(Counter(c["kind"] for c in chains)))
if STAGE == "dry":
    for kind in dict.fromkeys(c["kind"] for c in chains):
        c = next(c for c in cands if c["kind"] == kind and c["render"] == "fact")
        print(f"{gray}{kind:11s} {c['prompt']!r} gold {c['gold']} answer {c['answer']} near {c['near']} others {c['others']}{endc}")
    sys.exit()
if STAGE == "cands":
    with open("data/e62_cands.jsonl", "w") as f: f.writelines(json.dumps({"id": c["id"], "ask": c["ask"], "hop_ask": c["hop"]}) + "\n" for c in cands)
    sys.exit()

#%% the gate: the model's greedy reply (12 tokens, on the box, in batches of one token length) has to start with the final answer, and the model has to answer
# the first step asked alone. Then the rows: per kind and render at most CAP passing chains, those that pass in all three renders first, in clean.jsonl's format.

reply = json.load(open(GATE))
starts_with = lambda ask, word: bool(says(reply[ask].strip().split("\n")[0], accept(word), first=True))
for c in cands:
    c["hop_ok"], c["final_ok"] = starts_with(c["hop"], c["gold"]), starts_with(c["ask"], c["answer"])
    c["passed"] = c["hop_ok"] and c["final_ok"]
renders_passed = Counter(c["key"] for c in cands if c["passed"])
rows, rows_noans = [], []
for kind in dict.fromkeys(c["kind"] for c in chains):
    for render in ("chat", "fact", "qa"):
        group = [c for c in cands if c["kind"] == kind and c["render"] == render]
        passed = sorted([c for c in group if c["passed"]], key=lambda c: (-renders_passed[c["key"]], random.Random(c["key"]).random()))
        print(f"{cyan}{kind:11s} {render:5s}{endc} {len(group)} candidates, first step right {sum(c['hop_ok'] for c in group)}, reply starts with the answer {sum(c['final_ok'] for c in group)}, both {len(passed)}, kept {min(CAP, len(passed))}")
        for c in passed[:CAP]:
            extra = dict(source="e62", split=split_of(c["start"]), shortcut=None, single_token=True, reply=reply[c["ask"]], render=render, steps=c["steps"], start=c["start"], near=c["near"])
            for out, distractors in [(rows, [c["answer"], c["near"], *c["others"][:2]]), (rows_noans, [c["near"], *c["others"]])]:
                out.append(question_row(c["id"], c["family"], kind, c["prompt"], c["model_input"], c["gold"], c["answer"], distractors, TASK[c["family"]], RULES, **extra))
for r in rows + rows_noans: r["groups"] |= {"steps": r["steps"], "render": r["render"]}
chain = write_questions("data/e62_chain.jsonl", rows)
write_questions("data/e62_chain_noans.jsonl", rows_noans)
for q in chain.values():
    assert q["answer"] in q["options"] and q["start"] not in q["options"] and single_token(q["intermediate"]) and single_token(q["answer"]), q["id"]
print(f"{green}data/e62_chain.jsonl and data/e62_chain_noans.jsonl: {len(chain)} questions{endc}", dict(Counter(q["family"] for q in chain.values())), dict(Counter(q["groups"]["kind"] for q in chain.values())))

#%% the gate by step pattern
if "-v" in sys.argv:
    for kind in dict.fromkeys(c["kind"] for c in chains):
        n, final, hop = Counter(), Counter(), Counter()
        for c in cands:
            if c["kind"] != kind: continue
            k = (c["steps"], c["render"])
            n[k] += 1; final[k] += c["final_ok"]; hop[k] += c["hop_ok"]
        print(f"{gray}{kind:11s} " + "  ".join(f"{k[0]} {k[1]}: final {final[k]}/{n[k]} hop {hop[k]}/{n[k]}" for k in sorted(n)) + endc)
