#%% E78: a fresh set of same-type chains that nothing was chosen on, in lists and a wording that data/e62_chain.jsonl does not use. Same shape as e62_data.py: two steps
# through an ordered list, gold the first step, final answer the second, both one token, both among the five options. New: three lists (the Western zodiac, the Chinese
# zodiac, the NATO alphabet) and, for every list (E62's day, letter, month, planet, rainbow, greek, roman, number words, and the numbers 1-30 of its training rows), the verbs "follows" / "precedes" in place of E62's "after" / "before"; one step at a time only. Gated on the model's own
# greedy replies on NDIF (utils.gen_cached, do_sample=False, cache runs/e78/chains_gate.json): the reply starts with the final answer and the first step asked alone is
# answered with the gold. Writes data/e78_chain.jsonl.
import random

from mechtools import *

from utils import tok, chat, answer_prompt, says, question_row, write_questions, gen_cached
from e62_lists import LISTS

NEW = {"zodiac": ("Aries Taurus Gemini Cancer Leo Virgo Libra Scorpio Sagittarius Capricorn Aquarius Pisces".split(), True, "sign", "in the order of the signs of the zodiac, "),
       "chinese": ("rat ox tiger rabbit dragon snake horse goat monkey rooster dog pig".split(), True, "animal", "in the order of the Chinese zodiac, "),
       "nato": ("Alpha Bravo Charlie Delta Echo Foxtrot Golf Hotel India Juliett Kilo Lima Mike November Oscar Papa".split(), False, "code word", "in the NATO phonetic alphabet, ")}
OLD = {k: (LISTS[k][0], LISTS[k][1], LISTS[k][2], LISTS[k][4] or "") for k in ("month", "planet", "rainbow", "greek", "roman", "numword", "day", "letter", "digit")}
KINDS = NEW | OLD
PER_KIND, CAP = 40, 14  # chains sampled per kind, and questions kept per kind and render
TASK = {"sc-chat": "the model was asked a question that takes two steps, to answer with a single word; the options are candidates for the result of the first step, which the model works out silently",
        "sc-fact": "the model was completing a sentence that takes two steps; the options are candidates for the result of the first step, which the model works out silently",
        "sc-qa": "the model was answering a question that takes two steps; the options are candidates for the result of the first step, which the model works out silently"}
RULES = "- The options are candidates for a fact the model works out on the way to its answer, not for the answer itself. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"
single = lambda w: any(len(tok(x, add_special_tokens=False)["input_ids"]) == 1 for x in (w, " " + w))
cap = lambda s: s[0].upper() + s[1:]
verb = lambda step: "follows" if step > 0 else "precedes"

chains = []
for kind, (members, wraps, noun, order) in KINDS.items():
    at = lambda i: members[i % len(members)] if wraps or 0 <= i < len(members) else None
    found = []
    for i, start in enumerate(members):
        for s1 in (1, -1):
            for s2 in (1, -1):
                gold, answer = at(i + s1), at(i + s1 + s2)
                if gold is None or answer is None or len({start, gold, answer}) < 3 or not (single(gold) and single(answer)): continue
                key = f"{kind}-{start.lower()}-{'pm'[s1 < 0]}{'pm'[s2 < 0]}"
                near = [m for d in (1, -1, 2, -2, 3, -3) if (m := at(i + s1 + d)) not in (None, start, gold, answer)][0]
                others = random.Random(key).sample([m for m in members if m not in (start, gold, answer, near)], 2)
                q = f"{order}which {noun} {verb(s2)} the {noun} that {verb(s1)} {start}?"
                found.append(dict(kind=kind, key=key, start=start, gold=gold, answer=answer, near=near, others=others,
                                  text={"chat": f"{cap(q)} Answer in one word.", "qa": f"Q: {cap(q)}\nA:", "fact": "Fact: " + cap(f"{order}the {noun} that {verb(s2)} the {noun} that {verb(s1)} {start} is")},
                                  hop=answer_prompt(cap(f"{order}which {noun} {verb(s1)} {start}? Answer in one word."))))
    chains += random.Random(kind).sample(found, min(PER_KIND, len(found)))
cands = [c | dict(render=r, family=f"sc-{r}", id=f"e78-{r}-{c['key']}", prompt=c["text"][r], model_input=chat(c["text"][r]) if r == "chat" else c["text"][r]) for c in chains for r in ("chat", "fact", "qa")]
for c in cands: c["ask"] = c["model_input"] + "<|content_text|>" * (c["render"] == "chat")
print(f"{cyan}{len(chains)} chains, {len(cands)} candidates{endc}", dict(Counter(c["kind"] for c in chains)))

#%% the gate on NDIF
asks = list(dict.fromkeys([c["ask"] for c in cands] + [c["hop"] for c in cands]))
reply = dict(zip(asks, gen_cached(asks, "runs/e78/chains_gate.json", max_new_tokens=12, do_sample=False)))
digits = {w: str(i + 1) for i, w in enumerate(LISTS["numword"][0])}
starts = lambda ask, w: bool(says(reply[ask].strip().split("\n")[0], f"{w}|{digits[w]}" if w in digits else w, first=True))
rows = []
for kind in KINDS:
    for r in ("chat", "fact", "qa"):
        group = [c for c in cands if c["kind"] == kind and c["render"] == r]
        passed = [c for c in group if starts(c["hop"], c["gold"]) and starts(c["ask"], c["answer"])]
        print(f"{gray}{kind:8s} {r:5s} {len(group)} candidates, {len(passed)} pass, {min(CAP, len(passed))} kept{endc}")
        for c in passed[:CAP]:
            rows.append(question_row(c["id"], c["family"], kind, c["prompt"], c["model_input"], c["gold"], c["answer"], [c["answer"], c["near"], *c["others"]], TASK[c["family"]], RULES,
                                     source="e78", reply=reply[c["ask"]], render=r, start=c["start"]))
fresh = write_questions("data/e78_chain.jsonl", rows)
print(f"{green}data/e78_chain.jsonl: {len(fresh)} questions{endc}", dict(Counter(q["family"] for q in fresh.values())), dict(Counter(q["groups"]["kind"] for q in fresh.values())))
