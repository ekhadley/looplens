#%% E12: candidates for hidden dataset A, chat prompts with no '?' (interpretune's rule for a chat turn that is a statement followed by an instruction
# moved A and nothing else). Each family remakes local questions (data/clean.jsonl) in one chat shape with the same options:
#   imp   readout questions as instructions: "Name the sport that the athlete X plays. Answer in one word."
#   mlc   multilingual completions as the user's turn: "Der Monat nach September ist"
#   typc  typo sentences as the user's turn
#   mhc   two-hop completions as the user's turn: "Fact: The currency used in the country whose capital is Paris is the"
#   stc   two-hop completions as an instruction: "Complete the sentence with one word: The currency ... is the"
# Every question is kept, with gate = whether the model's 8-token chat reply names the answer (or, for mlc, the English intermediate).
import random
import re

from mechtools import *

from utils import chat, answer_prompt, gen_cached, says, question_row, write_questions, harvest_questions, data

IMPERATIVE = [  # (pattern on the readout prompt, its instruction form)
    (r"What sport does the athlete (.+) play\? Answer in one word\.", r"Name the sport that the athlete \1 plays. Answer in one word."),
    (r"In which country is (.+)\? Answer in one word\.", r"Name the country where \1 is. Answer in one word."),
    (r"Which instrument is the musician (.+) famous for playing\? Answer in one word\.", r"Name the instrument that the musician \1 is famous for playing. Answer in one word."),
    (r"What is (\d+ [-+*/] \d+)\? Answer in one word\.", r"Give the result of \1. Answer in one word."),
    (r"What is the (day|month) (after|before) (\w+)\? Answer in one word\.", r"Name the \1 \2 \3. Answer in one word."),
]
def imperative(prompt):
    for pattern, form in IMPERATIVE:
        if re.fullmatch(pattern, prompt):
            return re.sub(pattern, form, prompt)
    raise ValueError(prompt)

clean = data.read_questions("data/clean.jsonl")
pools = {
    "imp": [q for q in clean.values() if q["family"] == "readout"],
    "mlc": [q for q in clean.values() if q["family"] == "multilingual"],
    "typc": [q for q in clean.values() if q["family"] == "typo"],
    "mhc": [q for q in clean.values() if q["family"] == "multihop" and q["source"] != "new"],
}
pools["stc"] = pools["mhc"]
cands = []
for fam, pool in pools.items():
    for q in random.Random(fam).sample(pool, min(100, len(pool))):
        prompt = imperative(q["prompt"]) if fam == "imp" else "Complete the sentence with one word: " + q["prompt"].strip().removeprefix("Fact: ") if fam == "stc" else q["prompt"].strip()
        accept = q["answer"] + ("|" + q["intermediate"] if fam == "mlc" else "")
        cands.append((fam, q, prompt, accept))
print(Counter(f for f, *_ in cands))

#%% the gate, kept as a field rather than a filter
replies = gen_cached([answer_prompt(p) for _, _, p, _ in cands], "data/chatwrap_gate.json", max_new_tokens=8)
rows = [question_row(f"{fam}-{q['id']}", fam, q["groups"]["kind"], prompt, chat(prompt), q["intermediate"], q["answer"], [o for o in q["options"] if o != q["intermediate"]], task_type=q["task_type"], rules=q["rules"], gate=bool(says(reply, accept)), orig=q["id"])
        for (fam, q, prompt, accept), reply in zip(cands, replies)]
chatwrap = write_questions("data/chatwrap.jsonl", rows)
print({fam: f"{sum(r['gate'] for r in rows if r['family'] == fam)} of {sum(r['family'] == fam for r in rows)} gated" for fam in pools})

#%% harvest on NDIF into acts/cand
harvest_questions(list(chatwrap.values()), "acts/cand", per_request=16)
