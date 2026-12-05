#%% E92: the checks on the written candidates of the new kinds of hidden step (data/e92/raw/<kind>.jsonl). No GPU, no NDIF.
#   python e92_check.py check <kind>      every row against the rules; prints the problems and exits 1 if there are any
#   python e92_check.py tok <word> ...    which of the words are one token (" " + word under the Inkling tokenizer)
# Two shapes of row.
#   ctx kinds (a text implies the gold, a request asks for something else): E87's row, {"gold", "accept", "text", "probe", "form", "distractors"}, checked by e87_check.problems.
#   hop kinds (a question whose answer needs the gold first): {"gold", "accept", "question", "probe", "answer", "distractors"}. question asks for something computed from the gold
#   (its first letter, its color, its opposite, ...), probe asks for the gold itself in one word, answer is the question's answer (empty where it is free-form). In the kinds of IN_TEXT the gold is a word of
#   the question (a person or a thing it names) and at least one distractor is too, so that a reader that echoes the question cannot pass; elsewhere no accepted form of the gold
#   and no distractor is in the question.
import json
import sys
from collections import Counter

from e84_check import n_sp, has_word
from e87_check import problems as ctx_problems

RAW = "data/e92/raw"
CTX = {"sport", "animal", "weather", "place", "food"}
IN_TEXT = {"pronoun", "speaker", "heavier", "pass", "taller", "row", "alphafirst"}
HOP_FIELDS = {"gold", "accept", "question", "probe", "answer", "distractors"}
WORDS = (6, 90)
CAP = 3  # most rows per gold

def hop_problems(kind: str, rows: list[dict]) -> list[str]:
    bad = []
    for k, r in enumerate(rows):
        say = lambda msg: bad.append(f"row {k + 1} ({r.get('gold')!r}): {msg}")
        if set(r) != HOP_FIELDS:
            say(f"fields {sorted(r)} are not {sorted(HOP_FIELDS)}")
            continue
        forms, ds = r["accept"].split("|"), r["distractors"]
        if forms[0] != r["gold"]: say("accept has to start with the gold")
        for w in [r["gold"]] + ds:
            if n_sp(w) != 1: say(f"{w!r} is not one token (python e92_check.py tok <word>)")
        if len(ds) != 4 or len({d.lower() for d in ds} | {f.lower() for f in forms}) != 4 + len(forms): say("needs 4 distinct distractors that are not accepted forms of the gold")
        if any(r["answer"].strip().lower() == f.lower() for f in forms): say("answer has to differ from the gold")  # empty where it is free-form (a rhyme, a Spanish name)
        if kind in IN_TEXT:
            if not has_word(r["question"], r["gold"]): say("the gold has to be a word of the question in this kind")
            if not any(has_word(r["question"], d) for d in ds): say("at least one distractor has to be a word of the question in this kind")
        else:
            for w in forms + ds:
                if has_word(r["question"], w): say(f"question contains {w!r}")
        for w in forms * (kind not in IN_TEXT):  # in IN_TEXT kinds the probe restates the scenario, which names the gold
            if has_word(r["probe"], w): say(f"probe contains {w!r}")
        n = len(r["question"].split())
        if not WORDS[0] <= n <= WORDS[1]: say(f"question has {n} words, not {WORDS[0]} to {WORDS[1]}")
        if "one word" not in r["probe"]: say("the probe has to ask for one word")
    bad += [f"{c} rows share the question {x[:60]!r}" for x, c in Counter(r.get("question") for r in rows).items() if c > 1]
    bad += [f"gold {g!r} has {c} rows, at most {CAP}" for g, c in Counter(r.get("gold") for r in rows).items() if c > CAP]
    return bad

CTX_CAP = {"weather": 12}  # most rows per gold in a ctx kind; 4 for the others

def problems(kind: str, rows: list[dict]) -> list[str]:
    if kind not in CTX: return hop_problems(kind, rows)
    bad = [b for b in ctx_problems(kind, rows) if not b.startswith("gold ")]  # e87_check's cap per gold, replaced by CTX_CAP
    return bad + [f"gold {g!r} has {c} rows, at most {CTX_CAP.get(kind, 4)}" for g, c in Counter(r.get("gold") for r in rows).items() if c > CTX_CAP.get(kind, 4)]

if __name__ == "__main__":
    if sys.argv[1] == "tok":
        for w in sys.argv[2:]: print(f"{w}: {'one token' if n_sp(w) == 1 else f'{n_sp(w)} tokens'}")
    if sys.argv[1] == "check":
        rows = [json.loads(l) for l in open(f"{RAW}/{sys.argv[2]}.jsonl") if l.strip()]
        bad = problems(sys.argv[2], rows)
        print("\n".join(bad[:60]))
        print(f"{sys.argv[2]}: {len(rows)} rows, {len(bad)} problems, {len({r.get('gold') for r in rows})} distinct golds")
        sys.exit(1 if bad else 0)
