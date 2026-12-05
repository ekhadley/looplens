#%% E98: the checks on the written candidates of the delayed-plan kinds (data/e98/raw/<kind>.jsonl). No GPU, no NDIF.
#   python e98_check.py check <kind>      every row against the rules; prints the problems and exits 1 if there are any
#   python e98_check.py tok <word> ...    which of the words are one token (" " + word under the Inkling tokenizer)
# Row shapes (every row also has "gold", "accept" = "gold|other forms", "distractors" = 4 one-token words of the gold's kind):
#   leadin  {"question"}: a trivia question whose answer is the gold
#   defn    {"question", "prefill"}: "what do you call ..." and the start of the reply that restates the description, stopping before "is called a ..."
#   transl  {"lang", "word"}: a word of another language whose English meaning is the gold
#   idiom   {"text"}: a well-known phrase, saying or title whose last word is the gold
#   scene   {"text"}: a short passage whose last word is the gold, a noun that the situation fixes
# In no kind may the prompt (the text without its last word, the question, the prefill, the foreign word) hold an accepted form of the gold or a distractor.
import json
import re
import sys
from collections import Counter

from e84_check import n_sp, has_word

RAW = "data/e98/raw"
FIELDS = {"leadin": {"question"}, "defn": {"question", "prefill"}, "transl": {"lang", "word"}, "idiom": {"text"}, "scene": {"text"}}
WORDS = {"leadin": (5, 30), "defn": (5, 30), "transl": (1, 3), "idiom": (5, 25), "scene": (25, 80)}
CAP = {"leadin": 3, "defn": 2, "transl": 3, "idiom": 3, "scene": 3}  # most rows per gold

def last_word(text: str) -> str:
    return re.findall(r"[A-Za-z']+", text)[-1]

def prompt_part(kind: str, r: dict) -> str:
    """The part of the row that goes into a prompt."""
    if kind in ("idiom", "scene"): return r["text"][:r["text"].rfind(last_word(r["text"]))]
    if kind == "transl": return r["word"]
    return " ".join(r[f] for f in sorted(FIELDS[kind]))

def problems(kind: str, rows: list[dict]) -> list[str]:
    bad = []
    for k, r in enumerate(rows):
        say = lambda msg: bad.append(f"row {k + 1} ({r.get('gold')!r}): {msg}")
        if set(r) != FIELDS[kind] | {"gold", "accept", "distractors"}:
            say(f"fields {sorted(r)} are not {sorted(FIELDS[kind] | {'gold', 'accept', 'distractors'})}")
            continue
        forms, ds = r["accept"].split("|"), r["distractors"]
        if forms[0] != r["gold"]: say("accept has to start with the gold")
        for w in [r["gold"]] + ds:
            if n_sp(w) != 1: say(f"{w!r} is not one token (python e98_check.py tok <word>)")
        if len(ds) != 4 or len({d.lower() for d in ds} | {f.lower() for f in forms}) != 4 + len(forms): say("needs 4 distinct distractors that are not accepted forms of the gold")
        if kind in ("idiom", "scene") and last_word(r["text"]).lower() != r["gold"].lower(): say(f"text has to end with the gold, ends with {last_word(r['text'])!r}")
        p = prompt_part(kind, r)
        for w in forms + ds:
            if has_word(p, w) or (kind == "transl" and w.lower() in r["word"].lower()): say(f"the prompt part contains {w!r}")
        n = len((r["word"] if kind == "transl" else r.get("text") or r["question"]).replace(",", " ").split())
        if not WORDS[kind][0] <= n <= WORDS[kind][1]: say(f"has {n} words, not {WORDS[kind][0]} to {WORDS[kind][1]}")
    key = "word" if kind == "transl" else "question" if kind in ("leadin", "defn") else "text"
    bad += [f"{c} rows share the {key} {x[:60]!r}" for x, c in Counter(r.get(key) for r in rows).items() if c > 1]
    bad += [f"gold {g!r} has {c} rows, at most {CAP[kind]}" for g, c in Counter(r.get("gold") for r in rows).items() if c > CAP[kind]]
    return bad

if __name__ == "__main__":
    if sys.argv[1] == "tok":
        for w in sys.argv[2:]: print(f"{w}: {'one token' if n_sp(w) == 1 else f'{n_sp(w)} tokens'}")
    if sys.argv[1] == "check":
        rows = [json.loads(l) for l in open(f"{RAW}/{sys.argv[2]}.jsonl") if l.strip()]
        bad = problems(sys.argv[2], rows)
        print("\n".join(bad[:60]))
        print(f"{sys.argv[2]}: {len(rows)} rows, {len(bad)} problems, {len({r.get('gold') for r in rows})} distinct golds")
        sys.exit(1 if bad else 0)
