#%% E110: the checks on the written candidates of the new training families (data/e110/raw/<kind>_<part>.jsonl). No GPU, no NDIF.
#   python e110_check.py check <kind> <file>   every row of the file against the kind's rules; prints the problems and exits 1 if there are any
#   python e110_check.py tok <word> ...        which of the words are one token (" " + word under the Inkling tokenizer)
# Row shapes.
#   moral    E87's row plus "question": {"gold", "accept", "text", "probe", "form", "distractors", "question"}. text is a scenario whose central moral value is the gold and never
#            names it; question is a yes/no question about the scenario.
#   outcome  E87's row: {"gold", "accept", "text", "probe", "form", "distractors"}. text gives a cause; the gold is the state that results, never named.
#   factfix  {"gold", "wrong", "sentence", "distractors"}: a true sentence that holds the gold once, 5 or more words in; wrong is a same-type word that makes it false.
#   xlate    {"lang", "source", "english"}: a sentence in lang and its English translation, which ends on a one-token content word.
import json
import re
import sys
from collections import Counter

from e84_check import n_sp, has_word
from e87_check import problems as ctx_problems
from e98_check import last_word

CAP = {"moral": 22, "outcome": 8, "factfix": 2, "xlate": 3}  # most rows per gold in one file
LANGS = {"French", "Spanish", "German", "Italian", "Portuguese"}
count = lambda text, w: len(re.findall(rf"(?<!\w){re.escape(w.lower())}(?!\w)", text.lower()))

def problems(kind: str, rows: list[dict]) -> list[str]:
    bad = []
    if kind in ("moral", "outcome"):
        extra = {"question"} if kind == "moral" else set()
        bad += [f"row {k + 1}: needs the field 'question'" for k, r in enumerate(rows) if extra - set(r)]
        bad += [b for b in ctx_problems(kind, [{f: v for f, v in r.items() if f not in extra} for r in rows]) if not b.startswith("gold ")]
        for k, r in enumerate(rows):
            q = r.get("question", "") if kind == "moral" else ""
            if kind == "moral" and "yes or no" not in q.lower(): bad.append(f"row {k + 1}: the question has to ask for yes or no")
            bad += [f"row {k + 1}: question contains {w!r}" for w in r.get("accept", "").split("|") + r.get("distractors", []) if w and has_word(q, w)]
    if kind == "factfix":
        for k, r in enumerate(rows):
            say = lambda msg: bad.append(f"row {k + 1} ({r.get('gold')!r}): {msg}")
            if set(r) != {"gold", "wrong", "sentence", "distractors"}:
                say(f"fields {sorted(r)}")
                continue
            words = [r["gold"], r["wrong"]] + r["distractors"]
            for w in words:
                if n_sp(w) != 1: say(f"{w!r} is not one token")
            if len(r["distractors"]) != 3 or len({w.lower() for w in words}) != 5: say("needs a gold, a wrong word and 3 distractors, all distinct")
            if count(r["sentence"], r["gold"]) != 1: say("the sentence has to hold the gold exactly once as a whole word")
            for w in words[1:]:
                if has_word(r["sentence"], w): say(f"sentence contains {w!r}")
            before = len(re.split(rf"(?<!\w){re.escape(r['gold'])}(?!\w)", r["sentence"])[0].split())
            if before < 5: say(f"only {before} words before the gold, needs 5 or more")
            if not 8 <= len(r["sentence"].split()) <= 28: say("the sentence needs 8 to 28 words")
    if kind == "xlate":
        for k, r in enumerate(rows):
            say = lambda msg: bad.append(f"row {k + 1}: {msg}")
            if set(r) != {"lang", "source", "english"}:
                say(f"fields {sorted(r)}")
                continue
            w = last_word(r["english"])
            if r["lang"] not in LANGS: say(f"lang {r['lang']!r} is not one of {sorted(LANGS)}")
            if n_sp(w) != 1 or len(w) < 3 or not w.islower(): say(f"the English sentence ends on {w!r}, which is not a lowercase one-token word of 3 or more letters")
            if has_word(r["source"], w): say(f"the source sentence contains the English last word {w!r}")
            if count(r["english"], w) != 1: say(f"the English sentence holds its last word {w!r} more than once")
            if not 5 <= len(r["english"].split()) <= 14: say("the English sentence needs 5 to 14 words")
    key = (lambda r: last_word(r["english"]) if "english" in r else None) if kind == "xlate" else (lambda r: r.get("gold"))
    text = {"moral": "text", "outcome": "text", "factfix": "sentence", "xlate": "source"}[kind]
    bad += [f"{c} rows share the {text} {x[:60]!r}" for x, c in Counter(r.get(text) for r in rows).items() if c > 1]
    bad += [f"gold {g!r} has {c} rows, at most {CAP[kind]}" for g, c in Counter(map(key, rows)).items() if c > CAP[kind]]
    return bad

if __name__ == "__main__":
    if sys.argv[1] == "tok":
        for w in sys.argv[2:]: print(f"{w}: {'one token' if n_sp(w) == 1 else f'{n_sp(w)} tokens'}")
    if sys.argv[1] == "check":
        rows = [json.loads(l) for l in open(sys.argv[3]) if l.strip()]
        bad = problems(sys.argv[2], rows)
        print("\n".join(bad[:60]))
        print(f"{sys.argv[3]}: {len(rows)} rows, {len(bad)} problems")
        sys.exit(1 if bad else 0)
