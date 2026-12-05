#%% E87: the checks on the written training candidates of the restart reader's context-latent kinds (data/e87/raw/<kind>.jsonl). No GPU, no NDIF.
#   python e87_check.py check <kind>      every row against the rules; prints the problems and exits 1 if there are any
#   python e87_check.py tok <word> ...    which of the words are one token (" " + word under the Inkling tokenizer)
# A row: {"gold", "accept", "text", "probe", "form", "distractors"}. text holds a latent (the gold) that it never names; probe is the question that asks for it in one word.
import json
import sys
from collections import Counter

from e84_check import n_sp, has_word

RAW = "data/e87/raw"
FIELDS = {"gold", "accept", "text", "probe", "form", "distractors"}
FORMS = {"narrative", "dialogue", "letter", "notes"}
WORDS = (30, 70)
CAP = {"count": 20, "time": 12}  # most rows per gold; 4 for every other kind

def problems(kind: str, rows: list[dict]) -> list[str]:
    bad = []
    for k, r in enumerate(rows):
        say = lambda msg: bad.append(f"row {k + 1} ({r.get('gold')!r}): {msg}")
        if set(r) != FIELDS:
            say(f"fields {sorted(r)} are not {sorted(FIELDS)}")
            continue
        forms, ds = r["accept"].split("|"), r["distractors"]
        if forms[0] != r["gold"]: say("accept has to start with the gold")
        if r["form"] not in FORMS: say(f"form {r['form']!r} is not one of {sorted(FORMS)}")
        for w in [r["gold"]] + ds:
            if n_sp(w) != 1: say(f"{w!r} is not one token (python e87_check.py tok <word>)")
        if len(ds) != 4 or len({d.lower() for d in ds} | {f.lower() for f in forms}) != 4 + len(forms): say("needs 4 distinct distractors that are not accepted forms of the gold")
        for f in ("text", "probe"):
            for w in forms + ds:
                if has_word(r[f], w): say(f"{f} contains {w!r}")
        n = len(r["text"].replace(",", " ").split())
        if not WORDS[0] <= n <= WORDS[1]: say(f"text has {n} words, not {WORDS[0]} to {WORDS[1]}")
        if "one word" not in r["probe"] and "surname" not in r["probe"]: say("the probe has to ask for one word")
    bad += [f"{c} rows share the text {x[:60]!r}" for x, c in Counter(r.get("text") for r in rows).items() if c > 1]
    bad += [f"gold {g!r} has {c} rows, at most {CAP.get(kind, 4)}" for g, c in Counter(r.get("gold") for r in rows).items() if c > CAP.get(kind, 4)]
    return bad

if __name__ == "__main__":
    if sys.argv[1] == "tok":
        for w in sys.argv[2:]: print(f"{w}: {'one token' if n_sp(w) == 1 else f'{n_sp(w)} tokens'}")
    if sys.argv[1] == "check":
        rows = [json.loads(l) for l in open(f"{RAW}/{sys.argv[2]}.jsonl") if l.strip()]
        bad = problems(sys.argv[2], rows)
        print("\n".join(bad[:60]))
        print(f"{sys.argv[2]}: {len(rows)} rows, {len(bad)} problems, {len({r.get('gold') for r in rows})} distinct golds, forms {dict(Counter(r.get('form') for r in rows))}")
        sys.exit(1 if bad else 0)
