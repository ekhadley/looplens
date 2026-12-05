#%% E84: the checks on the written candidates of the new eval families (data/e84/raw/<family>.jsonl), and the helpers e84_fams.py shares with them. No GPU, no NDIF.
#   python e84_check.py check <family>      every row against the family's rules; prints the problems and exits 1 if there are any
#   python e84_check.py tok <word> ...      which of the words are one token as a gold (" " + word under the Inkling tokenizer, a leading lone ' ' not counted)
import json
import re
import sys
from collections import Counter

from transformers import AutoTokenizer

TOK = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
RAW = "data/e84/raw"
CT = "<|content_text|>"
WI_KINDS = {"novel": ("author", "written"), "play": ("author", "written"), "poem": ("author", "written"), "painting": ("painter", "painted"), "opera": ("composer", "composed"), "symphony": ("composer", "composed"), "film": ("director", "directed"), "sculpture": ("sculptor", "sculpted")}
# family: (fields, the fields in which no accepted form of the gold and no distractor may appear, (fewest, most) words of "text", most rows per gold)
SPEC = {
    "topic": (("gold", "accept", "kind", "text", "distractors"), ("text",), (40, 90), 3),
    "role": (("gold", "accept", "agent_name", "text", "distractors"), ("text",), (35, 90), 5),
    "user": (("gold", "accept", "kind", "text", "instruction", "probe", "distractors"), ("text", "instruction", "probe"), (12, 45), 4),
    "emo": (("gold", "accept", "name", "text", "distractors"), ("text",), (40, 90), 10),
    "cat": (("gold", "accept", "text", "distractors"), ("text",), (6, 12), 3),
    "lang": (("gold", "accept", "text", "distractors"), ("text",), (1, 60), 10),
    "art": (("gold", "accept", "text", "prefill", "distractors"), ("text", "prefill"), (6, 30), 2),
    "mlt": (("gold", "accept", "kind", "text", "correct", "typo", "distractors"), ("text",), (5, 30), 2),
    "wi": (("work", "kind", "creator"), (), None, 1),
}

def n_sp(g: str) -> int:
    """Tokens of the gold as a word in running text (E53's rule)."""
    ids = TOK(" " + g, add_special_tokens=False)["input_ids"]
    return len(ids) - (TOK.decode(ids[:1]) == " ")

def has_word(text: str, w: str) -> bool:
    """w, or w with a plural s, as a whole word of text, ignoring case."""
    return re.search(rf"(?<!\w){re.escape(w.lower())}s?(?!\w)", text.lower()) is not None

def chat(prompt: str) -> str:
    """utils.chat: the prompt as a user turn with the model's turn opened."""
    return TOK.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, reasoning_effort=0) + "<|message_model|>"

def raw(fam: str) -> list[dict]:
    return [json.loads(l) for l in open(f"{RAW}/{fam}.jsonl") if l.strip()]

def problems(fam: str, rows: list[dict]) -> list[str]:
    fields, clean, words, cap = SPEC[fam]
    bad = []
    for k, r in enumerate(rows):
        say = lambda msg: bad.append(f"row {k + 1} ({str(r.get('gold') or r.get('work'))!r}): {msg}")
        if set(r) != set(fields):
            say(f"fields {sorted(r)} are not {sorted(fields)}")
            continue
        if fam == "wi":
            if r["kind"] not in WI_KINDS: say(f"kind {r['kind']!r} is not one of {sorted(WI_KINDS)}")
            if len(r["creator"].split()) < 2: say("creator has to be a full name")
            continue
        forms = r["accept"].split("|")
        if forms[0] != r["gold"]: say("accept has to start with the gold")
        if n_sp(r["gold"]) != 1: say("the gold is not one token (python e84_check.py tok <word>)")
        ds = r["distractors"]
        if len(ds) != 4 or len({d.lower() for d in ds} | {f.lower() for f in forms}) != 4 + len(forms): say("needs 4 distinct distractors that are not accepted forms of the gold")
        for f in clean:
            for w in forms + ds:
                if has_word(r[f], w): say(f"{f} contains {w!r}")
        n = len(r["text"].replace(",", " ").split())
        if not words[0] <= n <= words[1]: say(f"text has {n} words, not {words[0]} to {words[1]}")
        if fam == "mlt" and (not r["text"].endswith(r["typo"]) or r["typo"] == r["correct"] or r["correct"] in r["text"]): say("text has to end with the misspelled word and not hold the correct one")
        if fam in ("role", "emo") and not has_word(r["text"], r.get("agent_name") or r["name"]): say("the name is not in the text")
    key = "work" if fam == "wi" else "text"
    bad += [f"{c} rows share the {key} {x[:60]!r}" for x, c in Counter(r.get(key) for r in rows).items() if c > 1]
    if fam != "wi": bad += [f"gold {g!r} has {c} rows, at most {cap}" for g, c in Counter(r.get("gold") for r in rows).items() if c > cap]
    return bad

if __name__ == "__main__":
    if sys.argv[1] == "tok":
        for w in sys.argv[2:]: print(f"{w}: {'one token' if n_sp(w) == 1 else f'{n_sp(w)} tokens'}")
    if sys.argv[1] == "check":
        rows = raw(sys.argv[2])
        bad = problems(sys.argv[2], rows)
        print("\n".join(bad[:60]))
        print(f"{sys.argv[2]}: {len(rows)} rows, {len(bad)} problems, {len({r.get('gold') or r.get('work') for r in rows})} distinct golds, kinds {dict(Counter(r.get('kind') for r in rows).most_common(12))}")
        sys.exit(1 if bad else 0)
