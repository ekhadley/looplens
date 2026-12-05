#%% E52: v7's read-position rules (looped-lens-challenge/submission_v7/main.py, read_ids) applied offline: where each fires, and the broad renders in the other chat endings.
#   python e52_rules.py renders   data/e52_render.jsonl: broad's 268 questions in three endings (family br-a, br-b, br-c)
#   python e52_rules.py fires     which rule v7 applies to each question of every local set, against v5's position, per set and family
import ast
import json
import sys
from collections import Counter

from transformers import AutoTokenizer

from mechtools import *

ENTRY = "looped-lens-challenge/submission_v7/main.py"
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
REPLY, TEXT, END, USER = (tok.convert_tokens_to_ids(x) for x in ("<|message_model|>", "<|content_text|>", "<|end_message|>", "<|message_user|>"))
OPENERS = set(tok.convert_tokens_to_ids(["<|message_system|>", "<|message_user|>", "<|message_model|>", "<|message_tool|>"]))
NOTURN_APPEND, tokenizer = True, tok
exec(ast.unparse(next(n for n in ast.parse(open(ENTRY).read()).body if isinstance(n, ast.FunctionDef) and n.name == "read_ids")))  # the entry's own read_ids

def rule(ids: list[int]) -> str:
    """Which of v7's rules sets the position: chat (ends <|message_model|>), open (ends <|message_model|><|content_text|>), noturn, wordstart, last."""
    run, chat = read_ids(ids)
    if ids[-1] == REPLY: return "chat"
    if chat: return "open" if run == ids else "noturn"
    return "last" if run == ids else "wordstart"

SETS = {"clean": "data/clean.jsonl", "cand": "data/cand.jsonl", "cand2": "data/cand2.jsonl", "shift": "data/shift.jsonl", "broad": "data/broad.jsonl", "arith2": "data/arith2.jsonl", "arith2b": "data/arith2b.jsonl",
        "e44A": "runs/e44_sets/A.jsonl", "e44B": "runs/e44_sets/B.jsonl", "e44C": "runs/e44_sets/C.jsonl", "e44odd": "runs/e44_sets/odd.jsonl", "render": "data/e52_render.jsonl"}

if sys.argv[1] == "renders":
    out = []
    for q in map(json.loads, open("data/broad.jsonl")):
        m = q["model_input"]
        assert m.endswith("<|message_model|>")
        base = {k: v for k, v in q.items() if k not in ("read_position", "read_token")}
        for fam, mi in [("br-a", m + "<|content_text|>"), ("br-b", m.removesuffix("<|message_model|>")), ("br-c", m + "<|content_text|>The answer is")]:
            out.append(base | {"id": f"{q['id']}~{fam}", "family": fam, "model_input": mi})
    with open("data/e52_render.jsonl", "w") as f: f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in out)
    print(f"{green}data/e52_render.jsonl: {len(out)} rows{endc}")

if sys.argv[1] == "fires":
    for s, path in SETS.items():
        c = Counter((q["family"], rule(tok(q["model_input"], add_special_tokens=False)["input_ids"])) for q in map(json.loads, open(path)))
        fams = dict.fromkeys(f for f, _ in c)
        print(f"{purple}{s}{endc}: " + "; ".join(f"{f} " + " ".join(f"{r} {n}" for (g, r), n in sorted(c.items()) if g == f) for f in fams))
