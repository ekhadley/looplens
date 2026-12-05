#%% E13: which token of a chat prompt to read. Fixed lineups (nothing chosen on these questions) read at each chat-turn rule of onepos_judge.py, from runs/onepos_chat_votes_<set>.json, luna table.
# Rules: last (<|message_model|>), qmark (the last '?', else last), content (the user turn's last token), stmt (the end of the sentence before it, else content), before_stmt (the token before that).
import json
import sys
from collections import defaultdict

import numpy as np

from utils import load_set, stratum

RULES = ["last", "qmark", "content", "stmt", "before_stmt"]
LINEUPS = {
    "E10 sup": [("sup", v) for v in [4, 20, 24, 37, 43, 44, 45, 46]],
    "ink v1": [("ink", v) for v in [36, 43, 44, 45, 46]],
    "logit 44-47": [("logit", v) for v in [44, 45, 46, 47]],
    "jlens 43-47": [("jlens", v) for v in [43, 44, 45, 46, 47]],
    "top singles": [("sup", v) for v in [32, 33, 34, 35, 36]] + [("ink", v) for v in [43, 44, 45, 46]] + [("sup", 47)],  # E13's 10 best single lines at the last token on the test set
}

def group(set_name, q):
    """The row a question is reported in: the readout stratum for the test set, the family elsewhere, and the gate for chatwrap."""
    if set_name == "clean": return stratum(q) or q["family"]
    if set_name == "chatwrap": return f"{q['family']} {'gated' if q['gate'] else 'ungated'}"
    return q["family"]

def passes(V, gold, cols):
    """Pass per question: the gold option has strictly the most votes among the lines cols."""
    count = (V[:, cols, None] == np.arange(5)).sum(1)
    g = count[np.arange(len(gold)), gold].copy()
    count[np.arange(len(gold)), gold] = -1
    return g > count.max(1)

if __name__ == "__main__":
    for set_name in [a for a in sys.argv[1:] if a != "luna"]:
        saved = json.load(open(f"runs/onepos_chat_votes_{set_name}.json"))
        questions = load_set("all") if set_name == "clean" else {r["id"]: r for r in map(json.loads, open(f"data/{set_name}.jsonl"))}
        lines = [tuple(l) for l in saved["lines"]]
        V, qs = np.array(saved["V"]), [questions[i] for i in saved["ids"]]
        gold = np.array([q["options"].index(q["intermediate"]) for q in qs])
        groups = defaultdict(list)
        for a, q in enumerate(qs): groups[group(set_name, q)].append(a)
        print(f"\n{set_name}: pass rate per group, lineup and rule ({', '.join(RULES)}); last column: the best single line's gold-vote rate at each rule")
        for g, rows in sorted(groups.items()):
            rows = np.array(rows)
            print(f"  {g} ({len(rows)})")
            for name, lineup in LINEUPS.items():
                r = [passes(V[rows], gold[rows], [lines.index((s, v, rule)) for s, v in lineup]).mean() for rule in RULES]
                print(f"    {name:12s} " + "  ".join(f"{x:.2f}" for x in r))
            best = [max((V[rows, c] == gold[rows]).mean() for c, l in enumerate(lines) if l[2] == rule) for rule in RULES]
            print(f"    {'best single':12s} " + "  ".join(f"{x:.2f}" for x in best))

#%% `python onepos_chat.py luna`: pass rate per group of every gpt-6-luna run from `onepos_judge.py luna` (runs/onepos_luna_<set>_<lineup>_<rule>/).
if __name__ == "__main__" and sys.argv[1:] == ["luna"]:
    import glob
    for d in sorted(glob.glob("runs/onepos_luna_*")):
        set_name = d.split("_")[2]
        questions = load_set("all") if set_name == "clean" else {r["id"]: r for r in map(json.loads, open(f"data/{set_name}.jsonl"))}
        by = defaultdict(list)
        for r in map(json.loads, open(f"{d}/results.jsonl")):
            by[group(set_name, questions[r["id"]])].append(r["pass"])
        print(f"{d[5:]:44s} " + "  ".join(f"{g} {sum(v)}/{len(v)}" for g, v in sorted(by.items())))
