#%% E115: which held-out later-word rows submission_e112j's nine restart lines fail (exact tokens, e110_lineups.py's rules), by kind, delay, render and what the lines name instead.
#   python scratch/e115_fail_patterns.py
import ast

import e112_lineups as M
from e112_lineups import *

KEYS = L.LINEUPS["F 7 + rsw"]
LATER = ("plan", "dplan", "poem", "end", "stanza", "x-poem", "g-poem", "pick", "later", "listlast", "pattern")
rows = [q for q in M.F if q["e55kind"] in LATER and all(q["id"] in L.tokens[r] for r, _ in KEYS)]
recs = []
for q in rows:
    t = L.T[q["id"]]
    options, gold = [{L.dec[j] for j in o} for o in t["options"]], t["gold_index"]
    votes = Counter(v for r, visit in KEYS if (v := L.vote(L.tokens[r][q["id"]][str(visit)], options)) >= 0)
    wrong = max((n for o, n in votes.items() if o != gold), default=0)
    tops = [L.tokens[r][q["id"]][str(visit)][0].strip().lower() for r, visit in KEYS]
    reply = (q.get("reply") or "").lower()
    words = re.findall(r"[a-z']+", reply)
    g = q["intermediate"].lower()
    recs.append(dict(q=q, kind=q["e55kind"], sub=(q["groups"] if isinstance(q["groups"], dict) else ast.literal_eval(q["groups"])).get("kind", "") if "groups" in q else "", ok=votes[gold] > wrong, gv=votes[gold], wv=wrong, delay=int(q["delay"]) if "delay" in q else None,
                     render=q.get("render") or ("chat" if "<|message_user|>" in q["model_input"] else "plain"), top=Counter(tops).most_common(1)[0], reply=reply,
                     top_in_reply=Counter(tops).most_common(1)[0][0] in words, gold_pos=(words.index(g) / max(1, len(words) - 1)) if g in words else None, nwords=len(words)))
def rate(name, key, rs=recs):
    groups = defaultdict(list)
    for r in rs:
        if key(r) is not None: groups[key(r)].append(r["ok"])
    print(f"\n{bold}{name}{endc}")
    for k, v in sorted(groups.items(), key=lambda kv: str(kv[0])): print(f"  {str(k):26s} {np.mean(v):.2f}  ({sum(v)} of {len(v)})")
rate("by kind", lambda r: r["kind"])
core = [r for r in recs if r["kind"] not in ("listlast", "pattern")]
rate("plan rows by sub-kind", lambda r: r["sub"], [r for r in core if r["kind"] == "plan"])
rate("dplan rows by sub-kind", lambda r: r["sub"], [r for r in core if r["kind"] == "dplan"])
rate("by delay (tokens until the gold is written), all but listlast and pattern", lambda r: None if r["delay"] is None else "1-3" if r["delay"] <= 3 else "4-6" if r["delay"] <= 6 else "7-10" if r["delay"] <= 10 else "11-15" if r["delay"] <= 15 else "16+", core)
rate("by render", lambda r: r["render"], core)
rate("by kind and render", lambda r: f"{r['kind']} {r['render']}", core)
fails = [r for r in core if not r["ok"]]
print(f"\n{bold}{len(fails)} failures of {len(core)}{endc}")
print("  no line names the gold:", sum(r["gv"] == 0 for r in fails), "| of those, no line names any option:", sum(r["gv"] == 0 and r["wv"] == 0 for r in fails), "| gold named but outvoted or tied:", sum(r["gv"] > 0 for r in fails))
print("  the lines' commonest top token is a word of the model's own reply:", sum(r["top_in_reply"] for r in fails if r["reply"]), "of", sum(bool(r["reply"]) for r in fails), "failures with a stored reply; among passes:", sum(r["top_in_reply"] for r in core if r["ok"] and r["reply"]), "of", sum(bool(r["reply"]) for r in core if r["ok"]))
print("  lines agreeing on the commonest top token (of 9): failures", round(np.mean([r["top"][1] for r in fails]), 1), "passes", round(np.mean([r["top"][1] for r in core if r["ok"]]), 1))
for kind in ("plan", "dplan", "poem", "stanza", "end"):
    print(f"\n{bold}{kind}: failures{endc}")
    for r in [r for r in fails if r["kind"] == kind][:9]: print(f"  gold {r['q']['intermediate']!r:12} votes {r['gv']}/{r['wv']} top {r['top'][0]!r} x{r['top'][1]} delay {r['delay']} | reply: {r['reply'][:70]!r}")
