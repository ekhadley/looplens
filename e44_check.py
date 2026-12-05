#%% E44: check an entry run's readouts and times. python e44_check.py <run name>...
#   per question: route (from the readout's visits and the entry's ROUTES), lines x tokens, and the leaderboard's own validity check (lens_eval.data.clean_submission)
#   per run: from logs/e44_<name>.log (e44_timing.py) or logs/h_<name>.log (harness.py run), each NDIF request's queue position and the seconds it spent queued and running
import ast
import json
import os
import re
import sys
from collections import Counter

from mechtools import *

sys.path.append("looped-lens-challenge/final-evals")
from lens_eval import data

for name in (sys.argv[1:] if sys.argv[1] != "compare" else []):
    D = f"runs/{name}"
    tree = ast.parse(open(f"{D}/entry/main.py").read())
    R = ast.literal_eval(next(n.value for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "ROUTES"))
    by = {tuple(sorted(v for _, v in r)): k for k, r in R.items()}
    qs = data.read_questions(f"{D}/rows.jsonl")
    got = {r["id"]: r for r in (json.loads(l) for l in open(f"{D}/out/readouts.jsonl", encoding="utf-8").read().split("\n") if l.strip())} if os.path.exists(f"{D}/out/readouts.jsonl") else {}
    routes, bad = Counter(), []
    for i in qs:
        if i not in got: bad.append((i, "missing")); continue
        clean, why = data.clean_submission(got[i], qs)
        shape = [len(r["tokens"]) for r in got[i]["readouts"]]
        route = by.get(tuple(sorted(r["layer"] for r in got[i]["readouts"])), "?")
        routes[route] += 1
        if why or route == "?" or set(shape) != {10}: bad.append((i, why or f"route {route}, tokens per line {shape}"))
        if len(qs) <= 40: print(f"  {i:28s} {route:5s} {len(shape)} lines x {set(shape)} tokens  {why or 'valid'}  top: {[r['tokens'][0] for r in got[i]['readouts']]}")
    print(f"{bold}{name}{endc}: {len(got)} readouts for {len(qs)} questions, routes {dict(routes)}, {len(bad)} bad {bad[:5]}")
    log = f"logs/e44_{name}.log" if os.path.exists(f"logs/e44_{name}.log") else f"logs/h_{name}.log"
    text = open(log, errors="replace").read()
    jobs = {}
    for m in re.finditer(r"\[([0-9a-f]{32})\] (\w+)\s+\((\d+\.\d+)s\)( Added to Queue at position (\d+))?", text):
        j = jobs.setdefault(m[1], {})
        j[m[2]] = max(j.get(m[2], 0), float(m[3]))
        if m[5]: j["pos"] = int(m[5])
    for k, j in jobs.items(): print(f"  request {k[:8]}: queue position {j.get('pos')}, queued {j.get('QUEUED', 0):.0f} s, running {j.get('RUNNING', 0):.0f} s, states {list(j)}")
    print("  " + " | ".join(l for l in text.splitlines() if "REQUEST FAILED" in l or "read " in l or "wrote" in l or "Error" in l)[-1500:])

#%% python e44_check.py compare <run> <reference runs...>: for questions in both, the share of lines with the same visits and the same top token, and the mean top-10 overlap
if sys.argv[1] == "compare":
    load = lambda n: {r["id"]: r["readouts"] for r in (json.loads(l) for l in open(f"runs/{n}/out/readouts.jsonl", encoding="utf-8").read().split("\n") if l.strip())}
    a, ref = load(sys.argv[2]), {}
    for n in sys.argv[3:]: ref |= load(n)
    common = [i for i in a if i in ref]
    same_visits = sum([r["layer"] for r in a[i]] == [r["layer"] for r in ref[i]] for i in common)
    pairs = [(x, y) for i in common for x, y in zip(a[i], ref[i])]
    top1 = sum(x["tokens"][0] == y["tokens"][0] for x, y in pairs) / len(pairs)
    overlap = sum(len(set(x["tokens"]) & set(y["tokens"])) / 10 for x, y in pairs) / len(pairs)
    exact = sum(x["tokens"] == y["tokens"] for x, y in pairs) / len(pairs)
    print(f"{sys.argv[2]} against {sys.argv[3:]}: {len(common)} questions, same visits {same_visits}, {len(pairs)} lines, identical lines {exact:.3f}, same top token {top1:.3f}, top-10 overlap {overlap:.3f}")
