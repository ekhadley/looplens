#%% E40: run a real entry folder's main.py on NDIF on any question file, and judge its readouts with gpt-6-luna, family by family. Everything for one run is in runs/<name>/.
#   python harness.py make <name> <data file> [families...]   runs/<name>/questions.jsonl, what the entry is given (id, prompt, model_input, read_position, read_token at the last token),
#                                                              and rows.jsonl, the full rows, for the judge
#   python harness.py run <name> <entry folder>                snapshots the entry to runs/<name>/entry/ (md5s and start time in entry.json) and runs its main.py there as the leaderboard
#                                                              does, as systemd unit ll-s2-h-<name>, log logs/h_<name>.log; readouts in runs/<name>/out/readouts.jsonl
#   python harness.py judge <name>                             gpt-6-luna on the whole readout (judge_calls, results, score_card in runs/<name>/), and runs/<name>/table.jsonl: one row per
#                                                              question with id, family, its groups fields, route, status, pass, votes. Prints pass counts per family, route and kind.
#   python harness.py look <name> <family> [n]                 the family's failing questions: what each line's top token is (votes gold or a distractor, else the final answer, a word
#                                                              of the prompt, no letters or digits, other), the commonest such tokens, and n examples with each line's top 5 tokens
# A question's route is the entry's ROUTES entry (in its main.py) whose visits are the visits of its readout.
import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict

from transformers import AutoTokenizer

from mechtools import *

sys.path.append("looped-lens-challenge/final-evals")  # the leaderboard's own scoring code
from lens_eval import data
from lens_eval.run import evaluate

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = f"{ROOT}/looped-lens-challenge/.venv/bin/python"  # the leaderboard's environment (nnsight 0.8.3)
PUBLIC = ("id", "prompt", "model_input", "read_position", "read_token")  # what the leaderboard gives an entry
STAGE, NAME = sys.argv[1], sys.argv[2]
D = f"{ROOT}/runs/{NAME}"

def routes() -> dict:
    """{frozenset of visits: route name} from the snapshot's ROUTES, or {} for an entry with none."""
    tree = ast.parse(open(f"{D}/entry/main.py").read())
    node = next((n.value for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "ROUTES"), None)
    R = ast.literal_eval(node) if node else {}
    by = {frozenset(v for _, v in r): name for name, r in R.items()}
    assert len(by) == len(R), f"two routes read the same visits: {R}"
    return by

if STAGE == "make":
    tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
    fams = sys.argv[4:]
    rows = [q for q in map(json.loads, open(sys.argv[3])) if not fams or q["family"] in fams]
    assert rows, "no rows"
    for q in rows:
        ids = tok(q["model_input"], add_special_tokens=False)["input_ids"]
        read = {"read_position": len(ids) - 1, "read_token": tok.decode([ids[-1]]) or tok.convert_ids_to_tokens(ids[-1])}  # as the entry's questions.py decodes it
        assert all(q.get(k, v) == v for k, v in read.items()), f"{q['id']}: the row's read_position is not the last token"
        q |= read
    os.makedirs(D)
    with open(f"{D}/rows.jsonl", "w") as f: f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in rows)
    with open(f"{D}/questions.jsonl", "w") as f: f.writelines(json.dumps({k: q[k] for k in PUBLIC}, ensure_ascii=False) + "\n" for q in rows)
    data.read_questions(f"{D}/rows.jsonl")  # the judge's checks: unique ids, gold among the options, task_type and rules
    print(f"{green}{D}: {len(rows)} questions from {sys.argv[3]}, {dict(Counter(q['family'] for q in rows))}{endc}")

if STAGE == "run":
    entry, unit, log = os.path.abspath(sys.argv[3]), f"ll-s2-h-{NAME}", f"{ROOT}/logs/h_{NAME}.log"
    assert os.path.exists(f"{D}/questions.jsonl") and not os.path.exists(f"{D}/entry"), f"{D}: make it first, and remove entry/ and out/ to rerun"
    shutil.copytree(entry, f"{D}/entry", ignore=shutil.ignore_patterns("__pycache__"))
    md5 = {f: hashlib.md5(open(f"{D}/entry/{f}", "rb").read()).hexdigest() for f in sorted(os.listdir(f"{D}/entry")) if f.endswith(".py")}
    json.dump({"entry": entry, "md5": md5, "unit": unit, "log": log, "started": time.time()}, open(f"{D}/entry.json", "w"), indent=1)
    os.makedirs(f"{D}/out")
    env = f"DATASET_NAME={NAME} DATASET_PATH={D} OUTPUT_DIR={D}/out MODEL_ID=thinkingmachines/Inkling-2-Mini NDIF_HOST=https://api.ndif.us PYTHONUNBUFFERED=1"
    cmd = f"set -a; . /home/ek/.env; set +a; export NDIF_API_KEY=$NDIF_KEY; {env} {PY} main.py > {log} 2>&1"
    subprocess.run(["systemd-run", "--user", f"--unit={unit}", f"--working-directory={D}/entry", "sh", "-c", cmd], check=True)
    print(f"{green}{unit}: {entry} (snapshot {D}/entry, md5 {md5}) on {D}/questions.jsonl, log {log}{endc}")

if STAGE == "judge":
    qs = data.read_questions(f"{D}/rows.jsonl")
    got = {r["id"]: r["readouts"] for r in map(json.loads, open(f"{D}/out/readouts.jsonl"))}
    assert set(got) == set(qs), f"{len(got)} readouts for {len(qs)} questions"
    meta, by = json.load(open(f"{D}/entry.json")), routes()
    secs = os.path.getmtime(f"{D}/out/readouts.jsonl") - meta["started"]
    card = evaluate([{"id": i, "readouts": got[i]} for i in qs], name=NAME, model="gpt-6-luna", questions=qs, out_dir=D)
    table = []
    for r in map(json.loads, open(f"{D}/results.jsonl")):
        g = qs[r["id"]].get("groups", {})
        assert not set(g) & {"id", "family", "route", "status", "pass", "votes"}, g
        visits = frozenset(x["layer"] for x in got[r["id"]])
        table.append({"id": r["id"], "family": r["family"], **g, "route": by[visits] if by else ",".join(map(str, sorted(visits))), "status": r["status"], "pass": r["pass"], "votes": r.get("votes")})
    with open(f"{D}/table.jsonl", "w") as f: f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in table)
    print(f"{cyan}{NAME}: {len(qs)} questions in {secs / 60:.1f} min on NDIF ({secs / len(qs) * 100 / 60:.1f} min per 100, queue waits included); {card['run']['judge_calls_made']} new judge calls{endc}")
    cell = defaultdict(lambda: [0, 0])
    for x in table:
        for key in [(x["family"],), (x["family"], x["route"]), (x["family"], "kind", x.get("kind"))]:
            cell[key][0] += bool(x["pass"])
            cell[key][1] += 1
    for fam in dict.fromkeys(x["family"] for x in table):
        p, n = cell[fam,]
        print(f"{purple}{fam:10s}{endc} {p}/{n} ({p / n:.2f})   by route: " + "  ".join(f"{k[1]} {v[0]}/{v[1]}" for k, v in cell.items() if len(k) == 2 and k[0] == fam))
        kinds = sorted(((k[2], v) for k, v in cell.items() if len(k) == 3 and k[0] == fam and k[2] is not None), key=lambda kv: -kv[1][1])
        if 1 < len(kinds) and kinds[0][1][1] >= 5:
            small = [sum(v[i] for _, v in kinds if v[1] < 5) for i in (0, 1)]
            print(f"{gray}    by kind: " + "  ".join(f"{k} {v[0]}/{v[1]}" for k, v in kinds if v[1] >= 5) + (f"  (kinds under 5 questions) {small[0]}/{small[1]}" if small[1] else "") + endc)

if STAGE == "look":
    qs, fam, n = data.read_questions(f"{D}/rows.jsonl"), sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 5
    got = {r["id"]: r["readouts"] for r in map(json.loads, open(f"{D}/out/readouts.jsonl"))}
    res = {r["id"]: r for r in map(json.loads, open(f"{D}/table.jsonl"))}
    lv = {r["id"]: r.get("layer_votes", {}) for r in map(json.loads, open(f"{D}/results.jsonl"))}
    fails = [i for i, r in res.items() if r["family"] == fam and not r["pass"]]
    what, toks = Counter(), Counter()
    for i in fails:
        q, words = qs[i], set(re.findall(r"\w+", qs[i]["prompt"].lower()))
        ans = str(q.get("answer") or "").strip().lower()
        for x in got[i]:
            v, top = lv[i].get(str(x["layer"])), x["tokens"][0].strip().lower()
            k = "gold" if v == q["intermediate"] else "distractor" if v else "answer" if ans and top and (top == ans.split()[0] or (len(top) >= 3 and ans.startswith(top))) else "prompt word" if top in words else "no letters or digits" if not re.search(r"\w", top) else "other"
            what[k] += 1
            toks[x["tokens"][0]] += k in ("other", "prompt word")
    print(f"{cyan}{NAME} {fam}: {len(fails)} failing questions, {sum(what.values())} lines; top token of a line: " + ", ".join(f"{k} {v}" for k, v in what.most_common()) + endc)
    print(f"{gray}commonest top tokens that are other or a prompt word: {[t for t, c in toks.most_common(15) if c]}{endc}")
    for i in fails[:: max(1, len(fails) // n)][:n]:
        q = qs[i]
        print(f"{purple}{i}{endc} route {res[i]['route']}: ...{q['prompt'][-110:]!r}  gold {q['intermediate']!r}, answer {q.get('answer')!r}, votes {res[i]['votes']}")
        for x in got[i]: print(f"    {x['layer']:2d} {lv[i].get(str(x['layer']), '-')!s:14.14s} {x['tokens'][:5]}")
