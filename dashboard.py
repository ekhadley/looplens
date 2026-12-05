#%% the results dashboard, figures/dashboard.html: every run in runs/ that has a meta.json (score_lens writes one when given a label), on the cleaned
# local test set. The page filters by split, source and two-hop shortcut flag, and shows each run's headline on dev and on holdout side by side. Rerun after each new run.
from glob import glob

from mechtools import *

from utils import data, stratum, WEIGHTS

REFERENCE = {"label": "starter on the leaderboard, mean of B and C", "headline": (0.5556 + 0.77) / 2}  # the starter logit lens on the phase-one leaderboard: dataset B 0.5556, C 0.77
HIDDEN = {"jlens-srujun-v42", "sup-peterlurf-v3", "sup-peterlurf-v4", "sup-peterlurf-v5"}  # lenses left off the page. Their runs stay in runs/.

questions = data.read_questions("data/clean.jsonl")
rows = {}  # one row per label: a label's dev and holdout runs are one row, and the page's split filter picks which questions count
for path in sorted(glob("runs/*/meta.json")):
    folder = os.path.dirname(path)
    passes = {r["id"]: int(r["pass"]) for r in map(json.loads, open(f"{folder}/results.jsonl")) if r["id"] in questions}
    run = {"run": os.path.basename(folder), **json.load(open(path)), "pass": passes}
    row = rows.setdefault(run["label"], run)
    if row is not run:
        assert row["visits"] == run["visits"] and not row["pass"].keys() & run["pass"].keys(), (row["run"], run["run"])
        row["pass"] |= run["pass"]
        row["run"] += f" + {run['run']}"
        row["judge"] += "" if run["judge"] == row["judge"] else f" / {run['judge']}"  # dev's judge / holdout's
ILLEGAL = lambda label: label.endswith("@mixed") or ".linewise" in label.split("/")[0]  # left off the page: runs that read a position per line, which the rule clarifications of 2026-11-24 forbid, and the linewise J-lens
runs = [r for r in rows.values() if r["label"].split("/")[0] not in HIDDEN and not ILLEGAL(r["label"])]
runs.sort(key=lambda r: (not r["label"].startswith("logit/"), r["label"]))  # the logit lens first, then by label
page = {
    "questions": {i: {"stratum": stratum(q) or ("multihop-new" if q["family"] == "multihop" else q["family"]), "split": q["split"], "source": q["source"], "shortcut": bool(q["shortcut"])} for i, q in questions.items()},
    "runs": runs,
    "weights": WEIGHTS,
    "strata": [*WEIGHTS, "multihop-new", "typo", "multilingual"],  # the headline strata, then the ones shown but not counted
    "reference": REFERENCE,
}
os.makedirs("figures", exist_ok=True)
open("figures/dashboard.html", "w").write(open("dashboard_template.html").read().replace("__DATA__", json.dumps(page)))
print(f"{green}figures/dashboard.html: {len(runs)} runs{endc}", [r["run"] for r in runs])
