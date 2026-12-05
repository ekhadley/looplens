#%% search for the visits and token positions where a lens scores best on the local eval.
# A line is one visit read at one token position. The judge decides which options a line's tokens name from that line alone, and each line casts its own vote,
# so every line is judged once (10 lines per judge call, as in a real submission) and any set of lines is then scored offline from the cached votes.
# The best sets are then scored again with real judge calls, all of a question's lines in one call: on dev, to check that judging lines in other company gives the same verdicts, and on holdout.
# The judge is the luna table (TableJudge in utils.py), free and deterministic, so the offline and real scores agree exactly. judge_model="gpt-6-luna" calls the leaderboard's judge.
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np
import torch as t
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from mechtools import *

from utils import tok, read, logit_lens, fitted_jlens, TableJudge, load_set, headline, compare_lenses, stratum, WEIGHTS, STARTER_VISITS
from lens_eval.run import evaluate

RULES = ["last", "qmark", "before_q", "second_last"]
LINES = [(v, rule) for rule in RULES for v in range(48)]  # the columns of a vote matrix

def rule_positions(text):
    """{rule: token index in text}. Each rule is computed from the prompt alone: the last token, the last '?' (else the last token), the token before the last '?' (else the last token), the second to last token."""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    qs = [i for i, j in enumerate(ids) if "?" in tok.decode([j])]
    n = len(ids)
    return {"last": n - 1, "qmark": qs[-1] if qs else n - 1, "before_q": qs[-1] - 1 if qs else n - 1, "second_last": n - 2}

def judge_lines(questions, name, lens=logit_lens, acts_dir="acts/local", judge_model="luna-table"):
    """Judge all 48 visits at every distinct rule position of every question with judge_model (the luna table, or "gpt-6-luna"), 10 consecutive visits per call. Calls are cached in runs/<name>/.
    Returns {(id, position, visit): the option that line votes for, or None}."""
    subs, where = [], {}
    for i, q in pbar(questions.items(), desc=f"read {name}"):
        acts = t.load(f"{acts_dir}/{i}.pt")
        for pos in set(rule_positions(q["model_input"]).values()):
            toks = read(acts, lens=lens, pos=pos)
            for v0 in range(0, 48, 10):
                key = f"{i}@{pos}#{v0}"
                where[key] = (i, pos, range(v0, min(v0 + 10, 48)))
                subs.append({"id": key, "readouts": [{"layer": v, "tokens": toks[v]} for v in where[key][2]]})
    judge = TableJudge() if judge_model == "luna-table" else None
    card = ThreadPoolExecutor().submit(evaluate, subs, name=name, model=judge_model, judge=judge, questions={k: questions[i] for k, (i, _, _) in where.items()}, out_dir=f"runs/{name}").result()  # evaluate starts its own event loop
    print(f"judge calls made {card['run']['judge_calls_made']}, reused {card['run']['judge_calls_reused']}, cost ${card['run']['judge_cost_usd']}")
    votes = {}
    for r in map(json.loads, open(f"runs/{name}/results.jsonl")):
        assert r["status"] == "judged", r
        i, pos, visits = where[r["id"]]
        votes.update({(i, pos, v): r["layer_votes"].get(str(v)) for v in visits})
    return votes

def vote_matrix(questions, votes):
    """(V, gold, w): V[question, line] is the index of the option that line votes for, or -1, with lines in LINES order. gold is the intermediate's option index. w is each question's weight in the headline score."""
    ids = list(questions)
    V = np.full((len(ids), len(LINES)), -1)
    for a, i in enumerate(ids):
        q, pos = questions[i], rule_positions(questions[i]["model_input"])
        assert len(q["options"]) == 5
        V[a] = [q["options"].index(o) if (o := votes[i, pos[rule], v]) else -1 for v, rule in LINES]
    gold = np.array([questions[i]["options"].index(questions[i]["intermediate"]) for i in ids])
    strata = [stratum(questions[i]) for i in ids]
    n = Counter(strata)
    w = np.array([WEIGHTS[s] / n[s] if s else 0.0 for s in strata])
    return V, gold, w

def passes(V, gold, cols):
    """Pass per question for the lines in cols, by the leaderboard's rule: the intermediate has strictly more votes than any other option."""
    count = (V[:, cols, None] == np.arange(5)).sum(1)  # [question, option]
    rows = np.arange(len(gold))
    gold_votes = count[rows, gold]
    count[rows, gold] = -1
    return gold_votes > count.max(1)

def search(V, gold, w, allowed, max_lines=10):
    """Hill climb on the headline score over sets of lines from allowed, with distinct visits and at most max_lines: from the empty set, take the best add, removal or swap until none improves. Returns (sorted cols, score)."""
    score = lambda cols: float(w @ passes(V, gold, cols)) if cols else 0.0
    def moves(cols):
        for k in range(len(cols) + 1):
            rest = cols[:k] + cols[k + 1:]  # k == len(cols) leaves cols whole: pure additions
            if k < len(cols):
                yield rest
            if len(rest) < max_lines:
                used = {LINES[c][0] for c in rest}
                yield from (rest + [c] for c in allowed if LINES[c][0] not in used)
    cols, best = [], 0.0
    while True:
        cand = max(moves(cols), key=score)
        if score(cand) <= best:
            return sorted(cols, key=lambda c: LINES[c][0]), best
        cols, best = cand, score(cand)

def score_lines(questions, lines, name, lens=logit_lens, acts_dir="acts/local", label=None, judge_model="luna-table"):
    """Score a set of lines [(visit, rule), ...] with real judge calls, all of a question's lines in one call as a submission sends them. Returns {id: result row}. label (<lens>/<visits>@<position>) puts the run on the dashboard."""
    subs = []
    for i, q in pbar(questions.items(), desc=f"read {name}"):
        acts, pos = t.load(f"{acts_dir}/{i}.pt"), rule_positions(q["model_input"])
        toks = {p: read(acts, lens=lens, pos=p) for p in set(pos.values())}  # all 48 visits at each position, as judge_lines reads them
        subs.append({"id": i, "readouts": [{"layer": v, "tokens": toks[pos[rule]][v]} for v, rule in lines]})
    judge = TableJudge() if judge_model == "luna-table" else None
    card = ThreadPoolExecutor().submit(evaluate, subs, name=name, model=judge_model, judge=judge, questions=questions, out_dir=f"runs/{name}").result()
    if label:
        json.dump({"label": label, "visits": [v for v, _ in lines], "pos": ", ".join(f"{v}@{rule}" for v, rule in lines), "judge": card["run"]["judge_model"], "date": str(date.today())}, open(f"runs/{name}/meta.json", "w"))
    return {r["id"]: r for r in map(json.loads, open(f"runs/{name}/results.jsonl"))}

def cols_of(lines):
    return [LINES.index(line) for line in lines]

def search_rules(V, gold, w):
    """The best set for each single rule and for any rule per line (mixed), printed with its offline score. Returns {name: [(visit, rule), ...]}."""
    found = {}
    for name, allowed in [*((rule, [c for c, (v, r) in enumerate(LINES) if r == rule]) for rule in RULES), ("mixed", list(range(len(LINES))))]:
        cols, s = search(V, gold, w, allowed)
        found[name] = [LINES[c] for c in cols]
        print(f"{name:12s} {s:.3f}  " + " ".join(f"{v}@{r}" for v, r in found[name]))
    return found

#%% judge every line of the dev questions with the logit lens: about 10,800 judge calls

dev = load_set("dev")
votes = judge_lines(dev, "lines_dev_logit")
V, gold, w = vote_matrix(dev, votes)

#%% check the offline scores against the real runs at the starter visits (dev_logit_starter 0.698, dev_logit_starter_qmark 0.731)

for rule in ["last", "qmark"]:
    print(f"starter visits @ {rule}: offline {w @ passes(V, gold, cols_of([(v, rule) for v in STARTER_VISITS])):.3f}")

#%% search: one rule for every line, and any rule per line

found = search_rules(V, gold, w)

#%% the best sets with real judge calls: on dev, to check the offline scores, and on holdout, against the starter visits

holdout = load_set("holdout")
real = {
    "dev qmark": score_lines(dev, found["qmark"], "dev_search_qmark", label="logit/search-dev@qmark"),
    "dev mixed": score_lines(dev, found["mixed"], "dev_search_mixed", label="logit/search-dev@mixed"),
    "holdout starter last": score_lines(holdout, [(v, "last") for v in STARTER_VISITS], "holdout_starter_last", label="logit/starter@last"),
    "holdout starter qmark": score_lines(holdout, [(v, "qmark") for v in STARTER_VISITS], "holdout_starter_qmark", label="logit/starter@qmark"),
    "holdout qmark": score_lines(holdout, found["qmark"], "holdout_search_qmark", label="logit/search-dev@qmark"),
    "holdout mixed": score_lines(holdout, found["mixed"], "holdout_search_mixed", label="logit/search-dev@mixed"),
}
for n, r in real.items():
    hh, bb = headline(dev if n.startswith("dev") else holdout, r)
    print(f"{n:22s} {hh:.3f}   " + "   ".join(f"{s} {k}/{m}" for s, (k, m) in bb.items()))
for a, b in [("holdout starter qmark", "holdout qmark"), ("holdout starter qmark", "holdout mixed"), ("holdout starter last", "holdout starter qmark")]:
    c = compare_lenses(holdout, real[a], real[b])
    print(f"{b} - {a}: {c['diff']:+.3f}  95% [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]")

#%% the same search for srujun's J-lens (huggingface.co/srujun/inkling2-jlens-v42), with J h sent to the unembedding without the final norm, as in methods.py

J = load_file(hf_hub_download("srujun/inkling2-jlens-v42", "jlens_v42_bf16.safetensors"), device="cuda")["J_active_42"]
j_lens = lambda model, h: model.lm_head(h @ J.T)

j_votes = judge_lines(dev, "lines_dev_jlens", lens=j_lens)
jV, _, _ = vote_matrix(dev, j_votes)
for rule in ["last", "qmark"]:
    print(f"J-lens, starter visits @ {rule}: offline {w @ passes(jV, gold, cols_of([(v, rule) for v in STARTER_VISITS])):.3f}")
j_found = search_rules(jV, gold, w)

#%% the J-lens's best sets with real judge calls, on dev and on holdout

j_real = {
    "dev qmark": score_lines(dev, j_found["qmark"], "dev_jsearch_qmark", lens=j_lens, label="jlens-srujun-v42/search-dev@qmark"),
    "dev mixed": score_lines(dev, j_found["mixed"], "dev_jsearch_mixed", lens=j_lens, label="jlens-srujun-v42/search-dev@mixed"),
    "holdout starter last": score_lines(holdout, [(v, "last") for v in STARTER_VISITS], "holdout_jlens_starter_last", lens=j_lens, label="jlens-srujun-v42/starter@last"),
    "holdout starter qmark": score_lines(holdout, [(v, "qmark") for v in STARTER_VISITS], "holdout_jlens_starter_qmark", lens=j_lens, label="jlens-srujun-v42/starter@qmark"),
    "holdout qmark": score_lines(holdout, j_found["qmark"], "holdout_jsearch_qmark", lens=j_lens, label="jlens-srujun-v42/search-dev@qmark"),
    "holdout mixed": score_lines(holdout, j_found["mixed"], "holdout_jsearch_mixed", lens=j_lens, label="jlens-srujun-v42/search-dev@mixed"),
}
for n, r in j_real.items():
    hh, bb = headline(dev if n.startswith("dev") else holdout, r)
    print(f"{n:22s} {hh:.3f}   " + "   ".join(f"{s} {k}/{m}" for s, (k, m) in bb.items()))
for a, b in [("holdout starter last", "holdout qmark"), ("holdout starter last", "holdout mixed"), ("holdout starter last", "holdout starter qmark")]:
    c = compare_lenses(holdout, j_real[a], j_real[b])
    print(f"{b} - {a}: {c['diff']:+.3f}  95% [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]")
c = compare_lenses(holdout, real["holdout mixed"], j_real["holdout mixed"])
print(f"J-lens mixed - logit mixed (holdout): {c['diff']:+.3f}  95% [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]")

#%% the same search for jlens-final-fw160 (E4), the mean estimator, at all 48 visits. dev_jlens-final-fw160_mean_starter scored 0.699 at the starter visits, last token.

fw = fitted_jlens(range(48))
fw_votes = judge_lines(dev, "lines_dev_jlens-final-fw160_mean", lens=fw)
fV, _, _ = vote_matrix(dev, fw_votes)
for rule in ["last", "qmark"]:
    print(f"jlens-final-fw160, starter visits @ {rule}: offline {w @ passes(fV, gold, cols_of([(v, rule) for v in STARTER_VISITS])):.3f}")
fw_found = search_rules(fV, gold, w)

#%% jlens-final-fw160's best sets with real judge calls, on dev and on holdout

FW = "jlens-final-fw160.mean"
fw_real = {
    "dev qmark": score_lines(dev, fw_found["qmark"], "dev_jlens-final-fw160_mean_search-qmark", lens=fw, label=f"{FW}/search-dev@qmark"),
    "dev mixed": score_lines(dev, fw_found["mixed"], "dev_jlens-final-fw160_mean_search-mixed", lens=fw, label=f"{FW}/search-dev@mixed"),
    "holdout starter last": score_lines(holdout, [(v, "last") for v in STARTER_VISITS], "holdout_jlens-final-fw160_mean_starter", lens=fw, label=f"{FW}/starter@last"),
    "holdout starter qmark": score_lines(holdout, [(v, "qmark") for v in STARTER_VISITS], "holdout_jlens-final-fw160_mean_starter-qmark", lens=fw),
    "holdout qmark": score_lines(holdout, fw_found["qmark"], "holdout_jlens-final-fw160_mean_search-qmark", lens=fw, label=f"{FW}/search-dev@qmark"),
    "holdout mixed": score_lines(holdout, fw_found["mixed"], "holdout_jlens-final-fw160_mean_search-mixed", lens=fw, label=f"{FW}/search-dev@mixed"),
}
for n, r in fw_real.items():
    hh, bb = headline(dev if n.startswith("dev") else holdout, r)
    print(f"{n:22s} {hh:.3f}   " + "   ".join(f"{s} {k}/{m}" for s, (k, m) in bb.items()))
for a, b in [("holdout starter last", "holdout mixed"), ("holdout starter qmark", "holdout mixed"), ("holdout starter last", "holdout starter qmark")]:
    c = compare_lenses(holdout, fw_real[a], fw_real[b])
    print(f"{b} - {a}: {c['diff']:+.3f}  95% [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]")
for a, b in [(real["holdout starter last"], fw_real["holdout starter last"]), (real["holdout mixed"], fw_real["holdout mixed"])]:
    c = compare_lenses(holdout, a, b)
    print(f"jlens-final-fw160 - logit lens (holdout): {c['diff']:+.3f}  95% [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]   only logit {c['only_a']}, only fw160 {c['only_b']}")
