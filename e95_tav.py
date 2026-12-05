import glob
import json
import re
import sys
from collections import Counter, defaultdict

import numpy as np
import pronouncing
import torch as t
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoTokenizer

from mechtools import *

from utils import TableJudge, data, scoring
from lens_eval.run import evaluate

# E95, Tav side. python e95_tav.py [luna]: the sample ceiling (part 1), the text-only control (part 2), every reader cell's pass rate on g-poem and poem with string match and the
# luna table (part 3) and the lineups chosen on sel, written to runs/e95/results.json; with `luna`, the best cells and the lineups are also judged by gpt-6-luna.
# Inputs from the box (e95_box.py): runs/e95/samples64.json, train_rows.jsonl, tops/*.safetensors, logs/*.json.
OUT = "runs/e95"
LUNA = "luna" in sys.argv[1:]
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
ev = [q for q in map(json.loads, open("data/e84.jsonl")) if q["family"] == "g-poem"] + [q for q in map(json.loads, open("data/cand2.jsonl")) if q["family"] == "poem"]  # e95_box.eval_rows order
gp = np.array([q["family"] == "g-poem" for q in ev])
bucket = lambda c: "3" if c == 3 else "4" if c == 4 else "5+"
BUCKETS = ["3", "4", "5+"]
bk = np.array([bucket(q["commit"]) if q["family"] == "g-poem" else "poem" for q in ev])
res = {}

def by_bucket(passed: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """{all, 3, 4, 5+, poem, n}: pass rates of a [n_eval] bool array over g-poem, its commit buckets and the 30 poem questions (only where mask is true, if given)."""
    m = np.ones(len(passed), dtype=bool) if mask is None else mask
    return {"all": float(passed[gp & m].mean()), **{b: float(passed[(bk == b) & m].mean()) for b in BUCKETS}, "poem": float(passed[~gp & m].mean()), "n": int((gp & m).sum())}

def vote_ranked(words: list[str], options: list[str]) -> int:
    """The leaderboard's rule on a ranked word list: the first word that is one of the options (-1: none)."""
    return next((options.index(w) for w in words if w in options), -1)

#%% part 1: the sample ceiling. The 8 samples that the gate used (biased up: g-poem was kept for them), then 64 fresh samples per couplet from the box
cands = {p["id"].replace("e59poem", "g-poem-e59"): p for f in ("data/e59_poem_cands.jsonl", "runs/e84/poem_cands.jsonl") for p in map(json.loads, open(f))}
s8 = []
for q in ev[:gp.sum()]:
    c = Counter(x for x in cands[q["id"]]["sampled"] if x)
    s8.append((c[q["intermediate"]] / 8, c[q["intermediate"]] == max(c.values()) and list(c.values()).count(max(c.values())) == 1))
s8 = np.array(s8)
res["samples8"] = {b: {"share": float(s8[(bk[gp] == b) | (b == "all"), 0].mean()), "greedy_strict_mode": float(s8[(bk[gp] == b) | (b == "all"), 1].mean())} for b in ["all", *BUCKETS]}
S = json.load(open(f"{OUT}/samples64.json"))
share = np.array([S[q["id"]]["sampled"].count(q["intermediate"]) / 64 for q in ev])
mode = [Counter(x for x in S[q["id"]]["sampled"] if x).most_common() for q in ev]
oracle_mode = np.array([m[0][0] == q["intermediate"] and (len(m) == 1 or m[1][1] < m[0][1]) for m, q in zip(mode, ev)])  # the most frequent ending, strictly; not an option: no vote
oracle_rank = np.array([vote_ranked([w for w, _ in m], q["options"]) == q["options"].index(q["intermediate"]) for m, q in zip(mode, ev)])  # the endings ranked by count, first that is an option
greedy_same = np.array([S[q["id"]]["greedy"] == q["intermediate"] for q in ev])
res["samples64"] = {"p_gold": by_bucket(share), "oracle_mode": by_bucket(oracle_mode), "oracle_ranked": by_bucket(oracle_rank), "greedy_still_gold": by_bucket(greedy_same)}
print(f"{cyan}part 1{endc}", json.dumps({k: {b: round(x, 3) for b, x in v.items()} for k, v in res["samples64"].items()}), json.dumps(res["samples8"]))

#%% the hard version of each question: the gold against the model's own other endings. Options: the gold and the 4 endings other than it that the 64 samples end on most often
# (one-token words of 2 letters or more, not in line one). Kept where there are 4 such endings. Scored by string match only (the luna table has not seen these pairs).
n_sp = lambda w: len(tok(" " + w, add_special_tokens=False)["input_ids"])
has_word = lambda text, w: re.search(rf"(?<!\w){re.escape(w.lower())}s?(?!\w)", text.lower()) is not None
ev_hard, hard_ok = [], []
for q in ev:
    line = q["prompt"].rstrip("\n").split("\n")[-1]
    alts = [w for w, _ in Counter(x for x in S[q["id"]]["sampled"] if x).most_common() if w != q["intermediate"] and w.isalpha() and len(w) >= 2 and n_sp(w) == 1 and not has_word(line, w)][:4]
    ev_hard.append({"id": q["id"], "options": [q["intermediate"], *alts], "intermediate": q["intermediate"]})
    hard_ok.append(len(alts) == 4)
hard_ok = np.array(hard_ok)
oracle_hard = np.array([vote_ranked([w for w, _ in m], h["options"]) == 0 for m, h in zip(mode, ev_hard)])
res["hard"] = {"n": by_bucket(hard_ok)["n"], "oracle_ranked": by_bucket(oracle_hard, hard_ok), "p_gold": by_bucket(share, hard_ok)}
print(f"{cyan}hard version{endc}", res["hard"])

#%% part 2: a text-only guess from line one's last word. Ranked lists: the greedy endings of training couplets, all of them by count (global), those whose line one has the same rhyme part
# first (rhyme+global), and those whose line one ends on the same word before those (word+rhyme+global). As a 10-word line (what a lens line is) and as an unlimited list.
rows = [json.loads(l) for l in open(f"{OUT}/train_rows.jsonl")]
last = lambda line: (re.findall(r"[A-Za-z']+", line) or [""])[-1].lower().strip("'")
def rpart(w: str) -> str | None:
    ph = pronouncing.phones_for_word(w)
    return pronouncing.rhyming_part(ph[0]) if ph else None
def ranked(counter: Counter) -> list[str]:
    return [w for w, _ in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))]
def control(train: list[dict], qs: list[dict], K: int) -> dict:
    same_word, same_rhyme, glob_ = defaultdict(Counter), defaultdict(Counter), Counter()
    for q in train:
        same_word[last(q["line_one"])][q["intermediate"]] += 1
        same_rhyme[rpart(last(q["line_one"]))][q["intermediate"]] += 1
        glob_[q["intermediate"]] += 1
    out = {}
    for name, f in [("global", lambda w: ranked(glob_)), ("rhyme+global", lambda w: (ranked(same_rhyme[rpart(w)]) if rpart(w) else []) + ranked(glob_)),
                    ("word+rhyme+global", lambda w: list(dict.fromkeys(ranked(same_word[w]) + (ranked(same_rhyme[rpart(w)]) if rpart(w) else []) + ranked(glob_))))]:
        out[name] = np.array([vote_ranked(f(last(e["prompt"].rstrip("\n").split("\n")[-1]))[:K], q["options"]) == q["options"].index(q["intermediate"]) for e, q in zip(ev, qs)])
    return out
res["control"] = {}
for rk_name, tr_rows in (("all rows", rows), ("commit >= 2 rows", [q for q in rows if q["commit"] >= 2])):
    for K in (10, 10 ** 6):
        for name, p in control(tr_rows, ev, K).items():
            res["control"][f"{name}, {rk_name}, {'10 words' if K == 10 else 'unlimited'}"] = by_bucket(p)
        for name, p in control(tr_rows, ev_hard, K).items():
            res["control"][f"hard: {name}, {rk_name}, {'10 words' if K == 10 else 'unlimited'}"] = by_bucket(p, hard_ok)
for k, v in res["control"].items(): print(f"{cyan}control{endc} {k}: {v}")

#%% part 3: every cell of every reader as one line. Votes by the leaderboard's rule: the best-ranked token of the line's top 10 that names an option; two options at that rank: no vote
judge = TableJudge()
sel_rows = None
tops = {}
for f in sorted(glob.glob(f"{OUT}/tops/*.safetensors")):
    name = f.split("/")[-1][:-12]
    tops[name] = load_file(f)
with safe_open(f"{OUT}/tops/logit.safetensors", "pt") as f:
    sel_idx = json.loads(f.metadata()["sel"])
sel_q = [{"options": [rows[k]["intermediate"], *rows[k]["distractors"]], "intermediate": rows[k]["intermediate"]} for k in sel_idx]
uniq = sorted({int(x) for v in tops.values() for k in ("eval", "sel") for x in v[k].unique().tolist()})
by_norm = defaultdict(list)
for i, x in zip(uniq, tok.batch_decode([[i] for i in uniq])): by_norm[scoring._norm(x)].append(i)
dec = dict(zip(uniq, tok.batch_decode([[i] for i in uniq])))
namers = defaultdict(set)  # option (normalized) -> token norms that the luna table counts as naming it
for x, o in judge.table: namers[o].add(x)
def names_table(qs: list[dict], how: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per question, (sorted token ids, option index each names; -2 where a token names two or more options): the tokens that name an option, by string match or the luna table."""
    out = []
    for q in qs:
        m = {}
        for k, o in enumerate(q["options"]):
            on = scoring._norm(o)
            for x in {on} | (namers[on] if how == "table" else set()):
                for i in by_norm.get(x, []): m[i] = k if m.get(i, k) == k else -2
        keys = np.array(sorted(m), dtype=np.int64)
        out.append((keys, np.array([m[i] for i in keys], dtype=np.int64)))
    return out
NT = {(split, how): names_table(qs, how) for split, qs in (("eval", ev), ("sel", sel_q), ("hard", ev_hard)) for how in ("sm", "table")}
G = {"eval": np.array([q["options"].index(q["intermediate"]) for q in ev]), "sel": np.zeros(len(sel_q), dtype=int), "hard": np.zeros(len(ev), dtype=int)}
def votes(top: t.Tensor, split: str, how: str) -> np.ndarray:
    """top [n, ..., 10] token ids -> [n, ...] the option index of the line's best-ranked token that names an option (-1: none, or that token names two options)."""
    T = top.numpy().astype(np.int64)
    out = np.full(T.shape[:-1], -1)
    for n, (keys, vals) in enumerate(NT[split, how]):
        if not len(keys): continue
        idx = np.searchsorted(keys, T[n]).clip(max=len(keys) - 1)
        found = keys[idx] == T[n]
        val = np.where(found, vals[idx], -1)
        first = np.take_along_axis(val, found.argmax(-1)[..., None], -1)[..., 0]
        out[n] = np.where(found.any(-1), first, -1).clip(min=-1)
    return out
V = {}  # (run, split, how) -> votes [n, 48] (the logit lens: [n, 48, 10 offsets])
for name, T in tops.items():
    for split in ("eval", "sel"):
        for how in ("sm", "table"):
            V[name, split, how] = votes(T[split], split, how)
    V[name, "hard", "sm"] = votes(T["eval"], "hard", "sm")
logs = {f.split("/")[-1][:-5]: json.load(open(f)) for f in glob.glob(f"{OUT}/logs/*.json")}
runs = sorted(logs, key=lambda n: (logs[n]["off"], n))
cell = {}  # (run, how) -> {"eval": [48] pass rate on g-poem, "sel": [48]}
for name in runs:
    for how in ("sm", "table"):
        cell[name, how] = {"gpoem": (V[name, "eval", how] == G["eval"][:, None])[gp].mean(0), "poem": (V[name, "eval", how] == G["eval"][:, None])[~gp].mean(0), "sel": (V[name, "sel", how] == 0).mean(0), "hard": (V[name, "hard", "sm"] == 0)[gp & hard_ok].mean(0)}
logit_eval = (V["logit", "eval", "table"] == G["eval"][:, None, None])  # [n, 48, 10]
res["logit_grid"] = logit_eval[gp].mean(0).tolist()
configs = sorted({n.split("-", 1)[1] for n in runs})
res["grid"] = {c: {how: [[float(cell[f"o{o}-{c}", how]["gpoem"][v]) if f"o{o}-{c}" in logs else None for o in range(10)] for v in range(48)] for how in ("sm", "table")} for c in configs}
res["grid_sel"] = {c: [[float(cell[f"o{o}-{c}", "table"]["sel"][v]) if f"o{o}-{c}" in logs else None for o in range(10)] for v in range(48)] for c in configs}
best = sorted(((float(cell[n, "table"]["gpoem"][v]), n, v) for n in runs for v in range(48)), reverse=True)[:15]
best_sel = sorted(((float(cell[n, "table"]["sel"][v]), n, v) for n in runs for v in range(48)), reverse=True)[:15]
print(f"{cyan}part 3: best cells on g-poem (luna table){endc}", [(round(s, 3), n, v) for s, n, v in best])
print(f"{cyan}best cells on sel{endc}", [(round(s, 3), n, v, round(float(cell[n, 'table']['gpoem'][v]), 3)) for s, n, v in best_sel])
res["best_cells"] = [{"run": n, "visit": v, "gpoem": by_bucket(V[n, "eval", "table"][:, v] == G["eval"]), "gpoem_sm": float(cell[n, "sm"]["gpoem"][v]), "sel": float(cell[n, "table"]["sel"][v])} for _, n, v in best]
res["chosen_cell"] = {"run": best_sel[0][1], "visit": best_sel[0][2], "gpoem": by_bucket(V[best_sel[0][1], "eval", "table"][:, best_sel[0][2]] == G["eval"]), "sel": best_sel[0][0], "hard": by_bucket(V[best_sel[0][1], "hard", "sm"][:, best_sel[0][2]] == 0, hard_ok)}
res["grid_hard"] = {c: [[float(cell[f"o{o}-{c}", "sm"]["hard"][v]) if f"o{o}-{c}" in logs else None for o in range(10)] for v in range(48)] for c in configs}
best_hard = sorted(((float(cell[n, "sm"]["hard"][v]), n, v) for n in runs for v in range(48)), reverse=True)[:10]
res["best_hard_cells"] = [{"run": n, "visit": v, "hard": by_bucket(V[n, "hard", "sm"][:, v] == 0, hard_ok)} for _, n, v in best_hard]
logit_hard = (V["logit", "hard", "sm"] == 0)[gp & hard_ok].mean(0)
hv, ho = np.unravel_index(logit_hard.argmax(), (48, 10))
res["logit_best_hard"] = {"visit": int(hv), "offset": int(ho), "hard": by_bucket(V["logit", "hard", "sm"][:, hv, ho] == 0, hard_ok)}
print(f"{cyan}hard: best cells{endc}", [(round(s, 3), n, v) for s, n, v in best_hard], "logit lens best", res["logit_best_hard"])
res["chosen_config"] = best_sel[0][1].split("-", 1)[1]
lv, lo = np.unravel_index(logit_eval[gp].mean(0).argmax(), (48, 10))
res["logit_best"] = {"visit": int(lv), "offset": int(lo), "gpoem": by_bucket(logit_eval[:, lv, lo])}
res["best_cells_by_sel"] =[{"run": n, "visit": v, "gpoem": by_bucket(V[n, "eval", "table"][:, v] == G["eval"]), "sel": s} for s, n, v in best_sel]

#%% lineups at one offset, chosen on sel: forward selection of lines (a run's visit; distinct visits), at most 10, strict plurality; the number of lines with the best sel score
def plural(vs: np.ndarray, gold: np.ndarray) -> np.ndarray:
    """vs [n, lines] option votes -> [n] passes by strict plurality."""
    c = np.stack([(vs == k).sum(1) for k in range(5)], 1)
    g = c[np.arange(len(c)), gold]
    c[np.arange(len(c)), gold] = -1
    return g > c.max(1)
res["lineups"] = {}
for o in range(10):
    for pool_name, pool in (("all readers", [n for n in runs if logs[n]["off"] == o]), ("c2 readers", [n for n in runs if logs[n]["off"] == o and logs[n]["rows"] == "c2"]), ("all-row readers", [n for n in runs if logs[n]["off"] == o and logs[n]["rows"] == "all"])):
        if not pool: continue
        lines, hist = [], []
        for _ in range(10):
            used = {v for _, v in lines}
            def s(cand):
                return plural(np.stack([V[n, "sel", "table"][:, v] for n, v in lines + [cand]], 1), G["sel"]).mean()
            cand = max(((n, v) for n in pool for v in range(48) if v not in used), key=s)
            hist.append(s(cand))
            lines.append(cand)
        k = int(np.argmax(hist)) + 1
        chosen = lines[:k]
        ev_pass = plural(np.stack([V[n, "eval", "table"][:, v] for n, v in chosen], 1), G["eval"])
        hard_pass = plural(np.stack([V[n, "hard", "sm"][:, v] for n, v in chosen], 1), G["hard"])
        res["lineups"][f"o{o} {pool_name}"] = {"lines": chosen, "sel": float(hist[k - 1]), "eval": by_bucket(ev_pass), "hard": by_bucket(hard_pass, hard_ok)}
        print(f"lineup offset {o} {pool_name}: {k} lines {chosen}, sel {hist[k - 1]:.3f}, g-poem {ev_pass[gp].mean():.3f}, poem {ev_pass[~gp].mean():.3f}")
best_lineup = max((k for k in res["lineups"] if k.endswith("all readers")), key=lambda k: res["lineups"][k]["sel"])
res["best_lineup"] = best_lineup
print(f"{green}lineup chosen on sel: {best_lineup} {res['lineups'][best_lineup]}{endc}")

#%% luna: the 5 best cells by sel, the best cell by g-poem, and the sel-chosen lineup, judged by gpt-6-luna
questions = {q["id"]: q for q in data.read_questions("data/e84.jsonl").values() if q["family"] == "g-poem"} | {q["id"]: q for q in data.read_questions("data/cand2.jsonl").values() if q["family"] == "poem"}
def subs_of(lines: list[tuple[str, int]]) -> list[dict]:
    return [{"id": q["id"], "readouts": [{"layer": v, "tokens": [dec[int(i)] for i in tops[n]["eval"][k, v].tolist()]} for n, v in lines]} for k, q in enumerate(ev)]
def judged(tag: str, lines: list[tuple[str, int]], model: str) -> np.ndarray:
    evaluate(subs_of(lines), name=f"e95_{tag}", model=model, judge=TableJudge() if model == "luna-table" else None, questions=questions, out_dir=f"{OUT}/judge/{tag}_{model}")
    r = {x["id"]: x for x in map(json.loads, open(f"{OUT}/judge/{tag}_{model}/results.jsonl"))}
    failed = sum(x["status"] == "judge_failed" for x in r.values())
    assert failed == 0, f"{tag}: {failed} judge_failed rows"
    return np.array([bool(r[q["id"]]["pass"]) for q in ev])
check = [(n, v) for _, n, v in best_sel[:1]]
mine = V[check[0][0], "eval", "table"][:, check[0][1]] == G["eval"]
theirs = judged("check", check, "luna-table")
print(f"own luna-table votes against the leaderboard's evaluate with the table, one cell: agree on {(mine == theirs).mean():.3f}")
if LUNA:
    picks = {f"cell_{n}_v{v}": [(n, v)] for _, n, v in best_sel[:5]} | {f"cell_{best[0][1]}_v{best[0][2]}": [(best[0][1], best[0][2])], "lineup": [tuple(x) for x in res["lineups"][best_lineup]["lines"]]}
    res["luna"] = {}
    for tag, lines in picks.items():
        res["luna"][tag] = {"lines": lines, "luna": by_bucket(judged(tag, lines, "gpt-6-luna")), "table": by_bucket(judged(tag, lines, "luna-table"))}
        print(tag, res["luna"][tag])
json.dump(res, open(f"{OUT}/results.json", "w"), default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
print(f"{green}{OUT}/results.json{endc}")
