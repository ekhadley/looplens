#%% E11: the entry's sup lens with lines from other lenses and token positions, and with its readouts cleaned of repeated words, scored on the local test set.
# A line is one visit of one lens read at one token position (a rule, as in search.py). Every line of four lenses is judged once with the luna table, on dev and on holdout,
# for three ways of turning a readout's scores into its 10 tokens. Sets of at most 10 lines with distinct visits are then chosen on dev by a hill climb and scored offline on both splits.
import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file

from mechtools import *

from utils import tok, U, norm, local, load_set, headline, compare_lenses, stratum, logit_lens, fitted_jlens, scoring, TableJudge, WEIGHTS
from lens_eval.run import evaluate

dev, holdout = load_set("dev"), load_set("holdout")
RULES = ["last", "qmark", "before_q", "second_last"]
VARIANTS = ["plain", "dedup", "merge"]
VOCAB = tok.batch_decode([[i] for i in range(len(U))])
WORD = [scoring._norm(s) for s in VOCAB]  # the scoring code's normal form
JUNK = {i for i, (s, w) in enumerate(zip(VOCAB, WORD)) if w == "" or re.fullmatch(r"<\|.*\|>", s)}  # special tokens, and tokens that are only spaces and punctuation

def rule_positions(text):
    """{rule: token index}, as in search.py: the last token, the last '?' (else the last token), the token before it, the second to last token."""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    qs = [i for i, j in enumerate(ids) if "?" in tok.decode([j])]
    n = len(ids)
    return {"last": n - 1, "qmark": qs[-1] if qs else n - 1, "before_q": qs[-1] - 1 if qs else n - 1, "second_last": n - 2}

def readouts(scores, variant):
    """The 10 tokens of each row of scores [visits, vocab]. plain: the 10 best. dedup: the same after dropping JUNK and every token whose word an earlier token already has.
    merge: words ranked by their probability summed over their tokens among the 64 best, each shown as its best token, without JUNK. dedup and merge need only the 64 best ids and their scores."""
    lp, ids = scores.float().log_softmax(-1).topk(64)
    out = []
    for lprow, row in zip(lp.tolist(), ids.tolist()):
        if variant == "plain":
            out.append([VOCAB[i] for i in row[:10]])
            continue
        words = {}  # word -> [summed probability, its best token], in rank order of the best token
        for p, i in zip(lprow, row):
            if i not in JUNK:
                words.setdefault(WORD[i], [0.0, VOCAB[i]])[0] += math.exp(p)
        ranked = sorted(words.values(), key=lambda x: -x[0]) if variant == "merge" else list(words.values())
        out.append([s for _, s in ranked[:10]])
    return out

def sup_lens(name="J256o-at"):
    """The entry's lens, sup-jlens-tr3271-r256o, at all 48 visits: unembed(alpha * norm(J h) + B A rms(h) + b), as in sup_lens.py."""
    with safe_open(f"runs/sup/{name}.safetensors", "pt", device="cuda") as f:
        P = {k: f.get_tensor(k).float() for k in ("A", "B", "b", "alpha")}
    with safe_open(hf_hub_download("eekay/looplens-jlens", "jlens-final-fw160/jlens.safetensors"), "pt") as f:
        J = t.stack([f.get_slice("J_mean")[6 if u in (18, 30) else u] for u in range(48)]).cuda().float()
    def lens(model, h):
        h = h.float()
        rms = h * h.pow(2).mean(-1, keepdim=True).rsqrt()
        return model.lm_head((P["alpha"][:, None] * norm(t.einsum("vij,vj->vi", J, h).bfloat16()).float() + t.einsum("vdr,vre,ve->vd", P["B"], P["A"], rms) + P["b"]).bfloat16())
    return lens

def ink_lens():
    """Peter Lu's ink lens v1 (E8, ink_lens.py) at its 5 visits, in our numbering 36, 43-46."""
    w = load_file(hf_hub_download("Peterlurf/ink-lens", "ink_lens.safetensors", revision="21a090e0fa0c3e10e7c4c9d4eb4500b1a573080f"), device="cuda")
    his = sorted({int(k.split(".")[0][1:]) for k in w})
    A, B, b, alpha = (t.stack([w[f"v{v}.{k}"].float() for v in his]) for k in ("A", "B", "b", "alpha"))
    def lens(model, h):
        rms = h.float() * h.float().pow(2).mean(-1, keepdim=True).rsqrt()
        return model.lm_head((alpha[:, None] * norm(h).float() + t.einsum("vdr,vre,ve->vd", B, A, rms) + b).bfloat16())
    return lens, [v + 1 for v in his]

SOURCES = {"sup": (sup_lens(), list(range(48))), "ink": ink_lens(), "jlens": (fitted_jlens(range(48)), list(range(48))), "logit": (logit_lens, list(range(48)))}

def judge_source(questions, split, source):
    """Every line of a source on a split, in each variant, judged by the luna table 10 visits to a call. Returns {variant: {(source, id, visit, rule): option index, or -1}}. Runs are runs/combo_<split>_<source>_<variant>/."""
    lens, visits = SOURCES[source]
    subs, where = {x: [] for x in VARIANTS}, {}
    for i, q in pbar(questions.items(), desc=f"{split} {source}"):
        acts, pos = t.load(f"acts/local/{i}.pt", mmap=True), rule_positions(q["model_input"])
        for p in set(pos.values()):
            scores = lens(local, acts[visits, p].cuda())
            for x in VARIANTS:
                toks = dict(zip(visits, readouts(scores, x)))
                for v0 in range(0, len(visits), 10):
                    where[f"{i}@{p}#{v0}"] = (i, p, visits[v0:v0 + 10])
                    subs[x].append({"id": f"{i}@{p}#{v0}", "readouts": [{"layer": v, "tokens": toks[v]} for v in visits[v0:v0 + 10]]})
    judge, out = TableJudge(), {}
    qs = {k: questions[i] for k, (i, _, _) in where.items()}
    for x in VARIANTS:
        name = f"combo_{split}_{source}_{x}"
        print(f"{name}: luna has never judged {judge.unknown(qs, subs[x]):.1%} of these tokens against their options")
        ThreadPoolExecutor().submit(evaluate, subs[x], name=name, model="luna-table", judge=judge, questions=qs, out_dir=f"runs/{name}").result()
        by_key = {r["id"]: r for r in map(json.loads, open(f"runs/{name}/results.jsonl"))}
        out[x] = {}
        for i, q in questions.items():
            pos = rule_positions(q["model_input"])
            for rule in RULES:
                p = pos[rule]
                for v0 in range(0, len(visits), 10):
                    votes = by_key[f"{i}@{p}#{v0}"]["layer_votes"]
                    out[x].update({(source, i, v, rule): q["options"].index(votes[str(v)]) if str(v) in votes else -1 for v in visits[v0:v0 + 10]})
    return out

#%% judge every line: 4 lenses x 4 rules x 3 variants, on dev and on holdout, with the luna table. Saved to runs/combo_votes.json.
LINES = [(s, v, rule) for s, (_, visits) in SOURCES.items() for v in visits for rule in RULES]  # the columns of a vote matrix
votes = {}
for split, qs in [("dev", dev), ("holdout", holdout)]:
    for source in SOURCES:
        for x, d in judge_source(qs, split, source).items():
            votes[f"{split}/{x}"] = votes.get(f"{split}/{x}", {}) | d
M = {k: [[d[s, i, v, rule] for s, v, rule in LINES] for i in (dev if k.startswith("dev") else holdout)] for k, d in votes.items()}
json.dump({"lines": LINES, "votes": M}, open("runs/combo_votes.json", "w"))

#%% the best set of at most 10 lines with distinct visits, chosen on dev from each pool of lines in each variant, and its offline score on dev and on holdout (the luna table).
saved = json.load(open("runs/combo_votes.json"))
LINES = [tuple(line) for line in saved["lines"]]
ONEHOT = {k: np.array(V)[:, :, None] == np.arange(5) for k, V in saved["votes"].items()}  # [question, line, option]

def targets(questions):
    """(gold option index, headline weight) per question."""
    ids = list(questions)
    n = Counter(stratum(questions[i]) for i in ids)
    return np.array([questions[i]["options"].index(questions[i]["intermediate"]) for i in ids]), np.array([WEIGHTS[stratum(questions[i])] / n[stratum(questions[i])] if stratum(questions[i]) else 0.0 for i in ids])
GOLD = {"dev": targets(dev), "holdout": targets(holdout)}

def score(key, cols):
    """The headline score of a set of lines under the luna table: a question passes if the intermediate has more votes than any other option."""
    if not cols: return 0.0
    gold, w = GOLD[key.split("/")[0]]
    count = ONEHOT[key][:, cols].sum(1)
    g = count[np.arange(len(gold)), gold].copy()
    count[np.arange(len(gold)), gold] = -1
    return float(w @ (g > count.max(1)))

def search(key, allowed, max_lines=10):
    """Hill climb (add, remove or swap one line while the score rises) over sets of lines from allowed with distinct visits, restarted from no lines and from the 3, 5 and 7 best single lines."""
    def climb(cols):
        best = score(key, cols)
        while True:
            moves = []
            for k in range(len(cols) + 1):
                rest = cols[:k] + cols[k + 1:]
                if k < len(cols): moves.append(rest)
                if len(rest) < max_lines:
                    used = {LINES[c][1] for c in rest}
                    moves += [rest + [c] for c in allowed if LINES[c][1] not in used]
            top = max(moves, key=lambda m: score(key, m))
            if score(key, top) <= best: return sorted(cols, key=lambda c: LINES[c][1]), best
            cols, best = top, score(key, top)
    single, starts = sorted(allowed, key=lambda c: -score(key, [c])), [[]]
    for n in (3, 5, 7):
        start = []
        for c in single:
            if len(start) < n and LINES[c][1] not in {LINES[d][1] for d in start}: start.append(c)
        starts.append(start)
    return max((climb(s) for s in starts), key=lambda x: x[1])

POOLS = {
    "sup@last": lambda s, rule: s == "sup" and rule == "last",
    "sup": lambda s, rule: s == "sup",
    "sup+ink@last": lambda s, rule: s in ("sup", "ink") and rule == "last",
    "sup+ink": lambda s, rule: s in ("sup", "ink"),
    "all": lambda s, rule: True,
    "no-ink": lambda s, rule: s != "ink",  # all but Peter Lu's lens: how much of the pool's gain needs his weights
}
ENTRY = [LINES.index(("sup", v, "last")) for v in [4, 20, 24, 37, 43, 44, 45, 46]]  # the entry's lines
show = lambda cols: " ".join(f"{s}{v}@{rule}" for s, v, rule in (LINES[c] for c in cols))
print(f"{'the entry':22s} dev " + "  ".join(f"{x} {score(f'dev/{x}', ENTRY):.3f}" for x in VARIANTS) + "   holdout " + "  ".join(f"{x} {score(f'holdout/{x}', ENTRY):.3f}" for x in VARIANTS))
found = {}
for x in VARIANTS:
    for pool, keep in POOLS.items():
        if pool == "no-ink" and x != "plain": continue  # added after the cleanup variants were dropped (luna: no gain on the entry's lines)
        cols, s = search(f"dev/{x}", [c for c, (src, v, rule) in enumerate(LINES) if keep(src, rule)])
        found[x, pool] = cols
        print(f"{cyan}{x:6s} {pool:14s} dev {s:.3f}  holdout {score(f'holdout/{x}', cols):.3f}{endc}  {show(cols)}")
json.dump({f"{x}|{pool}": [LINES[c] for c in cols] for (x, pool), cols in found.items()}, open("runs/combo_found.json", "w"))

#%% the chosen sets as submissions (all of a question's lines in one judge call), with gpt-6-luna on dev and on holdout, against the entry's runs (E10).
def score_set(questions, name, lines, variant, judge_model="gpt-6-luna", label=None):
    """Score lines [(source, visit, rule), ...] read in this variant as a submission. Judge calls are kept in runs/<name>/ and reused. Returns {id: result row}."""
    subs = []
    for i, q in pbar(questions.items(), desc=name):
        acts, pos, cache = t.load(f"acts/local/{i}.pt", mmap=True), rule_positions(q["model_input"]), {}
        rows = []
        for s, v, rule in lines:
            lens, visits = SOURCES[s]
            if (s, rule) not in cache:
                cache[s, rule] = dict(zip(visits, readouts(lens(local, acts[visits, pos[rule]].cuda()), variant)))
            rows.append({"layer": v, "tokens": cache[s, rule][v]})
        subs.append({"id": i, "readouts": rows})
    judge = TableJudge() if judge_model == "luna-table" else None
    card = ThreadPoolExecutor().submit(evaluate, subs, name=name, model=judge_model, judge=judge, questions=questions, out_dir=f"runs/{name}").result()
    print(f"{name}: judge calls made {card['run']['judge_calls_made']}, reused {card['run']['judge_calls_reused']}, cost ${card['run']['judge_cost_usd']}")
    if label:
        json.dump({"label": label, "visits": [v for _, v, _ in lines], "pos": ", ".join(f"{v}@{rule}" for _, v, rule in lines), "judge": card["run"]["judge_model"], "date": str(date.today())}, open(f"runs/{name}/meta.json", "w"))
    return {r["id"]: r for r in map(json.loads, open(f"runs/{name}/results.jsonl"))}

saved_run = lambda run: {r["id"]: r for r in map(json.loads, open(f"runs/{run}/results.jsonl"))}
LENS_NAME = {"sup": "sup-jlens-tr3271-r256o", "ink": "sup-peterlurf-v1", "jlens": "jlens-final-fw160.mean", "logit": "logit"}

def visit_label(visits):
    """[33, 34, 35, 43] -> 'v33-35,43'"""
    runs = []
    for v in sorted(visits):
        if runs and v == runs[-1][-1] + 1: runs[-1].append(v)
        else: runs.append([v])
    return "v" + ",".join(f"{r[0]}-{r[-1]}" if len(r) > 1 else str(r[0]) for r in runs)

def against_entry(name, lines, variant, visits_part):
    """Score a set on dev and holdout with gpt-6-luna and compare it with the entry's luna runs. The label's lens is the lenses it reads, joined by +, and the variant."""
    lens = "+".join(dict.fromkeys(LENS_NAME[s] for s, _, _ in sorted(lines, key=lambda l: l[0] != "sup"))) + ("" if variant == "plain" else f".{variant}")
    rules = {rule for _, _, rule in lines}
    label = f"{lens}/{visits_part}@{rules.pop() if len(rules) == 1 else 'mixed'}"
    for split, qs in [("dev", dev), ("holdout", holdout)]:
        r = score_set(qs, f"{split}_combo_{name}", lines, variant, label=label)
        h, by = headline(qs, r)
        c = compare_lenses(qs, saved_run(f"{split}_sup-jlens-tr3271-r256o_search-dev-luna"), r)
        print(f"{cyan}{label} on {split}: {h:.3f}{endc}", {k: f"{p}/{n}" for k, (p, n) in by.items()}, f"{purple}minus the entry {c['diff']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]{endc} only the entry {c['only_a']}, only this {c['only_b']}")

#%% the token cleanup on the entry's own lines, with no lines chosen again: dedup and merge against the entry's plain readouts. The luna table cannot judge this, since it has not seen most of the tokens that the cleanup brings in.
ENTRY_LINES = [("sup", v, "last") for v in [4, 20, 24, 37, 43, 44, 45, 46]]
for variant in ["dedup", "merge"]:
    against_entry(f"entry_{variant}", ENTRY_LINES, variant, visit_label([v for _, v, _ in ENTRY_LINES]))

#%% the sets chosen on dev from the pools of lines (the search cell), with gpt-6-luna.
found = {tuple(k.split("|")): [tuple(line) for line in v] for k, v in json.load(open("runs/combo_found.json")).items()}
FINALISTS = [("plain", "sup"), ("plain", "sup+ink@last"), ("plain", "all"), ("plain", "no-ink")]  # one per kind of pool, in the plain variant, whose dev and holdout scores under the table are each above the entry's
for variant, pool in FINALISTS:
    against_entry(f"{variant}_{pool.replace('@', '-')}", found[variant, pool], variant, f"search-dev-{pool.replace('@', '-')}")

#%% the entry for a chosen set (looped-lens-challenge/submission_combo): its weights in the entry's format, checked against the readouts above, uploaded to the private Hub repo eekay/looplens-sup.
# Keys: v<visit>.J, .A, .B, .b, .alpha (fp16) for the sup reads, j<visit>.J for the jlens reads. The ink reads fetch Peter Lu's own file at a fixed revision.
import importlib.util
from huggingface_hub import HfApi
from safetensors.torch import save_file
spec = importlib.util.spec_from_file_location("entry_lenses", "looped-lens-challenge/submission_combo/lenses.py")
entry_lenses = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry_lenses)

found = {tuple(k.split("|")): [tuple(line) for line in v] for k, v in json.load(open("runs/combo_found.json")).items()}
CHOSEN = ("plain", "all")
NAME = f"combo-e11-{CHOSEN[1]}"
lines = found[CHOSEN]
with safe_open("runs/sup/J256o-at.safetensors", "pt") as f:
    P = {k: f.get_tensor(k) for k in ("A", "B", "b", "alpha")}
with safe_open(hf_hub_download("eekay/looplens-jlens", "jlens-final-fw160/jlens.safetensors"), "pt") as f:
    Jm = lambda v: f.get_slice("J_mean")[6 if v in (18, 30) else v].half().contiguous()
    W = {}
    for s, v, _ in lines:
        if s == "sup":
            W |= {f"v{v}.J": Jm(v), f"v{v}.A": P["A"][v].half().contiguous(), f"v{v}.B": P["B"][v].half().contiguous(), f"v{v}.b": P["b"][v].half().contiguous(), f"v{v}.alpha": P["alpha"][v].reshape(1).half()}
        elif s == "jlens":
            W[f"j{v}.J"] = Jm(v)
path = f"runs/sup/{NAME}.safetensors"
save_file(W, path, metadata={"reads": json.dumps(lines), "sup": "sup-jlens-tr3271-r256o", "jlens": "jlens-final-fw160 J_mean"})
INK = load_file(hf_hub_download("Peterlurf/ink-lens", "ink_lens.safetensors", revision="21a090e0fa0c3e10e7c4c9d4eb4500b1a573080f"))

def entry_scores(s, v, h):
    """The entry's lens for one read, on this machine, with the weights as NDIF would fetch them (fp16, on the CPU)."""
    if s == "sup": return entry_lenses.sup_lens(local, h, {k: W[f"v{v}.{k}"] for k in ("J", "A", "B", "b", "alpha")})
    if s == "ink": return entry_lenses.ink_lens(local, h, {k: INK[f"v{v - 1}.{k}"] for k in ("A", "B", "b", "alpha")})
    if s == "jlens": return entry_lenses.jlens(local, h, W[f"j{v}.J"])
    return entry_lenses.logit_lens(local, h)

same, same_top = [], []
for i, q in pbar(list(dev.items())[:200], desc="entry check"):
    acts, pos = t.load(f"acts/local/{i}.pt", mmap=True), rule_positions(q["model_input"])
    for s, v, rule in lines:
        lens, visits = SOURCES[s]
        ours = lens(local, acts[visits, pos[rule]].cuda())[visits.index(v)].topk(10).indices
        theirs = entry_scores(s, v, acts[v, pos[rule]].cuda()).topk(10).indices
        same.append(len(set(ours.tolist()) & set(theirs.tolist())) / 10)
        same_top.append(bool(ours[0] == theirs[0]))
print(f"the entry's lenses share {np.mean(same):.1%} of the top 10 with combo.py's and the same top token on {np.mean(same_top):.1%} of (question, read), on 200 dev questions")
print("READS =", sorted([(v, s, rule) for s, v, rule in lines]))
HfApi().upload_file(path_or_fileobj=path, path_in_repo=f"{NAME}/lens.safetensors", repo_id="eekay/looplens-sup")
print(f"{green}uploaded {path} ({os.path.getsize(path) / 1e6:.0f} MB) to eekay/looplens-sup/{NAME}/lens.safetensors{endc}")

#%% the entry run on NDIF (main.py on 16 holdout questions, 4 per family, written to /tmp/combo_out) against combo.py's readouts of the same lines from acts/local.
found = {tuple(k.split("|")): [tuple(line) for line in v] for k, v in json.load(open("runs/combo_found.json")).items()}
by_visit = {v: (s, rule) for s, v, rule in found["plain", "all"]}
rows = [json.loads(l) for l in open("/tmp/combo_out/readouts.jsonl")]
qs = load_set("holdout")
same, same_top = defaultdict(list), defaultdict(list)
for row in rows:
    acts, pos = t.load(f"acts/local/{row['id']}.pt", mmap=True), rule_positions(qs[row["id"]]["model_input"])
    for r in row["readouts"]:
        s, rule = by_visit[r["layer"]]
        lens, visits = SOURCES[s]
        ours = readouts(lens(local, acts[visits, pos[rule]].cuda()), "plain")[visits.index(r["layer"])]
        same[s].append(len(set(ours) & set(r["tokens"])) / 10)
        same_top[s].append(ours[0] == r["tokens"][0])
for s in same:
    print(f"{s}: NDIF and acts/local share {np.mean(same[s]):.0%} of the top 10, same top token on {np.mean(same_top[s]):.0%} of {len(same[s])} reads")
