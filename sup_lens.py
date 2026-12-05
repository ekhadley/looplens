#%% E10: sup lenses trained on data/train.jsonl (trainset.py) on a box (box_sup.py train), scored on the local test set.
# A sup lens adds a trained low-rank map to a base lens at each visit: unembed(alpha * base(h) + B A rms(h) + b), where base is the logit lens's norm(h) or the J-lens's norm(J h).
# The box keeps each visit's best epoch on dev by a string-match score, so dev scores here are optimistic; holdout confirms.
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file

from mechtools import *

from utils import tok, U, norm, local, read, load_set, score_lens, headline, compare_lenses, stratum, logit_lens, scoring, luna_table, TableJudge, WEIGHTS, data
from lens_eval.run import evaluate
sys.path.insert(0, "looped-lens-challenge/submission_sup")
import lenses as entry_lenses  # the entry's lens functions

BOX = "vastsup"
SSH = ["/usr/bin/ssh", "-o", "LogLevel=ERROR", BOX]
dev = load_set("dev")

#%% the box's inputs: every train and dev question's gold and option tokens, and the dev states at the last token.
# An option's tokens are those equal to it after the scoring code's normalization. A word with none (a word of several tokens, such as basketball) gets the first token
# of each of its spellings (" basket") and the tokens that the luna table counts as naming it and that start with its first three letters (" boxer" for boxing).
# The table's other pairs (translations, and loose ones such as "de" for Germany) are left out: they are judged on few lines and would teach the lens odd tokens.
train = data.read_questions("data/train.jsonl") | data.read_questions("data/aritht.jsonl") | data.read_questions("data/aritht2.jsonl")  # and trainset.py's variant sets
by_norm = defaultdict(list)
for i, s in enumerate(tok.batch_decode([[i] for i in range(len(U))])):
    by_norm[scoring._norm(s)].append(i)
accepted = defaultdict(set)  # normalized option -> the normalized tokens that luna counts as naming it
for token, option in luna_table()[0]:
    accepted[option].add(token)

def option_tokens(o):
    n = scoring._norm(o)
    if by_norm[n]:
        return sorted(by_norm[n])
    ids = {tok(w, add_special_tokens=False)["input_ids"][0] for w in (o, " " + o, o.capitalize(), " " + o.capitalize(), o.lower(), " " + o.lower())}
    ids = {i for i in ids if len(scoring._norm(tok.decode([i]))) >= 2}  # not a lone space or letter
    return sorted(ids | {i for x in accepted[n] if len(x) >= 3 and x[:3] == n[:3] for i in by_norm[x]})

n_dev = Counter(stratum(q) for q in dev.values())
targets = {}
for i, q in [*train.items(), *dev.items()]:
    options = [option_tokens(o) for o in q["options"]]
    targets[i] = {"gold": options[q["options"].index(q["intermediate"])], "options": options, "gold_index": q["options"].index(q["intermediate"]), "weight": WEIGHTS[stratum(q)] / n_dev[stratum(q)] if q["split"] == "dev" and stratum(q) else 0.0}
json.dump(targets, open("data/sup_targets.json", "w"))
states = t.stack([t.load(f"acts/local/{i}.pt", mmap=True)[:, -1].clone() for i in pbar(dev, desc="dev states")])
save_file({"states": states.contiguous()}, "data/sup_dev.safetensors", metadata={"ids": json.dumps(list(dev))})
print(f"{green}targets for {len(targets)} questions; dev states {tuple(states.shape)}{endc}", {k: sum(len(v["gold"]) for v in targets.values()) / len(targets) for k in ["mean gold tokens"]})
subprocess.run(["scp", "-q", "-o", "LogLevel=ERROR", "data/sup_targets.json", "data/sup_dev.safetensors", "data/train.jsonl", "data/aritht.jsonl", "data/aritht2.jsonl", f"{BOX}:looplens/data/"], check=True)

#%% a trained lens from the box, and its votes at every visit on a split. Lines are judged 10 to a call, as in search.py's judge_lines, at the last token only.
def sup_lens(name, visits):
    """lens(model, h) for score_lens, from runs/sup/<name>.safetensors: h is [len(visits), d], one row per visit in this order."""
    with safe_open(f"runs/sup/{name}.safetensors", "pt", device="cuda") as f:
        P = {k: f.get_tensor(k)[list(visits)].float() for k in ("A", "B", "b", "alpha")}
        cfg = json.loads(f.metadata()["cfg"])
    if cfg["base"] == "jlens":
        with safe_open(hf_hub_download("eekay/looplens-jlens", "jlens-final-fw160/jlens.safetensors"), "pt") as f:
            J = t.stack([f.get_slice("J_mean")[6 if u in (18, 30) else u] for u in visits]).cuda().float()
    def lens(model, h):
        h = h.float()
        base = norm(t.einsum("vij,vj->vi", J, h).bfloat16() if cfg["base"] == "jlens" else h.bfloat16()).float()
        rms = h * h.pow(2).mean(-1, keepdim=True).rsqrt()
        return model.lm_head((P["alpha"][:, None] * base + t.einsum("vdr,vre,ve->vd", P["B"], P["A"], rms) + P["b"]).bfloat16())
    return lens

def line_votes(questions, name, lens, judge_model="luna-table"):
    """V [question, 48]: the option index each visit's line votes for at the last token (-1: none), judged 10 visits per call. Calls are cached in runs/<name>/."""
    subs, where = [], {}
    for i in pbar(questions, desc=f"read {name}"):
        toks = read(t.load(f"acts/local/{i}.pt", mmap=True), lens=lens, pos=-1)
        for v0 in range(0, 48, 10):
            where[f"{i}#{v0}"] = (i, range(v0, min(v0 + 10, 48)))
            subs.append({"id": f"{i}#{v0}", "readouts": [{"layer": v, "tokens": toks[v]} for v in where[f"{i}#{v0}"][1]]})
    judge = TableJudge() if judge_model == "luna-table" else None
    if judge:
        print(f"{name}: luna has never judged {judge.unknown({k: questions[i] for k, (i, _) in where.items()}, subs):.1%} of these tokens against their options")
    card = ThreadPoolExecutor().submit(evaluate, subs, name=name, model=judge_model, judge=judge, questions={k: questions[i] for k, (i, _) in where.items()}, out_dir=f"runs/{name}").result()
    print(f"judge calls made {card['run']['judge_calls_made']}, reused {card['run']['judge_calls_reused']}, cost ${card['run']['judge_cost_usd']}")
    ids = list(questions)
    V = np.full((len(ids), 48), -1)
    for r in map(json.loads, open(f"runs/{name}/results.jsonl")):
        i, visits = where[r["id"]]
        for v in visits:
            o = r["layer_votes"].get(str(v))
            V[ids.index(i), v] = questions[i]["options"].index(o) if o else -1
    return V

def best_lines(questions, V, max_lines=10):
    """search.py's hill climb on the headline score over sets of at most max_lines visits. Returns (visits, offline score)."""
    ids = list(questions)
    gold = np.array([questions[i]["options"].index(questions[i]["intermediate"]) for i in ids])
    n = Counter(stratum(questions[i]) for i in ids)
    w = np.array([WEIGHTS[stratum(questions[i])] / n[stratum(questions[i])] if stratum(questions[i]) else 0.0 for i in ids])
    def score(cols):
        if not cols: return 0.0
        count = (V[:, cols, None] == np.arange(5)).sum(1)
        g = count[np.arange(len(gold)), gold].copy()
        count[np.arange(len(gold)), gold] = -1
        return float(w @ (g > count.max(1)))
    cols, best = [], 0.0
    while True:
        moves = [cols[:k] + cols[k + 1:] for k in range(len(cols))] + ([cols + [v] for v in range(48) if v not in cols] if len(cols) < max_lines else [])
        moves += [cols[:k] + cols[k + 1:] + [v] for k in range(len(cols)) for v in range(48) if v not in cols]
        top = max(moves, key=score)
        if score(top) <= best:
            return sorted(cols), best
        cols, best = top, score(top)

def visit_label(visits):
    """[33, 34, 35, 43] -> 'v33-35,43'"""
    runs, out = [], []
    for v in sorted(visits):
        if runs and v == runs[-1][-1] + 1: runs[-1].append(v)
        else: runs.append([v])
    return "v" + ",".join(f"{r[0]}-{r[-1]}" if len(r) > 1 else str(r[0]) for r in runs)

#%% each lens's lines on dev under the luna table, the best set of at most 10, and that set scored as a submission (all its lines in one judge call), with the luna table
NAMES = {"J256o": "sup-jlens-tr2880-r256o", "L256": "sup-logit-tr2880-r256", "J256o-at": "sup-jlens-tr3271-r256o"}  # box run name -> lens name. tr3271 adds data/aritht.jsonl
found = {}
for run, lens_name in NAMES.items():
    V = line_votes(dev, f"lines_dev_{lens_name}", sup_lens(run, range(48)))
    visits, s = best_lines(dev, V)
    found[run] = visits
    print(f"{cyan}{lens_name}: best set {s:.3f} offline at {visits}{endc}")
    _, r = score_lens(dev, "acts/local", name=f"dev_{lens_name}_search-dev", lens=sup_lens(run, visits), visits=visits, label=f"{lens_name}/search-dev@last" if run == "L256" else None)  # the J-lens lenses are on the dashboard through their luna runs below; the logit-base lens has only this run
    h, by = headline(dev, r)
    print(f"{cyan}{lens_name}: dev headline {h:.3f}{endc}", {k: f"{p}/{n}" for k, (p, n) in by.items()}, f"multilingual {np.mean([r[i]['pass'] for i, q in dev.items() if q['family'] == 'multilingual']):.2f}")

#%% the leading lens's 48 lines on dev judged by gpt-6-luna (3,985 calls, about $1.75), the best set under luna's votes, and that set scored as a submission with luna
RUN, LENS = "J256o", "sup-jlens-tr2880-r256o"
V_luna = line_votes(dev, f"lines_dev_{LENS}_luna", sup_lens(RUN, range(48)), judge_model="gpt-6-luna")
V_table = line_votes(dev, f"lines_dev_{LENS}", sup_lens(RUN, range(48)))
print(f"the table and luna give the same vote on {np.mean(V_luna == V_table):.1%} of lines")
visits, s = best_lines(dev, V_luna)
print(f"{cyan}{LENS}: best set under luna {s:.3f} offline at {visits}{endc}")
_, r = score_lens(dev, "acts/local", name=f"dev_{LENS}_search-dev-luna", lens=sup_lens(RUN, visits), visits=visits, judge_model="gpt-6-luna", label=f"{LENS}/search-dev@last")
h, by = headline(dev, r)
print(f"{cyan}{LENS}: dev headline with luna {h:.3f}{endc}", {k: f"{p}/{n}" for k, (p, n) in by.items()}, f"multilingual {np.mean([r[i]['pass'] for i, q in dev.items() if q['family'] == 'multilingual']):.2f}")

#%% the chosen set on holdout, with gpt-6-luna, against Peter Lu's ink lens and our best searched entry. It shares the dev run's label, so the dashboard shows the two as one row.
holdout = load_set("holdout")
_, held = score_lens(holdout, "acts/local", name=f"holdout_{LENS}_search-dev-luna", lens=sup_lens(RUN, visits), visits=visits, judge_model="gpt-6-luna", label=f"{LENS}/search-dev@last")
h, by = headline(holdout, held)
print(f"{cyan}{LENS} on holdout: headline {h:.3f}{endc}", {k: f"{p}/{n}" for k, (p, n) in by.items()})
saved = lambda run: {r["id"]: r for r in map(json.loads, open(f"runs/{run}/results.jsonl"))}
for other in ["holdout_sup-peterlurf-v1_all", "holdout_jlens-final-fw160_mean_search-mixed", "holdout_starter_last"]:
    c = compare_lenses(holdout, saved(other), held)
    print(f"{purple}minus {other}: {c['diff']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]{endc}  only theirs {c['only_a']}  only ours {c['only_b']}")

#%% the lenses trained with the arithmetic sets in the test's wording, at the set chosen under the luna table, with gpt-6-luna on dev and on holdout, against the lens without them.
# sup-jlens-tr3271-r256o adds data/aritht.jsonl, sup-jlens-tr3675-r256o also data/aritht2.jsonl.
holdout = load_set("holdout")
saved = lambda run: {r["id"]: r for r in map(json.loads, open(f"runs/{run}/results.jsonl"))}
chosen = {}  # box run name -> (lens name, visits)
for RUN2, LENS2 in [("J256o-at", "sup-jlens-tr3271-r256o"), ("J256o-at2", "sup-jlens-tr3675-r256o")]:
    visits2, s2 = best_lines(dev, line_votes(dev, f"lines_dev_{LENS2}", sup_lens(RUN2, range(48))))
    chosen[RUN2] = (LENS2, visits2)
    print(f"{cyan}{LENS2}: best set under the table {s2:.3f} offline at {visits2}{endc}")
    for split, qs in [("dev", dev), ("holdout", holdout)]:
        _, r2 = score_lens(qs, "acts/local", name=f"{split}_{LENS2}_search-dev-luna", lens=sup_lens(RUN2, visits2), visits=visits2, judge_model="gpt-6-luna", label=f"{LENS2}/search-dev@last")
        h, by = headline(qs, r2)
        print(f"{cyan}{LENS2} on {split} with luna: headline {h:.3f}{endc}", {k: f"{p}/{n}" for k, (p, n) in by.items()})
        for other in [f"{split}_sup-jlens-tr2880-r256o_search-dev-luna", f"{split}_sup-peterlurf-v1_all", f"{split}_jlens-final-fw160_mean_search-mixed"]:
            c = compare_lenses(qs, saved(other), r2)
            print(f"{purple}  minus {other}: {c['diff']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]{endc}  only theirs {c['only_a']}  only ours {c['only_b']}")
#%% the entry's lens at its chosen visits: the weights in the entry's format (v<visit>.J, .A, .B, .b, .alpha, in fp16), uploaded to the private Hub repo eekay/looplens-sup.
# The entry (looped-lens-challenge/submission_sup) applies them with lenses.sup_lens; this cell checks that it gives the same top 10 as sup_lens on the dev states.
def export(run, lens_name, visits):
    with safe_open(f"runs/sup/{run}.safetensors", "pt") as f:
        P = {k: f.get_tensor(k) for k in ("A", "B", "b", "alpha")}
    with safe_open(hf_hub_download("eekay/looplens-jlens", "jlens-final-fw160/jlens.safetensors"), "pt") as f:
        J = {v: f.get_slice("J_mean")[6 if v in (18, 30) else v] for v in visits}
    out = {}
    for v in visits:
        out |= {f"v{v}.J": J[v].half().contiguous(), f"v{v}.A": P["A"][v].half().contiguous(), f"v{v}.B": P["B"][v].half().contiguous(), f"v{v}.b": P["b"][v].half().contiguous(), f"v{v}.alpha": P["alpha"][v].reshape(1).half()}
    path = f"runs/sup/{lens_name}.safetensors"
    save_file(out, path, metadata={"visits": json.dumps(visits), "run": run})
    return path, out

RUN_E = "J256o-at"  # sup-jlens-tr3271-r256o. It ties sup-jlens-tr3675-r256o (dev 0.887 against 0.897, holdout 0.844 against 0.830), and its entry was tested first.
LENS_E, visits = chosen[RUN_E]
path, W = export(RUN_E, LENS_E, visits)
dev_states = t.stack([t.load(f"acts/local/{i}.pt", mmap=True)[visits, -1].clone() for i in dev]).cuda()
ours = sup_lens(RUN_E, visits)
agree = []
for n in range(len(dev_states)):
    a = ours(local, dev_states[n]).topk(10).indices
    b = t.stack([entry_lenses.sup_lens(local, dev_states[n, k], {key: W[f"v{v}.{key}"] for key in ("J", "A", "B", "b", "alpha")}).topk(10).indices for k, v in enumerate(visits)])
    agree.append((a == b).float().mean().item())
print(f"the entry's lens gives the same top-10 token at the same rank as sup_lens on {np.mean(agree):.1%} of (dev question, visit, rank)")
api = HfApi()
api.create_repo("eekay/looplens-sup", private=True, exist_ok=True)
api.upload_file(path_or_fileobj=path, path_in_repo=f"{LENS_E}/lens.safetensors", repo_id="eekay/looplens-sup")
print(f"{green}uploaded {path} ({os.path.getsize(path) / 1e6:.0f} MB) to eekay/looplens-sup/{LENS_E}/lens.safetensors{endc}")
