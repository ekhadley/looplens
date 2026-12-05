#%% E7: headroom for choosing a line's 10 tokens some other way than the lens's top 10. A line is one (visit, token position) read with the logit lens, and it votes for
# the option named by its best-ranked token, so another choice of tokens can only gain on lines whose top 10 name a distractor before gold, or name nothing.
# For each line this finds the best rank (down to 1000) at which a token names each option under the luna-table judge (utils.TableJudge), then scores two oracles
# at depth K. "first named": a line votes for the first option named in its top K, as if every token that names no option were taken out of the line.
# "gold anywhere": a line votes for gold whenever a token in its top K names gold. At K = 10 both are the real score.
from collections import Counter, defaultdict
from glob import glob

from mechtools import *

from utils import load_set, headline, compare_lenses, logit_lens, local, tok, TableJudge, parse_judge_prompt, scoring, stratum, U, STARTER_VISITS

ENTRY = [(1, "qmark"), (12, "qmark"), (24, "second_last"), (36, "second_last"), (41, "second_last"), (43, "last"), (44, "second_last"), (45, "last"), (46, "qmark"), (47, "qmark")]  # submission/main.py's READS
SETS = {"entry": ENTRY, "starter": [(v, "last") for v in STARTER_VISITS]}
DEPTHS = [10, 20, 50, 100, 1000]
NONE = 10**6  # the rank of an option that no token in the top 1000 names
t.set_grad_enabled(False)

VOCAB = [tok.decode([i]) for i in pbar(range(U.shape[0]), desc="decode vocabulary")]
WORD = [scoring._norm(s.replace("\n", "\\n")) for s in VOCAB]  # a token's normal form as the judge's prompt shows it
IDS = defaultdict(list)  # normal form -> token ids
for i, w in enumerate(WORD):
    IDS[w].append(i)
NAMING = defaultdict(set)  # option's normal form -> the normal forms that luna counts as naming it
for w, o in TableJudge().table:
    NAMING[o].add(w)

def naming_ids(option):
    """The token ids that name an option under the luna table: its own normal form, or a pair in the table."""
    o = scoring._norm(option)
    return t.tensor([i for w in {o} | NAMING[o] for i in IDS.get(w, [])], dtype=t.long, device="cuda")

def rule_positions(text):
    """search.py's rules: the last token, the last '?' (else the last token), the token before it, the second to last token."""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    qs = [i for i, j in enumerate(ids) if "?" in VOCAB[j]]
    n = len(ids)
    return {"last": n - 1, "qmark": qs[-1] if qs else n - 1, "before_q": qs[-1] - 1 if qs else n - 1, "second_last": n - 2}

def option_ranks(q, lines):
    """[lines, options]: the 0-based rank of the best token naming each option on each line, or NONE."""
    A, at = t.load(f"acts/local/{q['id']}.pt"), rule_positions(q["model_input"])
    top = logit_lens(local, t.stack([A[v, at[r]] for v, r in lines]).cuda()).float().topk(1000).indices
    hits = [t.isin(top, naming_ids(o)) for o in q["options"]]
    return t.stack([t.where(h.any(1), h.int().argmax(1), NONE) for h in hits], 1).cpu()

def passes(q, R, K, oracle="first named"):
    """The leaderboard's plurality rule on lines truncated to depth K. A line whose best token names two options casts no vote."""
    gold, votes = q["options"].index(q["intermediate"]), Counter()
    for r in R.tolist():
        if oracle == "gold anywhere" and r[gold] < K:
            votes[gold] += 1
        elif min(r) < K and r.count(min(r)) == 1:
            votes[r.index(min(r))] += 1
    return votes[gold] > max((n for k, n in votes.items() if k != gold), default=0)

#%% the ranks of every line in both splits, and a check that K = 10 gives the real runs' verdicts

splits = {s: load_set(s) for s in ["dev", "holdout"]}
R = {(s, name): {i: option_ranks(q, lines) for i, q in pbar(qs.items(), desc=f"{s} {name}")} for s, qs in splits.items() for name, lines in SETS.items()}
for (s, name), run in [(("dev", "entry"), "dev_entry-e3"), (("holdout", "entry"), "holdout_entry-e3"), (("holdout", "starter"), "holdout_starter_last")]:
    real = {r["id"]: r["pass"] for r in map(json.loads, open(f"runs/{run}/results.jsonl"))}
    differ = [i for i, q in splits[s].items() if passes(q, R[s, name][i], 10) != real[i]]
    print(f"{run}: K=10 gives the real verdict on {len(splits[s]) - len(differ)} of {len(splits[s])} questions", differ[:5])

#%% headline under each oracle and depth

for (s, name), ranks in R.items():
    qs = splits[s]
    for oracle in ["first named", "gold anywhere"]:
        print(f"{s:8s} {name:8s} {oracle:14s}", "  ".join(f"K={K}: {headline(qs, {i: {'pass': passes(q, ranks[i], K, oracle)} for i, q in qs.items()})[0]:.3f}" for K in DEPTHS))

#%% what the lines do at depth 10, and where the next named option is on lines that name nothing in their top 10

for (s, name), ranks in R.items():
    qs = splits[s]
    kinds = Counter()
    for i, q in qs.items():
        if stratum(q) is None:
            continue
        gold = q["options"].index(q["intermediate"])
        for r in ranks[i].tolist():
            first, others = r[gold], min(x for k, x in enumerate(r) if k != gold)
            depth = "top 10" if min(r) < 10 else "11-50" if min(r) < 50 else "51-1000" if min(r) < NONE else "nowhere"
            kinds[depth, "gold" if first < others else "distractor" if others < first else "tie" if first < NONE else "-"] += 1
    n = sum(kinds.values())
    print(f"{s} {name} ({n} lines):", ", ".join(f"{d} {w}: {kinds[d, w] / n:.1%}" for d in ["top 10", "11-50", "51-1000", "nowhere"] for w in ["gold", "distractor", "tie", "-"] if kinds[d, w]))

#%% cluster reranking: a line's 10 tokens chosen by vocabulary cluster (play.py's 1024 spherical k-means clusters of the unembedding rows). The clusters holding at least
# tau of the line's probability are taken in order of a key, each giving its m most probable tokens, and the lens's own top tokens fill the rest of the line.
# Keys: "evenness" is the entropy of the cluster's own distribution over its tokens divided by the log of its size, "effective" is exp of that entropy (the effective
# number of tokens), and "mass" is the cluster's probability, the control that spreads a line over clusters without favoring even ones.
LABELS = t.load("weights/vocab_clusters.pt").cuda()  # [vocab] cluster ids
SIZE = t.bincount(LABELS, minlength=int(LABELS.max()) + 1)
N_TOP = 20000  # the tokens a line's clusters give theirs from, by probability
SEEN = {scoring._norm(x) for path in glob("runs/*/judge_calls.jsonl") for call in map(json.loads, open(path)) if call["model"] == "gpt-6-luna" and call["parsed"] for line in parse_judge_prompt(call["user"])[0].values() for x in line}
UNSEEN = t.tensor([w not in SEEN for w in WORD], device="cuda")  # tokens luna has never judged, which the table can only call naming by an exact match
VARIANTS = [("lens top 10", None, 0, 0)] + [(f"{key}, mass >= {tau:g}, {m} per cluster", key, tau, m) for key in ["evenness", "effective", "mass"] for tau in [1e-3, 3e-3, 1e-2, 3e-2, 1e-1] for m in [1, 2, 3]]

def cluster_keys(p):
    """p [lines, vocab] -> {key: [lines, clusters]}, and each cluster's mass."""
    lab = LABELS.expand_as(p)
    mass = t.zeros(len(p), len(SIZE), device="cuda").scatter_add_(1, lab, p)
    H = mass.clamp_min(1e-30).log() - t.zeros_like(mass).scatter_add_(1, lab, p * p.clamp_min(1e-30).log()) / mass.clamp_min(1e-30)
    return {"evenness": t.where(SIZE > 1, H / SIZE.log(), 0), "effective": H.exp(), "mass": mass}, mass

def rank_in_cluster(lab):
    """lab [lines, n]: the cluster of each token, tokens in descending probability. Returns each token's rank within its cluster on its line."""
    o = lab.argsort(dim=1, stable=True)
    sl, idx = lab.gather(1, o), t.arange(lab.shape[1], device="cuda").expand_as(lab)
    start = t.where(t.cat([t.ones_like(sl[:, :1], dtype=t.bool), sl[:, 1:] != sl[:, :-1]], 1), idx, 0).cummax(1).values
    return t.empty_like(o).scatter_(1, o, idx - start)

def cluster_readouts(top_i, rank_in, keys, mass):
    """[variants, lines, 10] token ids, one readout per entry of VARIANTS: the lens's top 10, then for each cluster variant the clusters with mass >= tau by descending
    key, m tokens each, with the lens's top tokens filling the rest of the line."""
    cv = VARIANTS[1:]
    K = t.stack([keys[key].masked_fill(mass < tau, -t.inf) for _, key, tau, _ in cv])  # [variants, lines, clusters]
    m = t.tensor([m for *_, m in cv], device="cuda")[:, None, None]
    lab = LABELS[top_i].expand(len(cv), -1, -1)
    pos = K.argsort(2, descending=True).argsort(2).gather(2, lab)
    chosen = (K.gather(2, lab) > -t.inf) & (rank_in < m)
    score = t.where(chosen, pos * m + rank_in, 10**9 + t.arange(top_i.shape[1], device="cuda"))
    return t.cat([top_i[None, :, :10], top_i.expand(len(cv), -1, -1).gather(2, score.topk(10, 2, largest=False).indices)])

def ranks_of(ids, naming):
    """[..., options]: the 0-based rank of the first token naming each option in each line of ids [..., 10], or NONE."""
    hits = [t.isin(ids, n) for n in naming]
    return t.stack([t.where(h.any(-1), h.int().argmax(-1), NONE) for h in hits], -1).cpu()

#%% every variant on both splits and both line sets

C = {(s, name): {v: {} for v, *_ in VARIANTS} for s in splits for name in SETS}
unseen = Counter()
for (s, name), res in C.items():
    for i, q in pbar(splits[s].items(), desc=f"{s} {name}"):
        A, at = t.load(f"acts/local/{i}.pt"), rule_positions(q["model_input"])
        p = logit_lens(local, t.stack([A[v, at[r]] for v, r in SETS[name]]).cuda()).float().softmax(-1)
        top_i = p.topk(N_TOP).indices
        keys, mass = cluster_keys(p)
        ids = cluster_readouts(top_i, rank_in_cluster(LABELS[top_i]), keys, mass)
        ranks, un = ranks_of(ids, [naming_ids(o) for o in q["options"]]), UNSEEN[ids].float().mean((1, 2)).tolist()
        for k, (v, *_) in enumerate(VARIANTS):
            res[v][i] = {"pass": passes(q, ranks[k], 10)}
            unseen[s, name, v] += un[k] / len(splits[s])

#%% dev: every variant's headline, and the share of its tokens luna has never judged. Then the best of each key on holdout, against the lens's top 10.

for name in SETS:
    base = headline(splits["dev"], C["dev", name]["lens top 10"])[0]
    rows = sorted(((headline(splits["dev"], C["dev", name][v])[0], v) for v, *_ in VARIANTS), reverse=True)
    print(f"\n{name}: dev, lens top 10 = {base:.3f}")
    for h, v in rows:
        print(f"  {h:.3f} {h - base:+.3f}  unseen {unseen['dev', name, v]:.1%}  {v}")
    for key in ["evenness", "effective", "mass"]:
        best = max((v for v, k, *_ in VARIANTS if k == key), key=lambda v: headline(splits["dev"], C["dev", name][v])[0])
        c = compare_lenses(splits["holdout"], C["holdout", name]["lens top 10"], C["holdout", name][best])
        print(f"  holdout, best {key} on dev ({best}): {c['b']:.3f}, {c['diff']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] against {c['a']:.3f}")
