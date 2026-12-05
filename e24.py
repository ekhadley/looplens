#%% E24: reading the finished block sums and the sublayer inputs. The box side is box_e24.py; its states are in eekay/looplens-acts under e24/, its lenses in eekay/looplens-sup under e24/.
# Read sites, each labelled with the one visit it belongs to: "enter v" is the active block entering visit v (acts/local, box_sup.py states), "leave v" the active block leaving visit v
# (the finished block-3 sum of a pass for v = 17, 29, 41), "attn v" and "moe v" the mixed inputs that visit v's attention and MoE sublayers read.
# Every source here is read at the v2 entry's position (a chat prompt's appended <|content_text|>, else the last token) and its lines are judged with the luna table through lineups.py,
# whose token caches (runs/lineups/<set>_<source>_tokens.json) this script writes for the new sources.
#   python e24.py read logit|trained <set> ...   the token caches of the new sources
#   python e24.py table    per-line gold vote rates by family, new sites against the entering states beside them
#   python e24.py swap     the v2 entry with one line swapped for, or one line added from, a new site
import hashlib
import pickle
import sys

from huggingface_hub import hf_hub_download
from safetensors import safe_open

from mechtools import *

from utils import local, logit_lens, TableJudge
import lineups
from lineups import QS, GOLD, GROUPS, V, VOCAB, votes, passes, routed, lines, add_sup, sup_lens, is_chat, gate_groups

TEST = ["clean", "arith2", "arith2b"]
KINDS = {"leave": 1, "attn": 49, "moe": 97}  # run_visits source of a site at visit v: KINDS[kind] + v
LENSES = {"gen": "e24-gen", "a2": "e24-a2"}  # the lenses box_sup.py train made on the slot layout of box_e24.py
os.makedirs("runs/e24", exist_ok=True)

# lineups.votes builds a TableJudge, which parses every luna call in runs/ (1 GB, over 3 GB of memory), on each call. Tav's memory is shared, so `python e24.py judge` builds
# it once into runs/e24/luna_table.pkl (run on a box with utils.py, weights/, final-evals/ and runs/*/judge_calls.jsonl; luna-table-55387300), and every other stage judges with that copy.
if sys.argv[1:] == ["judge"]:
    pickle.dump(TableJudge(), open("runs/e24/luna_table.pkl", "wb"))
else:
    JUDGE = pickle.load(open("runs/e24/luna_table.pkl", "rb"))
    lineups.TableJudge = lambda: JUDGE

def fetch(name, repo, kind=None):
    return hf_hub_download(repo, f"e24/{name}", repo_type=kind, local_dir="runs/e24/hub")

def sites(s):
    """Chunks of [<=200, 145, d]: every run_visits source of the set's questions at the read position, read 200 questions at a time to keep memory low on Tav, with the slot
    layout's source per slot. From runs/e24/ (copied from the box; also in eekay/looplens-acts under e24/)."""
    with safe_open(f"runs/e24/{s}_sites.safetensors", "pt") as f:
        assert json.loads(f.metadata()["ids"]) == list(QS[s]) and json.loads(f.metadata()["srcs"]) == list(range(145)), s
        slots, X = json.loads(f.metadata()["slots"]), f.get_slice("cstates")
        for k in range(0, len(QS[s]), 200): yield X[k:k + 200], slots

def slot_name(src, k):
    """The site a slot of the trained lenses reads: (kind, visit). Slots from 15 on read the entering state of their own number."""
    if k >= 15: return ("enter", k)
    kind = max((kd for kd, o in KINDS.items() if src >= o), key=KINDS.get)
    return (kind, src - KINDS[kind])

def write_tokens(src, s, per_q):
    """per_q {question id: {visit: top 10 token strings}} into lineups.py's cache for source src."""
    json.dump(per_q, open(f"runs/lineups/{s}_{src}_tokens.json", "w"), ensure_ascii=False)

def top10(scores):
    return [[VOCAB[j] for j in row] for row in scores.topk(10).indices.tolist()]

#%% read logit|trained: the logit lens at every leaving state, attention input and MoE input (labelled by visit), or the trained lenses at their slots
if __name__ == "__main__" and sys.argv[1] == "read":
    which = sys.argv[2]
    for name in LENSES.values() if which == "trained" else []:
        for ext in ("safetensors", "json"):
            if not os.path.exists(f"runs/sup/{name}.{ext}"): os.symlink(os.path.abspath(fetch(f"{name}.{ext}", "eekay/looplens-sup")), f"runs/sup/{name}.{ext}")
    for s in sys.argv[3:]:  # one set per run keeps memory under 2 GB. The entering states here match box_sup.py's (cosine median 0.9996 clean, 0.9998 arith2, 1.0000 arith2b)
        out = {kind: {} for kind in [*KINDS, "leave-z"]}
        trained = {f"{key}-{kind}": {} for key in LENSES for kind in ["enter", *KINDS]}
        lens = {key: sup_lens(name)[0] for key, name in LENSES.items()} if which == "trained" else {}
        chunks = sites(s)
        for k, i in enumerate(pbar(QS[s], desc=f"read {s}")):
            if k % 200 == 0: X, slots = next(chunks)
            x = X[k % 200].cuda()
            for kind, o in KINDS.items() if which == "logit" else []:
                out[kind][i] = dict(enumerate(top10(logit_lens(local, x[o:o + 48]))))
            if which == "logit":  # the leaving states with coordinate 2027 set to zero before the norm (Goodfire: it carries about 46% of the normed squared norm, and spikes leaving 17 and 29)
                out["leave-z"][i] = dict(enumerate(top10(logit_lens(local, x[1:49].index_fill(-1, t.tensor([2027], device="cuda"), 0)))))
            for key, f in lens.items():
                toks = top10(f(local, x[slots]))
                for slot, src in enumerate(slots):
                    kind, v = slot_name(src, slot)
                    trained[f"{key}-{kind}"].setdefault(i, {})[v] = toks[slot]
        for kind, per_q in out.items() if which == "logit" else []: write_tokens(f"e24-logit-{kind}", s, per_q)
        for src, per_q in trained.items() if which == "trained" else []: write_tokens(f"e24-{src}", s, per_q)

#%% shared by table and swap
SPLIT = {s: np.array([q["split"] for q in QS[s].values()]) if s == "clean" else np.array(["dev" if int(hashlib.md5(i.split("-", 2)[2].encode()).hexdigest(), 16) % 2 else "holdout" for i in QS[s]]) for s in TEST}  # arithmetic: halves by expression, so the renders of one expression share a half
FOCUS = {"clean": ["two-hop", "typo", "entity", "processing", "multilingual"], "arith2": ["arith2-eq", "arith2-ceq", "arith2-c", "arith2-wsb", "arith2-cc"], "arith2b": ["arith2-tight", "arith2-eqn", "arith2-ceqn", "arith2-what"]}
GROUPS["clean"]["hop-new"] = np.array([q["family"] == "multihop" and q["source"] == "new" for q in QS["clean"].values()])  # our own two-hop questions, which share templates with the training sets and are left out of the headline
NEAR = [12, 13, 16, 17, 18, 24, 25, 28, 29, 30, 36, 37, 40, 41, 42]

def hit(src, s, v):
    """[question]: whether the source's line at visit v votes for the gold option (luna table), or None where the source has no line at v."""
    if (src, s) not in V: V[src, s] = votes(src, s)
    return None if (V[src, s][:, v] == -2).all() else V[src, s][:, v] == GOLD[s]

def boot(a, b, n=10000):
    """b minus a in pass rate over paired questions, with a 95% bootstrap interval."""
    d = b.astype(float) - a.astype(float)
    idx = np.random.default_rng(0).integers(0, len(d), (n, len(d)))
    return d.mean(), np.percentile(d[idx].mean(1), [2.5, 97.5])

#%% table: per-line gold vote rates at the new sites and the entering states beside them, logit lens and trained lenses
if __name__ == "__main__" and sys.argv[1] == "table":  # table logit: the logit lens only; table all: the trained lenses too
    add_sup("gen2-L-a1", "a2x-L")
    rows = {}
    for s in TEST:
        trained = "gen" if s == "clean" else "a2"
        old = "gen2-L-a1" if s == "clean" else "a2x-L"
        cols = {"enter": "logit@c", "leave": "e24-logit-leave", "leave no 2027": "e24-logit-leave-z", "attn": "e24-logit-attn", "moe": "e24-logit-moe"}
        if sys.argv[2] == "all": cols |= {f"{trained} enter (v2)": old, f"{trained} enter (rerun)": f"e24-{trained}-enter", f"{trained} leave": f"e24-{trained}-leave", f"{trained} attn": f"e24-{trained}-attn", f"{trained} moe": f"e24-{trained}-moe"}
        for g in FOCUS[s] + (["hop-new"] if s == "clean" else []):
            m = GROUPS[s][g]
            print(f"\n{s} {g} ({m.sum()} questions): share of questions whose line votes for gold")
            print(f"{'visit':>5s} " + " ".join(f"{c:>17s}" for c in cols))
            for v in range(48):
                cells = {c: None if hit(src, s, v) is None else float(hit(src, s, v)[m].mean()) for c, src in cols.items()}
                rows[f"{s}/{g}/{v}"] = cells
                if v in NEAR: print(f"{v:>5d} " + " ".join(f"{'':>17s}" if x is None else f"{x:>17.3f}" for x in cells.values()))
    json.dump(rows, open(f"runs/e24/table_{sys.argv[2]}.json", "w"))

#%% swap: the v2 entry (lineups.V2) with one line of a route swapped for a new line, or a new line added, scored as the routed entry on the test sets (luna table).
# Plain-text route (two-hop, typo, other languages): candidates are the general lens and the logit lens at the new sites. Two-step arithmetic route: the arithmetic lens and the logit lens.
# Candidates are ranked on dev (clean's split; the arithmetic sets are halved by expression; two-hop for the plain route, all six plain renders summed for the arithmetic route) and the leaders are checked on holdout against the v2 entry, paired.
def variants(lineup, cands):
    """{name: lineup}: lineup with each line removed, each line swapped for each candidate whose visit is free, and with each candidate added while there are fewer than 10 lines."""
    out = {f"- {line[0]}@{line[1]}": lineup[:k] + lineup[k + 1:] for k, line in enumerate(lineup)}  # removals, for scale
    for c in cands:
        for k, line in enumerate(lineup):
            rest = lineup[:k] + lineup[k + 1:]
            if c[1] not in {v for _, v in rest}: out[f"{line[0]}@{line[1]} -> {c[0]}@{c[1]}"] = rest + [c]
        if len(lineup) < 10 and c[1] not in {v for _, v in lineup}: out[f"+ {c[0]}@{c[1]}"] = lineup + [c]
    return out

if __name__ == "__main__" and sys.argv[1:] == ["swap"]:
    add_sup("gen2-L-a1", "a2x-L")
    V2 = lineups.V2
    report = {}
    for route, key, sets, groups in [("plain", "gen", ["clean"], {"clean": ["two-hop", "hop-new", "typo", "multilingual"]}), ("arith2", "a2", ["arith2", "arith2b"], {"arith2": ["arith2-eq", "arith2-ceq", "arith2-c"], "arith2b": ["arith2-tight", "arith2-eqn", "arith2-ceqn"]})]:
        cands = [(f"e24-{who}-leave", v) for who in (key, "logit") for v in (17, 29, 41)] + [(f"e24-{who}-{kind}", v) for who in (key, "logit") for kind in ("attn", "moe") for v in (12, 13, 24, 25, 36, 37)]
        base = {s: routed(V2)(s) for s in sets}
        ranked = []
        for name, lineup in variants(V2[route], cands).items():
            p = {s: routed(V2 | {route: lineup})(s) for s in sets}
            cell = {f"{s}/{g}/{sp}": (int(p[s][GROUPS[s][g] & (SPLIT[s] == sp)].sum()), int(base[s][GROUPS[s][g] & (SPLIT[s] == sp)].sum())) for s in sets for g in groups[s] for sp in ("dev", "holdout")}
            rank_on = ["clean/two-hop"] if route == "plain" else [f"{s}/{g}" for s in sets for g in groups[s]]  # what the route is ranked on: two-hop, or the sum over the plain arithmetic renders
            ranked.append((sum(cell[f"{k}/dev"][0] for k in rank_on), name, lineup, p, cell))
        ranked.sort(key=lambda r: -r[0])
        print(f"\n{route} route: {len(ranked)} variants. Base v2 counts (dev/holdout): " + " ".join(f"{s}/{g} {int(base[s][GROUPS[s][g] & (SPLIT[s] == 'dev')].sum())}/{int(base[s][GROUPS[s][g] & (SPLIT[s] == 'holdout')].sum())} of {int((GROUPS[s][g] & (SPLIT[s] == 'dev')).sum())}/{int((GROUPS[s][g] & (SPLIT[s] == 'holdout')).sum())}" for s in sets for g in groups[s]))
        report[route] = []
        for n_dev, name, lineup, p, cell in ranked[:12]:
            diffs = {}
            for s in sets:
                for g in groups[s]:
                    for sp in ("dev", "holdout", "all"):
                        m = GROUPS[s][g] & ((SPLIT[s] == sp) if sp != "all" else True)
                        d, ci = boot(base[s][m], p[s][m])
                        diffs[f"{s}/{g}/{sp}"] = (float(d), ci.tolist())
            report[route].append({"name": name, "lineup": lineup, "counts": cell, "diffs": diffs})
            print(f"{name:45s} " + " ".join(f"{k.split('/', 1)[1]} {v[0]:+.3f} [{v[1][0]:+.3f},{v[1][1]:+.3f}]" for k, v in diffs.items() if not k.endswith("/all")), flush=True)
    json.dump(report, open("runs/e24/swap.json", "w"))
