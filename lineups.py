#%% E17: lineups read at one token position and fixed by rule, with no line chosen on a test set. A line is one visit of one lens; a lineup is at most 10 lines with distinct visits.
# Every lens here is read at all its visits at the last token (a "?" source reads at the last "?", for E16) on the local test set, the broad readout set and the candidate
# families, and each line's votes are judged once with the luna table. A lineup's score is then offline: a question passes when the gold option has strictly the most votes.
# score_lineup scores a lineup as a real submission (all its lines in one judge call), for confirming the leading ones with gpt-6-luna.
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file

from mechtools import *

from utils import tok, U, norm, local, logit_lens, fitted_jlens, TableJudge, WEIGHTS, stratum, data
from lens_eval.run import evaluate

# set -> (questions, the folder of its NDIF acts). arith2 (trainset2.py: workspace-bench's two-step arithmetic in five renders, the likely content of dataset A) has no NDIF acts.
# Each set also has states from a box (box_sup.py states, runs/sup/<set>_states.safetensors) at three positions: the last token, the last "?", and for a chat prompt the
# <|content_text|> token appended after <|message_model|>. A source whose rule is "content", and every source on a set without acts, is read from those.
SETS = {"clean": ("data/clean.jsonl", "acts/local"), "broad": ("data/broad.jsonl", "acts/cand"), "cand": ("data/cand.jsonl", "acts/cand"), "arith2": ("data/arith2.jsonl", None), "arith2h": ("data/arith2h.jsonl", None), "arith2b": ("data/arith2b.jsonl", None)}  # arith2h: the same questions with the final answer and an operand among the options. arith2b: four more renders
QS = {s: data.read_questions(path) for s, (path, _) in SETS.items() if os.path.exists(path)}
SETS = {s: v for s, v in SETS.items() if s in QS}
VOCAB = tok.batch_decode([[i] for i in range(len(U))])
os.makedirs("runs/lineups", exist_ok=True)

def sup_lens(name):
    """A sup lens from box_sup.py (runs/sup/<name>.safetensors) at all 48 visits: lens(model, h) with h [48, d]."""
    with safe_open(f"runs/sup/{name}.safetensors", "pt", device="cuda") as f:
        P = {k: f.get_tensor(k).float() for k in ("A", "B", "b", "alpha")}
        cfg = json.loads(f.metadata()["cfg"])
    if cfg["base"] == "jlens":
        with safe_open(hf_hub_download("eekay/looplens-jlens", "jlens-final-fw160/jlens.safetensors"), "pt") as f:
            J = t.stack([f.get_slice("J_mean")[6 if u in (18, 30) else u] for u in range(48)]).cuda().float()
    def lens(model, h):
        h = h.float()
        base = norm(t.einsum("vij,vj->vi", J, h).bfloat16() if cfg["base"] == "jlens" else h.bfloat16()).float()
        rms = h * h.pow(2).mean(-1, keepdim=True).rsqrt()
        return model.lm_head((P["alpha"][:, None] * base + t.einsum("vdr,vre,ve->vd", P["B"], P["A"], rms) + P["b"]).bfloat16())
    return lens, list(range(48)), cfg.get("pos", "last")  # the position it was trained at: last, qmark or content

def ink_lens():
    """Peter Lu's ink lens v1 (E8) at its 5 visits, in our numbering (his visit v + 1)."""
    w = load_file(hf_hub_download("Peterlurf/ink-lens", "ink_lens.safetensors", revision="21a090e0fa0c3e10e7c4c9d4eb4500b1a573080f"), device="cuda")
    his = sorted({int(k.split(".")[0][1:]) for k in w})
    A, B, b, alpha = (t.stack([w[f"v{v}.{k}"].float() for v in his]) for k in ("A", "B", "b", "alpha"))
    def lens(model, h):
        rms = h.float() * h.float().pow(2).mean(-1, keepdim=True).rsqrt()
        return model.lm_head((alpha[:, None] * norm(h).float() + t.einsum("vdr,vre,ve->vd", B, A, rms) + b).bfloat16())
    return lens, [v + 1 for v in his], "last"

# name -> a function giving (lens, visits, position rule). "e10" is sup-jlens-tr3271-r256o; add_sup adds a box run in runs/sup/ under its own name.
SOURCES = {"logit": lambda: (logit_lens, list(range(48)), "last"), "jlens": lambda: (fitted_jlens(range(48)), list(range(48)), "last"), "e10": lambda: sup_lens("J256o-at"), "ink": ink_lens}
SOURCES |= {f"{k}@{r[0]}": (lambda f=f, r=r: (*f()[:2], r)) for k, f in list(SOURCES.items()) for r in ("qmark", "content")}  # the same lenses at the last "?" (@q) and at the appended <|content_text|> token (@c)

def add_sup(*names):
    for name in names: SOURCES[name] = lambda name=name: sup_lens(name)

def position(q, rule):
    ids = tok(q["model_input"], add_special_tokens=False)["input_ids"]
    qs = [i for i, j in enumerate(ids) if "?" in tok.decode([j])]
    return qs[-1] if rule == "qmark" and qs else len(ids) - 1

def readouts(src, s):
    """{question id: {visit: top 10 tokens}} for one source on one set, kept in runs/lineups/<set>_<source>_tokens.json."""
    path = f"runs/lineups/{s}_{src}_tokens.json"
    if not os.path.exists(path):
        lens, visits, rule = SOURCES[src]()
        out, H = {}, None
        if rule == "content" or SETS[s][1] is None:
            with safe_open(f"runs/sup/{s}_states.safetensors", "pt") as f:
                assert json.loads(f.metadata()["ids"]) == list(QS[s]), f"{s}: the states file is for other questions"
                H = f.get_tensor({"last": "states", "qmark": "qstates", "content": "cstates"}[rule])
        for k, (i, q) in enumerate(pbar(QS[s].items(), desc=f"read {s} {src}")):
            h = H[k, visits] if H is not None else t.load(f"{SETS[s][1]}/{i}.pt", mmap=True)[visits, position(q, rule)]
            top = lens(local, h.cuda()).topk(10).indices.tolist()
            out[i] = {v: [VOCAB[j] for j in row] for v, row in zip(visits, top)}
        json.dump(out, open(path, "w"), ensure_ascii=False)
    return {i: {int(v): toks for v, toks in r.items()} for i, r in json.load(open(path)).items()}

def votes(src, s):
    """V [question, 48] under the luna table: the option index the source's line at each visit votes for, -1 for no vote, -2 where the source has no line. Lines are judged 10 to a call."""
    toks, qs = readouts(src, s), QS[s]
    visits = sorted(next(iter(toks.values())))
    subs = [{"id": f"{i}#{k}", "readouts": [{"layer": v, "tokens": toks[i][v]} for v in visits[k:k + 10]]} for i in qs for k in range(0, len(visits), 10)]
    where = {sub["id"]: sub["id"].rsplit("#", 1)[0] for sub in subs}
    judge = TableJudge()
    print(f"{s} {src}: luna has never judged {judge.unknown({k: qs[i] for k, i in where.items()}, subs):.1%} of these tokens against their options")
    ThreadPoolExecutor().submit(evaluate, subs, name=f"lineups_{s}_{src}", model="luna-table", judge=judge, questions={k: qs[i] for k, i in where.items()}, out_dir=f"runs/lineups/{s}_{src}").result()
    V, ids = np.full((len(qs), 48), -2), list(qs)
    for r in map(json.loads, open(f"runs/lineups/{s}_{src}/results.jsonl")):
        i, k = where[r["id"]], int(r["id"].rsplit("#", 1)[1])
        for v in visits[k:k + 10]:
            o = r["layer_votes"].get(str(v))
            V[ids.index(i), v] = qs[i]["options"].index(o) if o else -1
    return V

def groups(s):
    """{group name: bool mask over the set's questions}: the groups a lineup is scored on."""
    qs = list(QS[s].values())
    kind, fam = np.array([q["groups"]["kind"] for q in qs]), np.array([q["family"] for q in qs])
    if s == "clean":
        st = np.array([stratum(q) or "" for q in qs])
        return {"entity": st == "readout-entity", "processing": st == "readout-processing", "two-hop": st == "multihop", "typo": fam == "typo", "multilingual": fam == "multilingual"}
    if s == "broad":
        arith = np.array([k.startswith("arith") for k in kind])
        return {"unseen kinds": ~arith, "broad arith": arith}
    return {f: fam == f for f in dict.fromkeys(fam)}

V = {}  # (source, set) -> votes
GOLD = {s: np.array([q["options"].index(q["intermediate"]) for q in QS[s].values()]) for s in SETS}
GROUPS = {s: groups(s) for s in SETS}
COLS = [(s, g) for s in SETS for g in GROUPS[s]]

def passes(lineup, s):
    """[question]: whether the gold option has strictly the most votes among the lineup's lines [(source, visit), ...]."""
    assert len(lineup) <= 10 and len({v for _, v in lineup}) == len(lineup), lineup
    for src in {src for src, _ in lineup}:
        if (src, s) not in V: V[src, s] = votes(src, s)
    cols = np.stack([V[src, s][:, v] for src, v in lineup], 1)
    assert (cols > -2).all(), f"a source has no line at one of {lineup}"
    count = (cols[:, :, None] == np.arange(5)).sum(1)
    g = count[np.arange(len(count)), GOLD[s]]
    count[np.arange(len(count)), GOLD[s]] = -1
    return g > count.max(1)

def score(lineup, sets=SETS):
    """{(set, group): (passed, n)} and the headline: entity and processing weighted 58/42 for B, two-hop for C, as utils.headline."""
    out = {}
    for s in sets:
        p = lineup(s) if callable(lineup) else passes(lineup, s)
        out |= {(s, g): (int(p[m].sum()), int(m.sum())) for g, m in GROUPS[s].items()}
    rate = lambda g: out["clean", g][0] / out["clean", g][1]
    return out, 0.29 * rate("entity") + 0.21 * rate("processing") + 0.5 * rate("two-hop") if "clean" in sets else float("nan")

def gate_groups(s, gate="gate44"):
    """[question]: the group that a gate (box_sup.py gate) gives each question of a set, from the box's states at the gate's visit and position."""
    with safe_open(f"runs/sup/{gate}.safetensors", "pt") as f:
        W, c, names, cfg = f.get_tensor("W").cpu(), f.get_tensor("c").cpu(), json.loads(f.metadata()["groups"]), json.loads(f.metadata()["cfg"])
    with safe_open(f"runs/sup/{s}_states.safetensors", "pt") as f:
        x = f.get_tensor({"last": "states", "qmark": "qstates", "content": "cstates"}[cfg["pos"]])[:, cfg["visit"]].float()
    return np.array(names)[((x * x.pow(2).mean(-1, keepdim=True).rsqrt()) @ W.T + c).argmax(-1).numpy()]

def is_chat(s):
    return np.array([q["model_input"].endswith("<|message_model|>") for q in QS[s].values()])

def routed(lineups, gate="gate44", gate_chat=False):
    """A routed entry as a function of the set, for score and table: a chat prompt is read with lineups["chat"] and plain text with lineups["plain"], except that a prompt
    the gate takes for two-step arithmetic is read with lineups["arith2"] (plain text only, or chat prompts too with gate_chat)."""
    def p(s):
        base = np.where(is_chat(s), passes(lineups["chat"], s), passes(lineups["plain"], s))
        return np.where((gate_groups(s, gate) == "arith2") & (gate_chat | ~is_chat(s)), passes(lineups["arith2"], s), base) if "arith2" in lineups else base
    return p

def score_lineup(lineup, s, name, judge_model="luna-table"):
    """A lineup scored as a submission on one set: all its lines in one judge call per question. Returns {question id: passed}. Calls are kept in runs/<name>/."""
    toks, qs = {src: readouts(src, s) for src in {src for src, _ in lineup}}, QS[s]
    subs = [{"id": i, "readouts": [{"layer": v, "tokens": toks[src][i][v]} for src, v in lineup]} for i in qs]
    card = ThreadPoolExecutor().submit(evaluate, subs, name=name, model=judge_model, judge=TableJudge() if judge_model == "luna-table" else None, questions=qs, out_dir=f"runs/{name}").result()
    print(f"{name}: judge calls made {card['run']['judge_calls_made']}, cost ${card['run']['judge_cost_usd']}")
    return {r["id"]: r["pass"] for r in map(json.loads, open(f"runs/{name}/results.jsonl"))}

def score_entry(lineups, s, name, label=None, judge_model="luna-table", gate="gate44", gate_chat=True):
    """A lineup, or a routed entry's {"chat", "plain", "arith2"} lineups, scored as a submission on one set: each question's lines in one judge call. Returns {question id: passed}.
    Calls are kept in runs/<name>/, and a label puts the run on the dashboard (dashboard.py), as score_lens does."""
    qs = QS[s]
    if isinstance(lineups, dict):
        a2, chat = (gate_groups(s, gate) == "arith2") & (gate_chat | ~is_chat(s)), is_chat(s)
        per_q = [lineups["arith2"] if a else lineups["chat"] if c else lineups["plain"] for a, c in zip(a2, chat)]
    else:
        per_q = [lineups] * len(qs)
    toks = {src: readouts(src, s) for src in {src for lineup in per_q for src, _ in lineup}}
    subs = [{"id": i, "readouts": [{"layer": v, "tokens": toks[src][i][v]} for src, v in lineup]} for i, lineup in zip(qs, per_q)]
    card = ThreadPoolExecutor().submit(evaluate, subs, name=name, model=judge_model, judge=TableJudge() if judge_model == "luna-table" else None, questions=qs, out_dir=f"runs/{name}").result()
    if label:
        json.dump({"label": label, "visits": sorted({v for lineup in per_q for _, v in lineup}), "pos": "appended", "judge": card["run"]["judge_model"], "date": str(date.today())}, open(f"runs/{name}/meta.json", "w"))
    return {r["id"]: r["pass"] for r in map(json.loads, open(f"runs/{name}/results.jsonl"))}

def table(lineups, sets=SETS):
    """Print one row per lineup {name: [(source, visit), ...]}: the headline and passed/n per group of the sets. Returns the rows."""
    cols = [c for c in COLS if c[0] in sets]
    print(f"{'lineup':34s} head  " + " ".join(f"{g[-9:]:>9s}" for _, g in cols))
    rows = {}
    for name, lineup in lineups.items():
        out, h = score(lineup, sets)
        rows[name] = {"lineup": None if callable(lineup) else lineup, "headline": h, **{f"{s}/{g}": v for (s, g), v in out.items()}}
        print(f"{name:34s} {h:.3f} " + " ".join(f"{out[c][0]:>5d}/{out[c][1]:<3d}" for c in cols), flush=True)
    return rows

lines = lambda src, visits: [(src, v) for v in visits]

#%% the lenses we have. Late lines of one lens, the trained lens with its arithmetic visits, late untrained lines with trained lines at other visits, and two references.
if __name__ == "__main__" and sys.argv[1:] == ["first"]:
    LINEUPS = {}
    for src in ["logit", "jlens", "e10"]:
        LINEUPS |= {f"{src} 44-47": lines(src, range(44, 48)), f"{src} 43-46": lines(src, range(43, 47)), f"{src} 43-47": lines(src, range(43, 48)), f"{src} 42-47": lines(src, range(42, 48))}
    LINEUPS |= {"e10 24,36,43-46": lines("e10", [24, 36, 43, 44, 45, 46]), "e10 24,36,43-47": lines("e10", [24, 36, 43, 44, 45, 46, 47]), "e10 20,24,34,36,41,43-47": lines("e10", [20, 24, 34, 36, 41, 43, 44, 45, 46, 47])}
    for base in ["logit", "jlens"]:
        LINEUPS |= {
            f"{base} 46,47 + e10 44,45": lines(base, [46, 47]) + lines("e10", [44, 45]),
            f"{base} 45-47 + e10 24,36,44": lines(base, [45, 46, 47]) + lines("e10", [24, 36, 44]),
            f"{base} 44-47 + e10 24,36,42,43": lines(base, [44, 45, 46, 47]) + lines("e10", [24, 36, 42, 43]),
            f"{base} 43-47 + e10 20,24,36,41,42": lines(base, [43, 44, 45, 46, 47]) + lines("e10", [20, 24, 36, 41, 42]),
            f"{base} 46,47 + e10 24,36,43-45": lines(base, [46, 47]) + lines("e10", [24, 36, 43, 44, 45]),
        }
    LINEUPS |= {"ref: e10 entry's visits": lines("e10", [4, 20, 24, 37, 43, 44, 45, 46]), "ref: ink v1": lines("ink", [36, 43, 44, 45, 46]), "ref: starter visits, logit": lines("logit", [12, 24, 34, 35, 36, 43, 44, 45, 46, 47])}
    rows = table(LINEUPS)
    json.dump(rows, open("runs/lineups/e17_first.json", "w"))

#%% python lineups.py luna <set> <source> ...: each source's late lines (its visits from 38 on) judged with gpt-6-luna on one set, as one submission per source.
# The calls add the lens's tokens on that set to the luna table, which otherwise has never judged many of them (17 to 65% on broad and cand).
if __name__ == "__main__" and sys.argv[1:2] == ["luna"]:
    for src in sys.argv[3:]:
        late = [v for v in sorted(next(iter(readouts(src, sys.argv[2]).values()))) if v >= 38]
        p = score_lineup(lines(src, late), sys.argv[2], f"lineups_luna_{sys.argv[2]}_{src.replace('@', '-')}", judge_model="gpt-6-luna")
        print(f"{src} on {sys.argv[2]}, visits {late}: {sum(p.values())}/{len(p)} pass with gpt-6-luna")

#%% python lineups.py positions: the lenses we have at the three read positions, each at the same fixed visits, on the test sets; and on the two-step arithmetic test,
# whose five renders are scored apart. The lenses with a known dataset A score (starter 0.66, ink v1 0.67, one logit line at visit 44 0.64, late logit lines 0.66) say which render A uses.
if __name__ == "__main__" and sys.argv[1:] == ["positions"]:
    L = {}
    for src in ["logit", "jlens", "e10"]:
        for r in ["", "@q", "@c"]:
            L[f"{src}{r} 43-46"] = lines(src + r, range(43, 47))
            L[f"{src}{r} 44-47"] = lines(src + r, range(44, 48))
    L |= {f"e10{r} 24,36,43-46": lines("e10" + r, [24, 36, 43, 44, 45, 46]) for r in ["", "@q", "@c"]} | {f"ink{r} v1": lines("ink" + r, [36, 43, 44, 45, 46]) for r in ["", "@q", "@c"]}
    L |= {f"logit{r} starter visits": lines("logit" + r, [12, 24, 34, 35, 36, 43, 44, 45, 46, 47]) for r in ["", "@c"]} | {f"logit{r} 44": lines("logit" + r, [44]) for r in ["", "@c"]}
    json.dump(table(L), open("runs/lineups/e17_positions.json", "w"))

#%% python lineups.py entry: the v2 entry (E20) and the untrained logit lens at the appended position, scored as submissions on the local test set and put on the dashboard.
V2 = {"chat": lines("gen2-L-a1", range(44, 48)), "plain": lines("gen2-L-a1", [12, 24, 36, *range(43, 48)]), "arith2": lines("a2x-L", range(42, 48))}
if __name__ == "__main__" and sys.argv[1:] == ["entry"]:
    add_sup("gen2-L-a1", "a2x-L")
    for name, lineup, label in [("clean_sup-v2-routed", V2, "sup-v2-routed/v12,24,36,42-47@appended"), ("clean_logit_appended_v43-46", lines("logit@c", range(43, 47)), "logit/v43-46@appended")]:
        p = score_entry(lineup, "clean", name, label=label, judge_model="gpt-6-luna")
        for split in ["dev", "holdout"]:
            by = {g: [p[i] for (i, q), m in zip(QS["clean"].items(), mask) if m and q["split"] == split] for g, mask in GROUPS["clean"].items()}
            print(f"{label} {split}: headline {0.29 * np.mean(by['entity']) + 0.21 * np.mean(by['processing']) + 0.5 * np.mean(by['two-hop']):.3f} " + " ".join(f"{g} {sum(v)}/{len(v)}" for g, v in by.items()))
