#%% E29: restart readers for the first step of two-step arithmetic (rs-a2), box side box_restart.py train rs-a2 data=a2.
#   python e29_rsa2.py data    data/e29tr.jsonl: plain-text rows of E31's training set (data/e31tr.jsonl, read only), 6,000 training and 600 held-out ("sel") rows from each source
#                              (trainset2.py's items, E31's new ones); targets are data/e31_targets.json
#   python e29_rsa2.py fetch   the box's readouts (eekay/looplens-sup restart-e29/) into lineups' cache, runs/lineups/<set>_rs-a2_tokens.json; a2x-L's and mingly's E23 readouts
#                              on arith2s and arith2t copied in as sources a2x-L and mingly
#   python e29_rsa2.py export  the v4 entry's lens file (E31: e31w-c a2, gate44w-c) plus rs-a2 at 37-41 (fp16, keys rsa.v<visit>.X, .Y, .z) as weights/v5-rsa2.safetensors, uploaded to eekay/looplens-sup
#                              v5-rsa2/lens.safetensors (private)
#   python e29_rsa2.py score   arithmetic-route lineups on the four "=" renders of the bank (arith2, arith2b, arith2t) and of the small-operand items (arith2s), luna table,
#                              against a2x-L at 42-47 (the v2 and v3 route) and E23's A rows; runs/lineups/e29_score.json
import shutil
import sys

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from mechtools import *

from concurrent.futures import ThreadPoolExecutor

from utils import data, tok, load_set, compare_lenses
from lens_eval.run import evaluate
from lineups import SETS, QS, GOLD, GROUPS, passes, lines, routed, add_sup, score_entry, V2

STAGE = sys.argv[1]
for s in ["arith2s", "arith2t"]:  # registered as e26_restart.py does, read from the cached readouts only
    SETS[s] = (f"data/{s}.jsonl", None)
    QS[s] = data.read_questions(f"data/{s}.jsonl")
    GOLD[s] = np.array([q["options"].index(q["intermediate"]) for q in QS[s].values()])
    fam = np.array([q["family"] for q in QS[s].values()])
    GROUPS[s] = {f: fam == f for f in dict.fromkeys(fam)}
RENDERS = {"{e} = ": ("arith2", "arith2-eq", "arith2s-eq"), "{t} = ": ("arith2t", "arith2t-teq", "arith2s-teq"), "{e} =\\n": ("arith2t", "arith2t-eqnl", "arith2s-eqnl"), "{t}=": ("arith2b", "arith2-tight", "arith2s-tight")}  # render -> (bank set, bank family, small family)

if STAGE == "data":
    rows = [q for q in map(json.loads, open("data/e31tr.jsonl")) if not q["model_input"].endswith("<|message_model|>")]
    rng = random.Random(0)
    out = []
    for split, n in [("train", 6000), ("sel", 600)]:
        for src in ("train2", "e31"):
            pool = [q for q in rows if q.get("split", "train") == split and q["source"] == src]
            out += rng.sample(pool, n)
            print(f"{split} {src}: {n} of {len(pool)}")
    with open("data/e29tr.jsonl", "w") as f:
        for q in out: f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"{green}data/e29tr.jsonl: {len(out)} rows{endc}")

if STAGE == "export":
    W = load_file(hf_hub_download("eekay/looplens-sup", "v4/lens.safetensors"))
    f = "runs/restart_hub/restart-e29/rs-a2.safetensors"
    P, visits = load_file(f), json.loads(safe_open(f, "pt").metadata()["visits"])
    for k, v in enumerate(visits):
        W |= {f"rsa.v{v}.{x}": P[x][k].half().contiguous() for x in ("X", "Y", "z")}
    save_file(W, "weights/v5-rsa2.safetensors", metadata={"from": "v4/lens.safetensors (E31) and restart-e29/rs-a2.safetensors (E29), rsa maps in fp16"})
    HfApi().upload_file(path_or_fileobj="weights/v5-rsa2.safetensors", path_in_repo="v5-rsa2/lens.safetensors", repo_id="eekay/looplens-sup")
    print(f"{green}uploaded weights/v5-rsa2.safetensors ({os.path.getsize('weights/v5-rsa2.safetensors') / 1e6:.1f} MB) as eekay/looplens-sup v5-rsa2/lens.safetensors{endc}")

if STAGE == "fetch":
    snapshot_download("eekay/looplens-sup", allow_patterns="restart-e29/*", local_dir="runs/restart_hub")
    for s in ["arith2s", "arith2t", "arith2", "arith2b", "clean", "broad", "cand"]:
        src = f"runs/restart_hub/restart-e29/{s}_rs-a2_tokens.json"
        if os.path.exists(src):
            T = json.load(open(src))
            assert set(T) == set(data.read_questions(f"data/{s}.jsonl")), s
            json.dump(T, open(f"runs/lineups/{s}_rs-a2_tokens.json", "w"), ensure_ascii=False)
            print(f"{s}: {len(T)} questions")
    for s in ["arith2s", "arith2t"]:
        for a, b in [("e23-a2x-L", "a2x-L"), ("e23-mingly-v1", "mingly")]:
            shutil.copy(f"runs/lineups/{s}_{a}_tokens.json", f"runs/lineups/{s}_{b}_tokens.json")

if STAGE == "score":
    A2 = lines("a2x-L", range(42, 48))
    R = lambda vs: lines("rs-a2", vs)
    LINEUPS = {
        "a2 42-47 (v2, v3)": A2,
        "rs-a2 37-40 + a2 42-47": R([37, 38, 39, 40]) + A2,
        "rs-a2 37-40 + a2 44": R([37, 38, 39, 40]) + lines("a2x-L", [44]),
        "rs-a2 37-40 + a2 44-46": R([37, 38, 39, 40]) + lines("a2x-L", [44, 45, 46]),
        "rs-a2 37-41 + a2 44": R(range(37, 42)) + lines("a2x-L", [44]),
        "rs-a2 37-41": R(range(37, 42)),
        "rs-a2 37": R([37]),
        "mingly 24,34,36,42-47 (A 0.96)": lines("mingly", [24, 34, 36, 42, 43, 44, 45, 46, 47]),
    }
    out = {}
    for name, lu in LINEUPS.items():
        row = {}
        for r, (bank, bf, sf) in RENDERS.items():
            for part, s, f in [("bank", bank, bf), ("small", "arith2s", sf)]:
                if any(src == "mingly" for src, _ in lu) and s not in ("arith2s", "arith2t"): continue
                p = passes(lu, s)
                m = GROUPS[s][f]
                row[f"{part} {r}"] = (int(p[m].sum()), int(m.sum()))
        out[name] = row
        print(f"{purple}{name}{endc}: " + "  ".join(f"{k} {v[0] / v[1]:.2f}" for k, v in row.items()), flush=True)
    json.dump(out, open("runs/lineups/e29_score.json", "w"))

if STAGE == "entry":  # the v3 entry (E28) against v3 with each candidate sum route, routed by gate44 as main.py routes, per group of clean (dev, holdout), broad, cand, arith2, arith2b
    add_sup("gen2-L-a1", "a2x-L")
    G, RS = "gen2-L-a1", "rs-plain"
    plain = lines(G, [12, 24, 36]) + lines(RS, [37, 38, 39, 40]) + lines(G, [44, 45, 46])
    SUM = {"v3: a2 42-47": V2["arith2"], "rs-a2 37-40 + a2 44": lines("rs-a2", [37, 38, 39, 40]) + lines("a2x-L", [44]), "rs-a2 37-40 + a2 44-46": lines("rs-a2", [37, 38, 39, 40]) + lines("a2x-L", [44, 45, 46])}
    split = np.array([q.get("split", "") for q in QS["clean"].values()])
    for name, sm in SUM.items():
        row = {}
        for s in ["clean", "broad", "cand", "arith2", "arith2b"]:
            p = routed({"chat": V2["chat"], "plain": plain, "arith2": sm}, gate_chat=True)(s)
            masks = {f"{sp} {g}": m & (split == sp) for sp in ["dev", "holdout"] for g, m in GROUPS[s].items()} if s == "clean" else {f"{s} {g}": m for g, m in GROUPS[s].items()}
            row |= {k: (int(p[m].sum()), int(m.sum())) for k, m in masks.items()}
        print(f"{purple}{name}{endc}: " + "  ".join(f"{k} {v[0]}/{v[1]}" for k, v in row.items()), flush=True)

#%% the v5 entry (looped-lens-challenge/submission_v5_rsa2): session 1's v4 (E31's e31w-c a2 and gate44w-c) with the sum route rsa 37-40 + a2 44
SRC = {"gen": "gen2-L-a1", "rs": "rs-plain", "rsa": "rs-a2", "a2": "e31w-c"}  # the entry's reader names -> lineups' sources
V5 = {"chat": [("gen", v) for v in (44, 45, 46, 47)], "plain": [("gen", 12), ("gen", 24), ("gen", 36)] + [("rs", v) for v in (37, 38, 39, 40)] + [("gen", v) for v in (44, 45, 46)],
      "sum": [("rsa", v) for v in (37, 38, 39, 40)] + [("a2", 44)]}
NUM = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]

def ood_items():
    """Two-step arithmetic outside rs-a2's training: operations and shapes it never saw (%, **, max, min, three steps, number words), and first steps of 1000 or more
    or below zero, which are more than one token. 10 items per group, in the renders `{e} = ` and `{e} =\\n`."""
    rng, out = random.Random(1), []
    make = {
        "mod": lambda a, b, c: (f"({a} % {b % 7 + 3}) + {c}", a % (b % 7 + 3), a % (b % 7 + 3) + c),
        "pow": lambda a, b, c: (f"({a % 30 + 2} ** 2) + {c}", (a % 30 + 2) ** 2, (a % 30 + 2) ** 2 + c),
        "max": lambda a, b, c: (f"max({a}, {b}) * {c % 8 + 2}", max(a, b), max(a, b) * (c % 8 + 2)),
        "min": lambda a, b, c: (f"min({a}, {b}) + {c}", min(a, b), min(a, b) + c),
        "deep": lambda a, b, c: (f"(({a} + {b}) * {c % 8 + 2}) - {c}", a + b, (a + b) * (c % 8 + 2) - c),
        "words": lambda a, b, c: (f"({NUM[a % 11 + 2]} plus {NUM[b % 11 + 2]}) times {NUM[c % 8 + 2]}", a % 11 + 2 + b % 11 + 2, (a % 11 + b % 11 + 4) * (c % 8 + 2)),
        "big": lambda a, b, c: (f"({a * 9 + 500} + {b * 9 + 500}) * {c % 8 + 2}", a * 9 + b * 9 + 1000, (a * 9 + b * 9 + 1000) * (c % 8 + 2)),
        "neg": lambda a, b, c: (f"({min(a, b)} - {max(a, b) + 5}) * {c % 8 + 2}", min(a, b) - max(a, b) - 5, (min(a, b) - max(a, b) - 5) * (c % 8 + 2)),
    }
    base = json.loads(open("data/arith2s.jsonl").readline())
    for g, f in make.items():
        for k in range(10):
            e, first, ans = f(rng.randint(10, 60), rng.randint(10, 60), rng.randint(2, 30))
            opts = [str(first)] + [str(x) for x in dict.fromkeys([ans, first + 1, first - 2, first + 10, first * 2, first + 3]) if x != first][:4]
            rng.shuffle(opts)
            for r, end in [("eq", " = "), ("eqnl", " =\n")]:
                out.append({"id": f"e29ood-{g}-{r}-{k:02d}", "family": f"e29ood-{g}", "prompt": e + end, "model_input": e + end, "intermediate": str(first), "answer": str(ans), "options": opts,
                            "task_type": base["task_type"], "rules": base["rules"], "groups": {"kind": g}, "source": "e29ood", "split": "test", "render": r})
    return out

if STAGE == "ndif":  # python e29_rsa2.py ndif <dir> time|mix|ood: <dir>/questions.jsonl in the entry's question format, for a local run of submission_v5_rsa2
    d, kind = sys.argv[2], sys.argv[3]
    PICK = {"time": [("arith2s", f, 10) for f in ("arith2s-eq", "arith2s-teq", "arith2s-eqnl", "arith2s-tight")] + [("arith2", "arith2-eq", 15), ("arith2t", "arith2t-teq", 15), ("arith2t", "arith2t-eqnl", 15), ("arith2b", "arith2-tight", 15)],
            "mix": [("clean", "multihop", 8), ("clean", "typo", 5), ("clean", "multilingual", 5), ("clean", "readout", 5), ("arith2", "arith2-wsb", 4), ("arith2b", "arith2-what", 3)]}
    rows = []
    if kind == "ood":
        rows = [q | {"e29_set": "ood"} for q in ood_items()]
    for s, fam, n in PICK.get(kind, []):
        qs = [q for q in map(json.loads, open(f"data/{s}.jsonl")) if q["family"] == fam]
        rows += [q | {"e29_set": s} for q in qs[::max(1, len(qs) // n)][:n]]
    for q in rows:
        ids = tok(q["model_input"], add_special_tokens=False)["input_ids"]
        q |= {"read_position": len(ids) - 1, "read_token": tok.decode([ids[-1]])}
    os.makedirs(f"{d}/out", exist_ok=True)
    with open(f"{d}/questions.jsonl", "w") as f:
        f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in rows)
    print(f"{d}: {len(rows)} questions, {Counter(q['e29_set'] for q in rows)}")

def local_gate(s, ids):
    """gate44w-c's group for each question id of set s, from the box's states at visit 44 at the gate's position (runs/sup/<s>_states.safetensors, or E23's <s>_last.safetensors)."""
    with safe_open("runs/sup/gate44w-c.safetensors", "pt") as f:
        W, c, names, cfg = f.get_tensor("W").float().cpu(), f.get_tensor("c").float().cpu(), json.loads(f.metadata()["groups"]), json.loads(f.metadata()["cfg"])
    assert cfg["visit"] == 44, cfg
    path = f"runs/sup/{s}_states.safetensors" if os.path.exists(f"runs/sup/{s}_states.safetensors") else f"runs/sup/{s}_last.safetensors"  # E23's files: plain text only, last token
    key = {"last": "states", "content": "cstates"}[cfg["pos"]] if path.endswith("_states.safetensors") else "states"
    with safe_open(path, "pt") as f:
        order = json.loads(f.metadata()["ids"]) if "ids" in (f.metadata() or {}) else list(data.read_questions(f"data/{s}.jsonl"))
        x = f.get_slice(key)[[order.index(i) for i in ids], 44].float()
    return dict(zip(ids, np.array(names)[((x * x.pow(2).mean(-1, keepdim=True).rsqrt()) @ W.T + c).argmax(-1).numpy()]))

if STAGE == "compare":  # python e29_rsa2.py compare <dir>: the NDIF run's route and readouts against the local gate and the local readouts of each line's source
    d = sys.argv[2]
    qs = {q["id"]: q for q in map(json.loads, open(f"{d}/questions.jsonl"))}
    got = {r["id"]: {x["layer"]: x["tokens"] for x in r["readouts"]} for r in map(json.loads, open(f"{d}/out/readouts.jsonl"))}
    assert set(got) == set(qs), (len(got), len(qs))
    by_set = defaultdict(list)
    for i, q in qs.items(): by_set[q["e29_set"]].append(i)
    route_ok, share, top1 = [], defaultdict(list), defaultdict(list)
    for s, ids in by_set.items():
        g = local_gate(s, ids)
        for i in ids:
            name = "sum" if g[i] == "arith2" else "chat" if qs[i]["model_input"].endswith("<|message_model|>") else "plain"
            route_ok.append(sorted(got[i]) == sorted(v for _, v in V5[name]))
            for lens, v in V5[name]:
                if v not in got[i]: continue
                src = SRC[lens] if not (lens == "a2" and s.startswith("arith2")) else "e31c_e31w-c"
                local = json.load(open(f"runs/lineups/{s}_{src}_tokens.json"))[i][str(v)]
                share[lens].append(len(set(local) & set(got[i][v])) / 10)
                top1[lens].append(local[0] == got[i][v][0])
    print(f"{cyan}{len(got)} questions: the local gate's route (visit set) on {np.mean(route_ok):.1%}{endc}")
    for lens in share:
        print(f"  {lens}: NDIF readouts share {np.mean(share[lens]):.1%} of their top 10 with the local ones, same top token {np.mean(top1[lens]):.1%} ({len(share[lens])} readouts)")

if STAGE == "luna":  # the v5 entry with gpt-6-luna: routed by gate44w-c on clean (against v3's luna run, E28), arith2 and arith2b; its sum route alone on arith2s and arith2t
    for s in ["arith2", "arith2b", "arith2s", "arith2t"]:  # E31's e31w-c readouts at the last token (chat prompts at the appended token), as lineups' source e31w-c
        T = json.load(open(f"runs/lineups/{s}_e31c_e31w-c_tokens.json"))
        assert set(T) == set(QS[s]), s
        json.dump(T, open(f"runs/lineups/{s}_e31w-c_tokens.json", "w"), ensure_ascii=False)
    add_sup("gen2-L-a1", "e31w-c")
    entry = {"chat": [(SRC[l], v) for l, v in V5["chat"]], "plain": [(SRC[l], v) for l, v in V5["plain"]], "arith2": [(SRC[l], v) for l, v in V5["sum"]]}
    label = "sup-v5-rsa2/gen12,24,36+rs37-40+gen44-46;rsa37-40+a2w44@appended"
    for s in ["clean", "arith2", "arith2b"]:
        p = score_entry(entry, s, f"{s}_sup-v5-rsa2", label=label if s == "clean" else None, judge_model="gpt-6-luna", gate="gate44w-c")
        for f, m in GROUPS[s].items():
            ids = [i for i, k in zip(QS[s], m) if k]
            print(f"{purple}{s} {f}{endc}: v5 {sum(p[i] for i in ids)}/{len(ids)}", flush=True)
    for s in ["arith2s", "arith2t"]:
        p = score_entry(entry["arith2"], s, f"{s}_sup-v5-rsa2-sum", judge_model="gpt-6-luna")
        for f, m in GROUPS[s].items():
            ids = [i for i, k in zip(QS[s], m) if k]
            print(f"{purple}{s} {f}{endc}: v5 sum route {sum(p[i] for i in ids)}/{len(ids)}", flush=True)
    v3 = {r["id"]: r for r in map(json.loads, open("runs/clean_sup-v3-rs/results.jsonl"))}
    v5 = {r["id"]: r for r in map(json.loads, open("runs/clean_sup-v5-rsa2/results.jsonl"))}
    for sp in ["dev", "holdout"]:
        c = compare_lenses(load_set(sp), v3, v5)
        print(f"{cyan}clean {sp}: v3 {c['a']:.3f}, v5 {c['b']:.3f}, v5 minus v3 {c['diff']:+.3f} (95% {c['ci95'][0]:+.3f} to {c['ci95'][1]:+.3f}); only v3 {c['only_a']}, only v5 {c['only_b']}{endc}", flush=True)

if STAGE == "ood":  # python e29_rsa2.py ood <dir>: the v5 entry's NDIF readouts on e29_rsa2.py ndif <dir> ood, judged with gpt-6-luna per group: the whole readout, the rsa lines, the a2 line
    d = sys.argv[2]
    qs = {q["id"]: q for q in map(json.loads, open(f"{d}/questions.jsonl"))}
    got = {r["id"]: r["readouts"] for r in map(json.loads, open(f"{d}/out/readouts.jsonl"))}
    assert set(got) == set(qs), (len(got), len(qs))
    keep = {"entry": lambda v: True, "rsa 37-40": lambda v: v in (37, 38, 39, 40), "a2 44": lambda v: v == 44}
    res = {}
    for part, f in keep.items():
        subs = [{"id": i, "readouts": [x for x in got[i] if f(x["layer"])]} for i in qs]
        ThreadPoolExecutor().submit(evaluate, subs, name=f"e29_ood_{part}", model="gpt-6-luna", questions=qs, out_dir=f"runs/e29_ood_{part.replace(' ', '')}").result()
        res[part] = {r["id"]: r["pass"] for r in map(json.loads, open(f"runs/e29_ood_{part.replace(' ', '')}/results.jsonl"))}
    routes = Counter(len(got[i]) for i in qs)
    print(f"{cyan}{len(qs)} questions; lines per readout {dict(routes)} (5 = the sum route){endc}")
    for g in dict.fromkeys(q["groups"]["kind"] for q in qs.values()):
        ids = [i for i, q in qs.items() if q["groups"]["kind"] == g]
        print(f"{purple}{g:6s}{endc} " + "  ".join(f"{part} {sum(res[part][i] for i in ids)}/{len(ids)}" for part in keep) + f"   e.g. {qs[ids[0]]['model_input'].strip()!r} -> rsa37 {next(x['tokens'][:4] for x in got[ids[0]] if x['layer'] == 37) if any(x['layer'] == 37 for x in got[ids[0]]) else '-'}, gold {qs[ids[0]]['intermediate']}")
