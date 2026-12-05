#%% E30: one read token for all plain text. The space rule: a plain-text prompt gets token 220 (a lone ' ') appended unless its last token already is 220, and is read there;
# a chat prompt keeps the appended <|content_text|>. The current rule (the v2 entry's) reads plain text at its own last token. States for both rules come from one box run
# (python e30_box.py test <set> ...): runs/sup/<set>_e30c_states.safetensors (current) and <set>_e30s_states.safetensors (space), and the model's own next-token top 20 at
# both tokens in runs/sup/<set>_e30_next.safetensors. Each (set, rule) is registered with lineups.py as the set <set>_<tag>, with the same questions as data/<set>.jsonl.
#   python e30_score.py tokens         does appending 220 to a render reproduce the tokens of the render that already ends in a space?
#   python e30_score.py v2 [judge]     the v2 entry as submitted under both rules, scored as a submission per set; per-group paired differences; how often the gate fires
#   python e30_score.py hits           per-visit gold and final-answer hit rates of three lenses, and the model's own next token, under both rules
import pickle
from glob import glob
import sys

from safetensors import safe_open

from mechtools import *

import lineups
from lineups import SETS, QS, GOLD, GROUPS, V2, add_sup, readouts, gate_groups, score_entry
from utils import tok, data, stratum

BASES = ["arith2", "arith2b", "arith2t", "arith2s", "clean", "cand", "e30sel", "e30nlsel"]
TAGS = {"e30c": "current", "e30s": "space"}
SPACE = 220
JUDGE = pickle.load(open("runs/e24/luna_table.pkl", "rb"))  # luna-table-55387300 (e24.py); building a TableJudge needs over 3 GB
lineups.TableJudge = lambda: JUDGE

def groups_of(base, qs):
    """{group: mask}: per render for the arithmetic sets, per family for the others (two-hop split into the headline's half and the rest), per group for e30sel."""
    qs = list(qs.values())
    if base == "arith2s": key = [q["render"] + (" ops 1-9" if q["groups"]["kind"].endswith("9") else " ops 1-20") for q in qs]
    elif base.startswith("arith2"): key = [q["render"] + (" chat" if q["model_input"].endswith("<|message_model|>") else "") for q in qs]
    elif base == "clean": key = [stratum(q) if q["family"] == "readout" else "hop-headline" if q["family"] == "multihop" and q["source"] != "new" else "hop-new" if q["family"] == "multihop" else q["family"] for q in qs]
    elif base == "e30sel": key = [q["group"] for q in qs]
    elif base == "e30nlsel": key = [q["group"] + " " + q["fmt"] for q in qs]
    else: key = [q["family"] for q in qs]
    key = np.array(key)
    return {g: key == g for g in dict.fromkeys(key)}

def register(base, tag):
    s = f"{base}_{tag}"
    path = f"data/{s}.jsonl"
    if not os.path.exists(path):
        with open(path, "w") as f:
            f.writelines(open(f"data/{base}.jsonl"))
    SETS[s] = (path, None)
    QS[s] = data.read_questions(path)
    GOLD[s] = np.array([q["options"].index(q["intermediate"]) for q in QS[s].values()])
    GROUPS[s] = groups_of(base, QS[s])
    return s

SET = {(b, tag): register(b, tag) for b in BASES for tag in TAGS if os.path.exists(f"runs/sup/{b}_{tag}_states.safetensors")}
add_sup("gen2-L-a1", "a2x-L")

def paired(a, b, n_boot=10000):
    """b minus a for paired pass arrays, with a 95% bootstrap interval over questions."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = np.random.default_rng(0).integers(0, len(a), (n_boot, len(a)))
    return b.mean() - a.mean(), np.percentile((b - a)[idx].mean(1), [2.5, 97.5])

def enc(s):
    return tok(s, add_special_tokens=False)["input_ids"]

#%% python e30_score.py tokens: per plain arithmetic render, whether its ids plus 220 equal the ids of the same item in the render that ends in a space
if sys.argv[1:2] == ["tokens"]:
    rows = [json.loads(l) for f in ["data/arith2.jsonl", "data/arith2b.jsonl"] for l in open(f)]
    plain = [q for q in rows if not q["model_input"].endswith("<|message_model|>")]
    by = defaultdict(dict)
    for q in plain: by[q["render"]][q["id"].split("-", 2)[2]] = enc(q["model_input"])
    keyed = {r: {k: v for k, v in d.items()} for r, d in by.items()}
    for r, d in keyed.items():
        ends = sum(v[-1] == SPACE for v in d.values())
        spaced = {k: v if v[-1] == SPACE else v + [SPACE] for k, v in d.items()}
        twins = {r2: sum(k in d2 and spaced[k] == d2[k] for k in d) for r2, d2 in keyed.items() if r2 != r}
        print(f"{r}: {len(d)} items, {ends} already end in 220; space-rule ids equal to another render's ids: {twins}")
    s = enc("(24 + 30) * 8=")
    print(f"tight + 220 ends {tok.convert_ids_to_tokens(s[-3:] + [SPACE])}, the text '(24 + 30) * 8= ' tokenizes as {tok.convert_ids_to_tokens(enc('(24 + 30) * 8= ')[-3:])}")
    s = enc("Compute (24 + 30) * 8.")
    print(f"c + 220 ends {tok.convert_ids_to_tokens(s[-2:] + [SPACE])}, the text with a space: {tok.convert_ids_to_tokens(enc('Compute (24 + 30) * 8. ')[-2:])}")
    for f in ["data/clean.jsonl", "data/cand.jsonl", "data/e30sel.jsonl"]:
        qs = [q for q in map(json.loads, open(f)) if not q["model_input"].endswith("<|message_model|>")]
        same = sum(enc(q["model_input"] + " ") == enc(q["model_input"]) + [SPACE] for q in qs)
        print(f"{f}: {len(qs)} plain prompts, {sum(enc(q['model_input'])[-1] == SPACE for q in qs)} end in 220; text + ' ' tokenizes as ids + [220] on {same}")

#%% python e30_score.py v2 [judge]: the v2 entry as submitted under both rules (gen2-L-a1 at 44-47 on chat, at 12, 24, 36, 43-47 on plain text; a2x-L at 42-47 where gate44 says arith2)
if sys.argv[1:2] == ["v2"]:
    judge = sys.argv[2] if len(sys.argv) > 2 else "luna-table"
    only = sys.argv[3].split(",") if len(sys.argv) > 3 else [b for b in BASES if (b, "e30s") in SET]
    J = "" if judge == "luna-table" else "_luna"
    out = json.load(open(f"runs/lineups/e30_v2{J}.json")) if os.path.exists(f"runs/lineups/e30_v2{J}.json") else {}
    for b in only:
        p, gate = {}, {}
        for tag in TAGS:
            s = SET[b, tag]
            gate[tag] = gate_groups(s)
            r = score_entry(V2, s, f"{s}_sup-v2-routed{J}", judge_model=judge)
            p[tag] = np.array([r[i] for i in QS[s]])
        res = {}
        for g, m in GROUPS[SET[b, "e30c"]].items():
            d, ci = paired(p["e30c"][m], p["e30s"][m])
            fire = {tag: int((gate[tag][m] == "arith2").sum()) for tag in TAGS}
            res[g] = {"n": int(m.sum()), "current": int(p["e30c"][m].sum()), "space": int(p["e30s"][m].sum()), "diff": d, "ci": ci.tolist(), "gate_current": fire["e30c"], "gate_space": fire["e30s"],
                      "only_current": int((p["e30c"][m] > p["e30s"][m]).sum()), "only_space": int((p["e30s"][m] > p["e30c"][m]).sum()),
                      "gate_groups_space": Counter(gate["e30s"][m].tolist()).most_common(4)}
            print(f"{b} {g:22s} n {m.sum():4d}: current {res[g]['current']:4d}, space {res[g]['space']:4d}, space - current {d:+.3f} (95% {ci[0]:+.3f} to {ci[1]:+.3f}); gate fires {fire['e30c']} -> {fire['e30s']}; groups at 220 {res[g]['gate_groups_space']}", flush=True)
        out[b] = {"groups": res, "pass": {tag: p[tag].tolist() for tag in TAGS}, "gate": {tag: gate[tag].tolist() for tag in TAGS}, "ids": list(QS[SET[b, "e30c"]])}
        json.dump(out, open(f"runs/lineups/e30_v2{J}.json", "w"))

#%% python e30_score.py hits: per group and rule, the share of questions whose top 10 at each visit names the gold (exact after strip and lowercase) and the final answer,
# for the logit lens, gen2-L-a1 and a2x-L; and the model's own next token: whether its top token is the gold or the answer, and the log-probability of the gold's first token.
if sys.argv[1:2] == ["hits"]:
    nm = lambda x: str(x).strip().lower()
    out = {}
    for b in BASES:
        for tag in TAGS:
            s = SET[b, tag]
            qs = list(QS[s].values())
            with safe_open(f"runs/sup/{b}_e30_next.safetensors", "pt") as f:
                k = {"e30s": 0, "e30c": 1}[tag]
                nxt, lp = f.get_tensor("ids")[:, k], f.get_tensor("logprobs")[:, k]
            top1 = [nm(tok.decode([int(r[0])])) for r in nxt]
            gold_first = [enc(" " + q["intermediate"])[0] for q in qs], [enc(q["intermediate"])[0] for q in qs]
            gold_lp = [max([float(lp[i][j]) for j in range(20) if int(nxt[i][j]) in (gold_first[0][i], gold_first[1][i])] or [-99]) for i in range(len(qs))]
            for src in ["logit", "gen2-L-a1", "a2x-L"]:
                T = readouts(src, s)
                gold = np.array([[any(nm(w) == nm(q["intermediate"]) for w in T[q["id"]].get(v, [])) for v in range(48)] for q in qs])
                ans = np.array([[any(nm(w) == nm(q["answer"]) for w in T[q["id"]].get(v, [])) for v in range(48)] for q in qs])
                for g, m in GROUPS[s].items():
                    out[f"{b}|{g}|{tag}|{src}"] = {"gold": gold[m].mean(0).tolist(), "answer": ans[m].mean(0).tolist()}
            for g, m in GROUPS[s].items():
                mi = np.where(m)[0]
                out[f"{b}|{g}|{tag}|model"] = {"top1_gold": float(np.mean([top1[i] == nm(qs[i]["intermediate"]) for i in mi])), "top1_answer": float(np.mean([top1[i] == nm(qs[i]["answer"]) for i in mi])),
                                              "gold_in_top20": float(np.mean([gold_lp[i] > -99 for i in mi])), "gold_lp_median": float(np.median([gold_lp[i] for i in mi])),
                                              "top1_lp_median": float(np.median([float(lp[i][0]) for i in mi]))}
        print(f"{green}{b} done{endc}", flush=True)
    json.dump(out, open("runs/lineups/e30_hits.json", "w"))
    for key, v in out.items():
        if key.endswith("|model"): print(key, {k: round(x, 3) for k, x in v.items()})

#%% python e30_score.py t2: on two-hop, does the space token's gain come with the final answer crowding the bridge out less (T2)? Per question, the number of the v2 plain
# route's lines (gen2-L-a1 at 12, 24, 36, 43-47) whose top 10 names the final answer and the gold bridge, under each rule, split by how the question's pass changed (luna table runs).
if sys.argv[1:2] == ["t2"]:
    nm = lambda x: str(x).strip().lower()
    res = json.load(open("runs/lineups/e30_v2.json"))["clean"]
    p = {tag: np.array(res["pass"][tag]) for tag in TAGS}
    for src, visits in [("gen2-L-a1", [12, 24, 36, 43, 44, 45, 46, 47]), ("logit", [43, 44, 45, 46, 47])]:
        cnt = {}
        for tag in TAGS:
            T, qs = readouts(src, SET["clean", tag]), list(QS[SET["clean", tag]].values())
            cnt[tag, "answer"] = np.array([sum(any(nm(w) == nm(q["answer"]) for w in T[q["id"]][v]) for v in visits) for q in qs])
            cnt[tag, "gold"] = np.array([sum(any(nm(w) == nm(q["intermediate"]) for w in T[q["id"]][v]) for v in visits) for q in qs])
        for g in ["hop-headline", "hop-new"]:
            m = GROUPS[SET["clean", "e30c"]][g]
            for name, sub in [("all", m), ("pass only at 220", m & (p["e30s"] > p["e30c"])), ("pass only at last", m & (p["e30c"] > p["e30s"])), ("same verdict", m & (p["e30s"] == p["e30c"]))]:
                print(f"{src} {g} {name} (n {sub.sum()}): lines naming the answer, last {cnt['e30c', 'answer'][sub].mean():.2f} -> 220 {cnt['e30s', 'answer'][sub].mean():.2f}; naming the bridge {cnt['e30c', 'gold'][sub].mean():.2f} -> {cnt['e30s', 'gold'][sub].mean():.2f}")
            fewer_ans = m & (cnt["e30s", "answer"] < cnt["e30c", "answer"])
            more_gold = m & (cnt["e30s", "gold"] > cnt["e30c", "gold"])
            print(f"{src} {g}: questions with more bridge lines at 220 {more_gold.sum()}, of which also fewer answer lines {(more_gold & fewer_ans).sum()}; fewer answer lines overall {fewer_ans.sum()} of {m.sum()}")

#%% python e30_score.py sp [judge] [bases]: the entry retrained at the space token (gen2sp-L-a1, a2xsp-L, gate44sp; same routes and visits as v2) on the space-rule states,
# against the v2 entry on the current-rule states (pass arrays from the v2 stage with the same judge). Paired differences per group.
SP = {"chat": [("gen2sp-L-a1", v) for v in range(44, 48)], "plain": [("gen2sp-L-a1", v) for v in [12, 24, 36, 43, 44, 45, 46, 47]], "arith2": [("a2xsp-L", v) for v in range(42, 48)]}
if sys.argv[1:2] == ["sp"]:
    add_sup("gen2sp-L-a1", "a2xsp-L")
    judge = sys.argv[2] if len(sys.argv) > 2 else "luna-table"
    only = sys.argv[3].split(",") if len(sys.argv) > 3 else [b for b in BASES if (b, "e30s") in SET]
    J = "" if judge == "luna-table" else "_luna"
    v2 = json.load(open(f"runs/lineups/e30_v2{J}.json"))
    out = json.load(open(f"runs/lineups/e30_sp{J}.json")) if os.path.exists(f"runs/lineups/e30_sp{J}.json") else {}
    for b in only:
        s = SET[b, "e30s"]
        gate = gate_groups(s, "gate44sp")
        r = score_entry(SP, s, f"{s}_sup-v2sp-routed{J}", judge_model=judge, gate="gate44sp")
        new, old = np.array([r[i] for i in QS[s]]), np.array(v2[b]["pass"]["e30c"])
        sp_v2 = np.array(v2[b]["pass"]["e30s"])
        res = {}
        for g, m in GROUPS[s].items():
            d, ci = paired(old[m], new[m])
            d2, ci2 = paired(sp_v2[m], new[m])
            res[g] = {"n": int(m.sum()), "v2": int(old[m].sum()), "v2_at_220": int(sp_v2[m].sum()), "sp": int(new[m].sum()), "diff": d, "ci": ci.tolist(), "diff_vs_v2_at_220": d2, "ci2": ci2.tolist(), "gate_sp": int((gate[m] == "arith2").sum())}
            print(f"{b} {g:22s} n {m.sum():4d}: v2 {old[m].sum():4d}, v2 at 220 {sp_v2[m].sum():4d}, retrained at 220 {new[m].sum():4d}; retrained - v2 {d:+.3f} (95% {ci[0]:+.3f} to {ci[1]:+.3f}), retrained - v2 at 220 {d2:+.3f} ({ci2[0]:+.3f} to {ci2[1]:+.3f}); gate44sp fires {res[g]['gate_sp']}", flush=True)
        out[b] = {"groups": res, "pass": new.tolist(), "gate": gate.tolist()}
        json.dump(out, open(f"runs/lineups/e30_sp{J}.json", "w"))

#%% python e30_score.py entry <name> <gen lens> <a2 lens> <gate> <tag> [judge] [bases]: a routed entry with v2's routes and visits, given lenses and gate, read under one rule's
# states (tag e30c or e30s), scored as a submission per set. Pass arrays in runs/lineups/e30_entry_<name>_<tag>[_luna].json, for the rules stage.
if sys.argv[1:2] == ["entry"]:
    name, gen, a2, gate_name, tag = sys.argv[2:7]
    add_sup(gen, a2)
    judge = sys.argv[7] if len(sys.argv) > 7 else "luna-table"
    J = "" if judge == "luna-table" else "_luna"
    only = sys.argv[8].split(",") if len(sys.argv) > 8 else [b for b in BASES if (b, tag) in SET]
    lineups_ = {"chat": [(gen, v) for v in range(44, 48)], "plain": [(gen, v) for v in [12, 24, 36, 43, 44, 45, 46, 47]], "arith2": [(a2, v) for v in range(42, 48)]}
    path = f"runs/lineups/e30_entry_{name}_{tag}{J}.json"
    out = json.load(open(path)) if os.path.exists(path) else {}
    for b in only:
        s = SET[b, tag]
        gate = gate_groups(s, gate_name)
        r = score_entry(lineups_, s, f"{s}_{name}{J}", judge_model=judge, gate=gate_name)
        p = np.array([r[i] for i in QS[s]])
        print(f"{name} at {tag} on {b}: " + ", ".join(f"{g} {int(p[m].sum())}/{int(m.sum())} (gate {int((gate[m] == 'arith2').sum())})" for g, m in GROUPS[s].items()), flush=True)
        out[b] = {"pass": p.tolist(), "gate": gate.tolist()}
        json.dump(out, open(path, "w"))

#%% python e30_score.py rules [judge]: four read rules for plain text, from the pass arrays of each entry under the current-rule and space-rule states: current (last token), space
# (append 220 unless the last token is 220), white (append 220 unless the prompt ends in whitespace: 220 or a newline), boundary (append 220 only if the last token starts with a space
# and is not whitespace, or is one of . , : ; ? !). Chat prompts are read at the appended <|content_text|> under every rule. Paired differences against v2 under the current rule.
if sys.argv[1:2] == ["rules"]:
    judge = sys.argv[2] if len(sys.argv) > 2 else "luna-table"
    J = "" if judge == "luna-table" else "_luna"
    v2 = json.load(open(f"runs/lineups/e30_v2{J}.json"))
    entries = {"v2": {tag: {b: v2[b]["pass"][tag] for b in v2} for tag in TAGS}}
    for f in sorted(glob(f"runs/lineups/e30_entry_*_e30s{J}.json")):
        name = f.split("e30_entry_")[1].rsplit("_e30s", 1)[0]
        if os.path.exists(f.replace("_e30s", "_e30c")):
            entries[name] = {tag: {b: r["pass"] for b, r in json.load(open(f.replace("_e30s", f"_{tag}"))).items()} for tag in TAGS}
    def rule_of(q, rule):
        """'e30s' if the rule appends 220 to this prompt (or the prompt already ends in 220), else 'e30c'."""
        ids = enc(q["model_input"])
        if q["model_input"].endswith("<|message_model|>") or ids[-1] == SPACE or rule == "space": return "e30s"
        last = tok.decode([ids[-1]])
        if rule == "current": return "e30c"
        if rule == "white": return "e30c" if last.strip() == "" else "e30s"
        return "e30s" if (last[:1] == " " and last.strip()) or last in (".", ",", ":", ";", "?", "!") else "e30c"
    out, clean_pass = {}, {}
    for b in [b for b in BASES if (b, "e30s") in SET and b in v2]:
        qs = list(QS[SET[b, "e30c"]].values())
        base = np.array(entries["v2"]["e30c"][b])
        for name, by in entries.items():
            if b not in by["e30c"] or b not in by["e30s"]: continue
            for rule in ["current", "space", "white", "boundary"]:
                pick = np.array([rule_of(q, rule) for q in qs])
                p = np.where(pick == "e30s", by["e30s"][b], by["e30c"][b])
                if b == "clean": clean_pass[name, rule] = p
                for g, m in GROUPS[SET[b, "e30c"]].items():
                    d, ci = paired(base[m], p[m])
                    out[f"{b}|{g}|{name}|{rule}"] = {"n": int(m.sum()), "pass": int(p[m].sum()), "diff": d, "ci": ci.tolist(), "appended": int((pick[m] == "e30s").sum())}
    json.dump(out, open(f"runs/lineups/e30_rules{J}.json", "w"))
    # the headline per split (entity and processing 58/42 for B, the headline's two-hop half for C), with a bootstrap interval stratified by group, against v2 under the current rule
    qs, G = list(QS[SET["clean", "e30c"]].values()), GROUPS[SET["clean", "e30c"]]
    split = np.array([q["split"] for q in qs])
    rng = np.random.default_rng(0)
    for sp_ in ["dev", "holdout"]:
        parts = [(0.29, np.where(G["readout-entity"] & (split == sp_))[0]), (0.21, np.where(G["readout-processing"] & (split == sp_))[0]), (0.5, np.where(G["hop-headline"] & (split == sp_))[0])]
        head = lambda p, ix=None: sum(w * p[idx if ix is None else idx[ix[k]]].mean() for k, (w, idx) in enumerate(parts))
        boots = [[rng.integers(0, len(idx), len(idx)) for _, idx in parts] for _ in range(4000)]
        base = clean_pass["v2", "current"]
        for key, p in clean_pass.items():
            d = np.array([head(p, bt) - head(base, bt) for bt in boots])
            print(f"headline {sp_} {key[0]}/{key[1]}: {head(p):.3f} (v2 current {head(base):.3f}; difference {head(p) - head(base):+.3f}, 95% {np.percentile(d, 2.5):+.3f} to {np.percentile(d, 97.5):+.3f})")
    for k, v in out.items():
        print(f"{k:55s} {v['pass']:4d}/{v['n']:<4d} vs v2 current {v['diff']:+.3f} ({v['ci'][0]:+.3f} to {v['ci'][1]:+.3f}); read at 220 on {v['appended']}")
