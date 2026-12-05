#%% E31, Tav side: the new two-step arithmetic readers against a2x-L on the arithmetic tests, the v2 gate on the new read tokens, and E23's calibration with the new lens.
# States come from the box (python e31_box.py states <set>), copied to runs/sup/<set>_e31c_states.safetensors (current rule: plain text at its last token, chat at the
# appended <|content_text|>) and runs/sup/<set>_e31s_states.safetensors (space rule, E30: plain text with token 220 appended unless it ends in 220), key cstates.
# Each (set, rule) is registered with lineups.py as <set>_<tag>, with the questions of data/<set>.jsonl.
#   python e31_score.py gate                 how often gate44 (and a retrained gate, if named: gate=<name>) takes each set's questions for two-step arithmetic, per rule
#   python e31_score.py table <new_c> <new_s>  per render and shape: the lenses' 42-47 lineups and the drop oracle (luna table), paired bootstrap against a2x-L
#   python e31_score.py luna <lens> <tag>    gpt-6-luna on the "=" renders: <lens> at rule <tag>, and a2x-L at e31c
#   python e31_score.py calib <lens> <tag>   E23's render and mix calibration with <lens> in place of a2x-L
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor

from safetensors import safe_open

from mechtools import *

import lineups
from lineups import SETS, QS, GOLD, GROUPS, add_sup, readouts, votes, gate_groups, lines
from utils import data
from lens_eval.run import evaluate

ARITH = ["arith2", "arith2b", "arith2r", "arith2s", "arith2t"]
OTHER = ["clean", "e22_hop", "e22_hops"]
TAGS = {"e31c": "current", "e31s": "space"}
JUDGE = pickle.load(open("runs/e24/luna_table.pkl", "rb"))  # luna-table-55387300 (e24.py); building a TableJudge needs over 3 GB
lineups.TableJudge = lambda: JUDGE
LINEUP = list(range(42, 48))
EQ = {("arith2", "eq"), ("arith2b", "tight"), ("arith2b", "eqn"), ("arith2s", "eq"), ("arith2s", "teq"), ("arith2s", "eqnl"), ("arith2s", "tight"), ("arith2t", "teq"), ("arith2t", "eqnl"), ("arith2r", "eqnl"), ("arith2r", "teq"), ("arith2r", "eq")}

def register(base, tag):
    s = f"{base}_{tag}"
    SETS[s] = (f"data/{base}.jsonl", None)
    QS[s] = data.read_questions(f"data/{base}.jsonl")
    GOLD[s] = np.array([q["options"].index(q["intermediate"]) for q in QS[s].values()])
    GROUPS[s] = {}
    return s

for b in ARITH + OTHER:
    for tag in TAGS:
        if os.path.exists(f"runs/sup/{b}_{tag}_states.safetensors"): register(b, tag)

def render_of(base, q):
    return q["render"] + (" chat" if q["model_input"].endswith("<|message_model|>") else "")

def shape_of(base, q):
    k = q["groups"]["kind"]
    return k.rstrip("0123456789") if base == "arith2s" else k

def paired(a, b, n_boot=10000):
    """b minus a for paired pass arrays, with a 95% bootstrap interval over questions."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = np.random.default_rng(0).integers(0, len(a), (n_boot, len(a)))
    return b.mean() - a.mean(), np.percentile((b - a)[idx].mean(1), [2.5, 97.5])

#%% python e31_score.py gate [gate=<name>]
if sys.argv[1] == "gate":
    gates = ["gate44"] + [a.split("=")[1] for a in sys.argv[2:] if a.startswith("gate=")]
    out = {}
    for gate in gates:
        for tag in TAGS:
            for b in ARITH:
                s = f"{b}_{tag}"
                g = gate_groups(s, gate) == "arith2"
                qs = list(QS[s].values())
                by = defaultdict(list)
                for q, x in zip(qs, g): by[render_of(b, q)].append(x)
                small = [x for q, x in zip(qs, g) if b == "arith2s" or (b == "arith2r" and q["source"] == "new")]
                out[gate, tag, b] = {"all": [int(g.sum()), len(g)], **{r: [int(sum(v)), len(v)] for r, v in by.items()}}
                print(f"{gate} {TAGS[tag]:7s} {b:8s} fires on {g.sum()}/{len(g)}; misses by render: " + ", ".join(f"{r} {len(v) - sum(v)}" for r, v in by.items() if len(v) - sum(v)) + (f"; small items {sum(small)}/{len(small)}" if small else ""))
            for b in OTHER:
                s = f"{b}_{tag}"
                g = gate_groups(s, gate) == "arith2"
                qs = list(QS[s].values())
                non = np.array([q["groups"]["kind"] != "arith" for q in qs])
                chat = np.array([q["model_input"].endswith("<|message_model|>") for q in qs])
                fp = {"plain": [int((g & non & ~chat).sum()), int((non & ~chat).sum())], "chat": [int((g & non & chat).sum()), int((non & chat).sum())], "one-step arith": [int((g & ~non).sum()), int((~non).sum())]}
                out[gate, tag, b] = fp
                print(f"{gate} {TAGS[tag]:7s} {b:8s} false positives: " + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in fp.items()) + " " + str([q["id"] for q, x, n in zip(qs, g, non) if x and n][:8]))
    json.dump({" ".join(k): v for k, v in out.items()}, open("runs/lineups/e31_gate.json", "w"), indent=1)

#%% python e31_score.py table <new_c> <new_s>: a2x-L at both rules, <new_c> (trained at the current rule) at e31c, <new_s> (trained at the space rule) at e31s
if sys.argv[1] == "table":
    new_c, new_s = sys.argv[2], sys.argv[3]
    add_sup("a2x-L", new_c, new_s)
    ROWS = {"a2x-L cur": ("a2x-L", "e31c"), "a2x-L sp": ("a2x-L", "e31s"), f"{new_c} cur": (new_c, "e31c"), f"{new_s} sp": (new_s, "e31s"), f"{new_c} sp": (new_c, "e31s")}
    res, per = [], {}
    for b in ARITH:
        qs = list(QS[f"{b}_e31c"].values())
        for row, (src, tag) in ROWS.items():
            s = f"{b}_{tag}"
            V = votes(src, s)[:, LINEUP]
            count = (V[:, :, None] == np.arange(5)).sum(1)
            g = count[np.arange(len(count)), GOLD[s]].copy()
            count[np.arange(len(count)), GOLD[s]] = -1
            per[row, b] = {"pass": g > count.max(1), "drop": (V == GOLD[s][:, None]).any(1)}
        keys = {"render": [render_of(b, q) for q in qs], "shape": [render_of(b, q) + " | " + shape_of(b, q) for q in qs]}
        if b == "arith2s": keys["range"] = [render_of(b, q) + " | 1-" + q["groups"]["kind"].lstrip("s_abcdefghijklmnopqrstuvwxyz") for q in qs]
        if b == "arith2r": keys["source"] = [render_of(b, q) + " | " + q["source"] for q in qs]
        for by, key in keys.items():
            key = np.array(key)
            for k in dict.fromkeys(key):
                m = key == k
                r = {"set": b, "by": by, "group": k, "n": int(m.sum())}
                for row in ROWS: r[row] = int(per[row, b]["pass"][m].sum()); r[row + " drop"] = int(per[row, b]["drop"][m].sum())
                for row in [f"{new_c} cur", f"{new_s} sp"]:
                    d, ci = paired(per["a2x-L cur", b]["pass"][m], per[row, b]["pass"][m])
                    r[row + " diff"] = [round(d, 3), round(ci[0], 3), round(ci[1], 3)]
                res.append(r)
    json.dump(res, open("runs/lineups/e31_table.json", "w"), indent=1)
    pickle.dump({k: {kk: vv.tolist() for kk, vv in v.items()} for k, v in per.items()}, open("runs/lineups/e31_per.pkl", "wb"))
    for r in res:
        if r["by"] == "shape" and r["set"] not in ("arith2s",): continue
        print(f"{r['set']:8s} {r['group'][:34]:34s} n {r['n']:4d}  " + "  ".join(f"{row} {r[row]}/{r[row + ' drop']}" for row in ROWS) + "  " + "  ".join(f"d {r[row + ' diff']}" for row in [f"{new_c} cur", f"{new_s} sp"]))
    # pooled over the "=" renders, each set's items in its "=" renders
    for row in [f"{new_c} cur", f"{new_s} sp"]:
        for name, sets in [("bank (arith2 eq, arith2b tight/eqn, arith2t)", ["arith2", "arith2b", "arith2t"]), ("small (arith2s)", ["arith2s"])]:
            a, n = [], []
            for b in sets:
                m = np.array([(b, q["render"]) in EQ for q in QS[f"{b}_e31c"].values()])
                a.append(per["a2x-L cur", b]["pass"][m]); n.append(per[row, b]["pass"][m])
            d, ci = paired(np.concatenate(a), np.concatenate(n))
            print(f"{row} vs a2x-L cur, {name}: {np.concatenate(n).mean():.3f} vs {np.concatenate(a).mean():.3f}, diff {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] over {len(np.concatenate(a))}")

#%% python e31_score.py luna <lens> <tag>: gpt-6-luna on every prompt of arith2s and arith2t, and the "=" renders of arith2 (eq) and arith2b (tight, eqn)
if sys.argv[1] == "luna":
    lens, tag = sys.argv[2], sys.argv[3]
    add_sup("a2x-L", lens)
    got = {}
    for src, tg in [(lens, tag), ("a2x-L", "e31c")]:
        for b in ["arith2s", "arith2t", "arith2", "arith2b"]:
            s = f"{b}_{tg}"
            toks, qs = readouts(src, s), {i: q for i, q in QS[s].items() if b in ("arith2s", "arith2t") or (b, q["render"]) in EQ}
            subs = [{"id": i, "readouts": [{"layer": v, "tokens": toks[i][v]} for v in LINEUP]} for i in qs]
            name = f"e31_luna_{s}_{src}"
            card = ThreadPoolExecutor().submit(evaluate, subs, name=name, model="gpt-6-luna", judge=None, questions=qs, out_dir=f"runs/{name}").result()
            print(f"{name}: calls {card['run']['judge_calls_made']}, ${card['run']['judge_cost_usd']}", flush=True)
            got[src, b] = {r["id"]: r["pass"] for r in map(json.loads, open(f"runs/{name}/results.jsonl"))}
    rows = {}
    for b in ["arith2s", "arith2t", "arith2", "arith2b"]:
        qs = [(i, q) for i, q in QS[f"{b}_e31c"].items() if i in got["a2x-L", b]]
        for r in dict.fromkeys(q["render"] for _, q in qs):
            ids = [i for i, q in qs if q["render"] == r]
            a, n = [got["a2x-L", b][i] for i in ids], [got[lens, b][i] for i in ids]
            d, ci = paired(a, n)
            rows[f"{b} {r}"] = [sum(n), sum(a), len(ids), d, *ci]
            print(f"luna {b:8s} {r:6s} {lens} {sum(n)}/{len(ids)}  a2x-L {sum(a)}/{len(ids)}  diff {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    json.dump(rows, open(f"runs/lineups/e31_luna_{lens}_{tag}.json", "w"), indent=1)

#%% python e31_score.py calib <lens> <tag>: E23's mixes (share s of small items in a render, the rest the bank in that render), the four lenses' rates against their A rows,
# with <lens> beside a2x-L. The other three lenses' rates are E23's (runs/lineups/e23_mix_fit.json, at shares 0 and 1, interpolated: the mix rate is linear in the share).
if sys.argv[1] == "calib":
    lens, tag = sys.argv[2], sys.argv[3]
    add_sup(lens)
    fit = json.load(open("runs/lineups/e23_mix_fit.json"))
    BANK = {"eq": ("arith2", "eq"), "teq": ("arith2t", "teq"), "eqnl": ("arith2t", "eqnl"), "tight": ("arith2b", "tight")}
    ROW = [0.66, 0.67, 0.77, 0.96]  # starter, ink, a2x-L, mingly
    def rate(b, r):
        s = f"{b}_{tag}"
        V = votes(lens, s)[:, LINEUP]
        count = (V[:, :, None] == np.arange(5)).sum(1)
        g = count[np.arange(len(count)), GOLD[s]].copy()
        count[np.arange(len(count)), GOLD[s]] = -1
        m = np.array([q["render"] == r for q in QS[s].values()])
        return float((g > count.max(1))[m].mean())
    out = {}
    for r, (b, rb) in BANK.items():
        bank, small = rate(b, rb), rate("arith2s", r)
        for k in range(11):
            sh = k / 10
            other = [(1 - sh) * x0 + sh * x1 for x0, x1 in zip(fit[f"{r}/0.0"][1], fit[f"{r}/1.0"][1])]
            new = (1 - sh) * bank + sh * small
            d4 = sum((x - y) ** 2 for x, y in zip(other, ROW))
            d3 = d4 - (other[2] - ROW[2]) ** 2
            out[f"{r}/{sh}"] = {"starter": other[0], "ink": other[1], "a2x-L": other[2], "mingly": other[3], lens: new, "dist_e23": d4, "dist_3": d3, "dist_new_for_a2": d3 + (new - ROW[2]) ** 2}
        print(f"{r:6s} {lens} bank {bank:.3f} small {small:.3f}")
    json.dump(out, open(f"runs/lineups/e31_calib_{lens}_{tag}.json", "w"), indent=1)
    for k, v in sorted(out.items(), key=lambda kv: kv[1]["dist_e23"])[:12]:
        print(f"{k:9s} E23 dist {v['dist_e23']:.3f} (3-lens {v['dist_3']:.3f})  starter {v['starter']:.2f} ink {v['ink']:.2f} a2x-L {v['a2x-L']:.2f} mingly {v['mingly']:.2f}  -> {lens} {v[lens]:.2f} (dist with it as a2 {v['dist_new_for_a2']:.3f})")

#%% python e31_score.py boundary <lens> ...: each lens read under E30's boundary rule (plain text gets 220 appended only after a space-led token or . , : ; ? !, or is read at its own
# final 220; otherwise at its last token; chat at the appended <|content_text|>), assembled per question from its e31s and e31c votes. Per render of the arithmetic sets, against a2x-L at e31c.
if sys.argv[1] == "boundary":
    from utils import tok
    add_sup("a2x-L", *sys.argv[2:])
    def boundary(q):
        ids = tok(q["model_input"], add_special_tokens=False)["input_ids"]
        last = tok.decode([ids[-1]])
        return q["model_input"].endswith("<|message_model|>") or ids[-1] == 220 or (last[:1] == " " and last.strip() != "") or last in (".", ",", ":", ";", "?", "!")
    def passes(src, b, bd):
        V = np.where(bd[:, None], votes(src, f"{b}_e31s"), votes(src, f"{b}_e31c"))[:, LINEUP]
        count = (V[:, :, None] == np.arange(5)).sum(1)
        g = count[np.arange(len(count)), GOLD[f"{b}_e31c"]].copy()
        count[np.arange(len(count)), GOLD[f"{b}_e31c"]] = -1
        return g > count.max(1), (V == GOLD[f"{b}_e31c"][:, None]).any(1)
    out = {}
    for b in ARITH:
        qs = list(QS[f"{b}_e31c"].values())
        bd = np.array([boundary(q) for q in qs])
        base, _ = passes("a2x-L", b, np.zeros(len(qs), bool))
        res = {src: passes(src, b, bd) for src in ["a2x-L", *sys.argv[2:]]}
        key = np.array([render_of(b, q) for q in qs])
        for r in dict.fromkeys(key):
            m = key == r
            line = f"{b:8s} {r:10s} n {m.sum():4d} appended {bd[m].sum():4d}  a2x-L cur {base[m].sum()}"
            for src, (p, drop) in res.items():
                d, ci = paired(base[m], p[m])
                out[f"{b} {r} {src}"] = [int(p[m].sum()), int(drop[m].sum()), int(m.sum()), d, *ci]
                line += f"  {src} bd {p[m].sum()}/{drop[m].sum()} ({d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}])"
            print(line)
    json.dump(out, open("runs/lineups/e31_boundary.json", "w"), indent=1)
