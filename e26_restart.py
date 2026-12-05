#%% E26, Tav side: the restart readers of box_restart.py (visits 37-41, trained on box ll-s2a and ll-s2b) on local two-hop, judged with the luna table, and their swap tests.
#   python e26_restart.py fetch   copy runs/restart from the Hub (eekay/looplens-sup, restart-e26/) and write the readouts into lineups' cache (runs/lineups/<set>_<source>_tokens.json)
#   python e26_restart.py score   lineups of restart lines and the v2 entry's plain-text route on both renders of local two-hop (e22_hop: as clean.jsonl; e22_hops: a trailing space)
#   python e26_restart.py swap    swap tests: whose bridge the readout names when the state at its visit comes from a donor prompt
# Sources: rs-plain (mingly's construction), rs-swap (trained on donors' states in half the batches), rs-model (no edit: the model's own output, one line), gen2box (the v2 general
# lens, fp16 as in the entry, read on the box with no swap at 12, 24, 36, 43-47: the entry's plain-text route).
import sys

from huggingface_hub import snapshot_download

from mechtools import *

from utils import TableJudge, data
from lineups import SETS, QS, GOLD, GROUPS, passes, lines

STAGE = sys.argv[1]
TEST = ["e22_hop", "e22_hops"]
for s in TEST:  # registered as space_c.py does, read from the cached readouts only
    SETS[s] = (f"data/{s}.jsonl", None)
    QS[s] = data.read_questions(f"data/{s}.jsonl")
    GOLD[s] = np.array([q["options"].index(q["intermediate"]) for q in QS[s].values()])
    src = np.array([q["source"] for q in QS[s].values()])
    GROUPS[s] = {"headline (wsb + fresh)": src != "new", "all": src != ""}

#%% python e26_restart.py fetch
if STAGE == "fetch":
    snapshot_download("eekay/looplens-sup", allow_patterns="restart-e26/*", local_dir="runs/restart_hub")
    R = "runs/restart_hub/restart-e26"
    for s in TEST:
        for name in ["rs-plain", "rs-swap", "model"]:
            if os.path.exists(f"{R}/{s}_{name}_tokens.json"):
                T = json.load(open(f"{R}/{s}_{name}_tokens.json"))
                if name == "model": T = {i: {"37": r["37"]} for i, r in T.items()}  # one line: the same at every visit
                json.dump(T, open(f"runs/lineups/{s}_{'rs-model' if name == 'model' else name}_tokens.json", "w"), ensure_ascii=False)
        if os.path.exists(f"{R}/{s}_downstream.json"):
            D = json.load(open(f"{R}/{s}_downstream.json"))["tokens"]
            json.dump({i: {v: r["None"][v] for v in ["12", "24", "36", "43", "44", "45", "46", "47"]} for i, r in D.items()}, open(f"runs/lineups/{s}_gen2box_tokens.json", "w"), ensure_ascii=False)
    print(f"{green}fetched{endc}", os.listdir(R))

#%% python e26_restart.py score: each lineup on both renders, passed/n on the headline half (workspace-bench and fresh, 218) and on all 450
if STAGE == "score":
    L = {
        "v2 plain route: gen 12,24,36,43-47": lines("gen2box", [12, 24, 36, 43, 44, 45, 46, 47]),
        "gen 43-47": lines("gen2box", range(43, 48)),
        "rs-plain 37-41": lines("rs-plain", range(37, 42)),
        "rs-swap 37-41": lines("rs-swap", range(37, 42)),
        "rs-plain 37-41 + gen 43-47": lines("rs-plain", range(37, 42)) + lines("gen2box", range(43, 48)),
        "rs-swap 37-41 + gen 43-47": lines("rs-swap", range(37, 42)) + lines("gen2box", range(43, 48)),
        "gen 36 + rs-plain 37-41 + gen 43-46": lines("gen2box", [36]) + lines("rs-plain", range(37, 42)) + lines("gen2box", range(43, 47)),
        "the model's own output, one line": lines("rs-model", [37]),
    }
    L |= {f"rs-plain {v} alone": lines("rs-plain", [v]) for v in range(37, 42)}
    rows = {}
    print(f"{'lineup':42s} " + " ".join(f"{s + ' ' + g[:8]:>22s}" for s in TEST for g in GROUPS[s]))
    for name, lineup in L.items():
        cells = []
        for s in TEST:
            p = passes(lineup, s)
            for g, m in GROUPS[s].items():
                cells.append((s, g, int(p[m].sum()), int(m.sum())))
        rows[name] = cells
        print(f"{name:42s} " + " ".join(f"{a:>15d}/{n:<3d} {a / n:.2f}" for _, _, a, n in cells), flush=True)
    json.dump(rows, open("runs/lineups/e26_score.json", "w"))

#%% python e26_restart.py swap: per visit, the share of hosts whose swapped readout names the donor's bridge, the host's bridge (luna table), and for the model's own output the answers
if STAGE == "swap":
    judge = TableJudge()
    R = "runs/restart_hub/restart-e26"
    names_any = lambda toks, x: any(judge.names(w, x) for w in toks)
    out = {}
    for s in TEST:
        qs = QS[s]
        for name in ["rs-plain", "rs-swap", "model"]:
            if not os.path.exists(f"{R}/{s}_{name}_swap.json"): continue
            S = json.load(open(f"{R}/{s}_{name}_swap.json"))
            donor, T = S["donor"], S["tokens"]
            for v in ["37", "38", "39", "40", "41"]:
                d = np.mean([names_any(T[i][v], qs[donor[i]]["intermediate"]) for i in qs])
                h = np.mean([names_any(T[i][v], qs[i]["intermediate"]) for i in qs])
                da = np.mean([names_any(T[i][v], qs[donor[i]]["answer"]) for i in qs])
                ha = np.mean([names_any(T[i][v], qs[i]["answer"]) for i in qs])
                out[f"{s}|{name}|{v}"] = (d, h, da, ha)
                print(f"{s:9s} {name:9s} swap at {v}: bridge donor {d:.2f} host {h:.2f}; answer donor {da:.2f} host {ha:.2f}")
        if os.path.exists(f"{R}/{s}_downstream.json"):
            S = json.load(open(f"{R}/{s}_downstream.json"))
            donor, T = S["donor"], S["tokens"]
            for site in ["None", "36", "41", "42"]:
                for v in ["36", "43", "44", "45", "46", "47", "model"]:
                    d = np.mean([names_any(T[i][site][v], qs[donor[i]]["intermediate"]) for i in qs])
                    h = np.mean([names_any(T[i][site][v], qs[i]["intermediate"]) for i in qs])
                    da = np.mean([names_any(T[i][site][v], qs[donor[i]]["answer"]) for i in qs])
                    ha = np.mean([names_any(T[i][site][v], qs[i]["answer"]) for i in qs])
                    out[f"{s}|gen2-downstream-{site}|{v}"] = (d, h, da, ha)
                    print(f"{s:9s} v2 general lens, swap at {site}, read {v}: bridge donor {d:.2f} host {h:.2f}; answer donor {da:.2f} host {ha:.2f}")
    json.dump(out, open("runs/lineups/e26_swap.json", "w"))
