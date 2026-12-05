#%% E23: the probe submission looped-lens-challenge/submission_v2_allsum (every prompt read with the two-step arithmetic lens a2x-L at visits 42-47, chat at the appended token).
#   python e23_probe.py check <dir>   the entry's NDIF readouts in <dir>/out/readouts.jsonl against lineups.py's local a2x-L readouts of the same questions
#   python e23_probe.py local         a2x-L at 42-47 on every render of the two-step arithmetic test, luna table and exact match: what the probe should read on A per render
import json
import sys

from mechtools import *

from lineups import QS, lines, add_sup, readouts, score_lineup, gate_groups

add_sup("a2x-L")
A2 = lines("a2x-L", range(42, 48))
SET_OF = lambda i: "arith2b" if i.split("-")[1] in ("eqn", "ceqn", "tight", "what") else "arith2" if i.startswith("arith2-") else "clean"

if sys.argv[1] == "check":
    got = {r["id"]: {x["layer"]: x["tokens"] for x in r["readouts"]} for r in map(json.loads, open(f"{sys.argv[2]}/out/readouts.jsonl"))}
    same, top = [], []
    for i, per_visit in got.items():
        want = readouts("a2x-L", SET_OF(i))[i]
        assert sorted(per_visit) == list(range(42, 48)), (i, sorted(per_visit))
        s = [len(set(per_visit[v]) & set(want[v])) / 10 for v in per_visit]
        tp = [per_visit[v][0] == want[v][0] for v in per_visit]
        same += s; top += tp
        print(f"{i:45s} shared top-10 {np.mean(s):.0%}, same top token {np.mean(tp):.0%}; v44 NDIF {per_visit[44][:4]} local {want[44][:4]}")
    print(f"{len(got)} questions: shared top-10 {np.mean(same):.1%}, same top token {np.mean(top):.1%}")

if sys.argv[1] == "local":
    out = {}
    for s in ["arith2", "arith2b"]:
        for judge in ["luna-table", "string-match"]:
            p = score_lineup(A2, s, f"e23_{s}_a2x-L_42-47_{judge}", judge_model=judge)
            for r in dict.fromkeys(q["render"] for q in QS[s].values()):
                ids = [i for i, q in QS[s].items() if q["render"] == r]
                out[f"{s}/{r}/{judge}"] = sum(p[i] for i in ids)
                print(f"{s} {r:6s} {judge:12s} a2x-L 42-47: {sum(p[i] for i in ids)}/{len(ids)}")
    json.dump(out, open("runs/lineups/e23_a2_renders.json", "w"), indent=1)

#%% python e23_probe.py mix: on each render, what the three submissions read (v2: gate on; diag: a2 on plain, gen 44-47 on chat; allsum: a2 everywhere) and the gate's firing rate.
# A mix of chat and plain in A then follows from the probe's A row: allsum A - diag A = f_chat * (a2 on chat - gen on chat).
if sys.argv[1] == "mix":
    add_sup("gen2-L-a1")
    GEN_CHAT, GEN_PLAIN = lines("gen2-L-a1", range(44, 48)), lines("gen2-L-a1", [12, 24, 36, *range(43, 48)])
    out = {}
    for s in ["arith2", "arith2b"]:
        a2, gen_chat, gen_plain = (score_lineup(L, s, f"e23_{s}_{n}_luna-table") for n, L in [("a2x-L_42-47", A2), ("gen2-L-a1_44-47", GEN_CHAT), ("gen2-L-a1_12,24,36,43-47", GEN_PLAIN)])
        fired = dict(zip(QS[s], gate_groups(s) == "arith2"))
        for r in dict.fromkeys(q["render"] for q in QS[s].values()):
            ids = [i for i, q in QS[s].items() if q["render"] == r]
            chat = QS[s][ids[0]]["model_input"].endswith("<|message_model|>")
            gen = gen_chat if chat else gen_plain
            row = {"chat": chat, "gate": sum(fired[i] for i in ids), "a2": sum(a2[i] for i in ids), "gen": sum(gen[i] for i in ids), "v2": sum(a2[i] if fired[i] else gen[i] for i in ids), "diag": sum(gen[i] if chat else a2[i] for i in ids), "allsum": sum(a2[i] for i in ids)}
            out[f"{s}/{r}"] = {k: v if isinstance(v, bool) else int(v) for k, v in row.items()}
            print(f"{s} {r:6s} " + " ".join(f"{k} {v}" for k, v in row.items()))
    json.dump(out, open("runs/lineups/e23_mix.json", "w"), indent=1)
