#%% E66 U6, Tav side: score readers on the wrong-bridge set (data/e66_wrongbridge.jsonl, states in acts/e66_wrongbridge/) by how often they name the model's bridge and the true one, with gpt-6-luna.
#   python e66_wbscore.py judge    one judge call per question and reader -> runs/e66/wb_<reader>/
#   python e66_wbscore.py rates    per reader and line: the share naming the model's bridge, the true bridge, both -> runs/e66/u6_rates.json, and the tables
# Readers, all at the last token: the logit lens, the J-lens (jlens-final-fw160, J_mean) and the general sup lens (gen2-L-a1) entering 24, 36, 43-46; the general lens at the prelude
# visits 1-5 (gen-early, T3's check); rs-gen's restart lines 37-40 (v10's, run on the box); the model's output at 1, 2, 3 passes and the coda's logit lens at 44 after 1 and 2 passes.
import sys

from safetensors import safe_open

from mechtools import *

from utils import read, logit_lens, fitted_jlens, norm, data
from lens_eval.run import evaluate
from lens_eval.scoring import verified_mapping, layer_votes

STAGE = sys.argv[1]
jl = lambda path: [json.loads(l) for l in open(path)]
QS = {q["id"]: q for q in jl("data/e66_wrongbridge.jsonl")}
VISITS = [24, 36, 43, 44, 45, 46]

def gen_lens(visits):
    """gen2-L-a1 (the v2 entry's general lens, logit base) at these visits: unembed(alpha norm(h) + B A rms(h) + b), as lineups.sup_lens."""
    with safe_open("runs/sup/gen2-L-a1.safetensors", "pt", device="cuda") as f:
        A, B, b, alpha = (f.get_tensor(k).float()[visits] for k in ("A", "B", "b", "alpha"))
        assert json.loads(f.metadata()["cfg"])["base"] == "logit"
    def lens(model, h):
        h = h.float()
        rms = h * h.pow(2).mean(-1, keepdim=True).rsqrt()
        return model.lm_head((alpha[:, None] * norm(h.bfloat16()).float() + t.einsum("vdr,vre,ve->vd", B, A, rms) + b).bfloat16())
    return lens

def readouts():
    """{reader: {id: [{"layer", "tokens"}]}}."""
    P = json.load(open("runs/e66/passes_e66_wrongbridge.json"))
    rsg = json.load(open("runs/e66/rsg_e66_wrongbridge.json"))
    lenses = {"logit": (logit_lens, VISITS), "jlens": (fitted_jlens(VISITS), VISITS), "gen": (gen_lens(VISITS), VISITS), "gen-early": (gen_lens([1, 2, 3, 4, 5]), [1, 2, 3, 4, 5])}
    out = {r: {} for r in [*lenses, "rsg", "passes"]}
    for i in pbar(QS, desc="read"):
        acts = t.load(f"acts/e66_wrongbridge/{i}.pt")
        for r, (lens, vs) in lenses.items():
            out[r][i] = [{"layer": v, "tokens": toks} for v, toks in read(acts, lens=lens, visits=vs, pos=-1).items()]
        out["rsg"][i] = [{"layer": int(v), "tokens": toks} for v, toks in rsg[i].items()]
        out["passes"][i] = [{"layer": k, "tokens": v} for k, v in {"p1": [x for x, _ in P[i]["1"]["out"]], "p2": [x for x, _ in P[i]["2"]["out"]], "p3": [x for x, _ in P[i]["3"]["out"]], "p1L44": P[i]["1"]["lens"]["44"], "p2L44": P[i]["2"]["lens"]["44"]}.items()]
    return out

READERS = ["logit", "jlens", "gen", "gen-early", "rsg", "passes"]
if STAGE == "judge":
    R = readouts()
    qs = data.read_questions("data/e66_wrongbridge.jsonl")
    for r in READERS:
        D = f"runs/e66/wb_{r}"
        card = evaluate([{"id": i, "readouts": R[r][i]} for i in qs], name=f"e66_wb_{r}", model="gpt-6-luna", questions=qs, out_dir=D)
        print(f"{green}{D}: {card['run']['judge_calls_made']} new judge calls, {card['run']['judge_calls_reused']} reused, ${card['run']['judge_cost_usd']}{endc}", flush=True)

def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return (round(c - h, 3), round(c + h, 3))

if STAGE == "rates":
    rates, lines_true = {}, {}
    for r in READERS:
        D = f"runs/e66/wb_{r}"
        subs = {x["id"]: x["readouts"] for x in jl(f"{D}/submissions.jsonl")}
        calls = {c["id"]: c for c in (json.loads(l) for l in open(f"{D}/judge_calls.jsonl").read().split("\n")[:-1]) if c.get("parsed") is not None}
        named, votes = {}, {}
        for i, q in QS.items():
            m, _ = verified_mapping(calls[i]["parsed"], subs[i], 5)
            named[i] = {str(x["layer"]): {q["options"][o] for o in m.get(x["layer"], {})} for x in subs[i]}
            votes[i] = {str(ln): q["options"][o] for ln, o in layer_votes(m).items()}  # the bridge a line ranks first among the options it names
        lines_true[r] = {i: any(QS[i]["true_bridge"] in v for v in named[i].values()) for i in QS}
        for subset, ids in [("weak", list(QS)), ("strong", [i for i in QS if QS[i]["strong"]])]:
            lines = list(named[ids[0]])
            for ln in lines + ["any"]:
                got = lambda i, b: (b in named[i][ln]) if ln != "any" else any(b in s for s in named[i].values())
                mb, tb = sum(got(i, QS[i]["model_bridge"]) for i in ids), sum(got(i, QS[i]["true_bridge"]) for i in ids)
                dis = np.mean([np.mean([got(i, o) for o in QS[i]["options"] if o not in (QS[i]["model_bridge"], QS[i]["true_bridge"])]) for i in ids])  # the chance rate: one of the 3 other options, averaged
                only_true = sum(got(i, QS[i]["true_bridge"]) and not got(i, QS[i]["model_bridge"]) for i in ids)
                vm, vt = (sum(votes[i].get(ln) == QS[i][k] for i in ids) for k in ("model_bridge", "true_bridge")) if ln != "any" else (None, None)
                rates.setdefault(r, {}).setdefault(subset, {})[ln] = {"n": len(ids), "model": round(mb / len(ids), 3), "model_ci": wilson(mb, len(ids)), "true": round(tb / len(ids), 3), "true_ci": wilson(tb, len(ids)),
                    "true_not_model": round(only_true / len(ids), 3), "distractor": round(float(dis), 3), **({"vote_model": round(vm / len(ids), 3), "vote_true": round(vt / len(ids), 3)} if vm is not None else {})}
    for subset, ids in [("weak", list(QS)), ("strong", [i for i in QS if QS[i]["strong"]])]:  # each reader's true-bridge rate (any line) minus the logit lens's, paired bootstrap over questions
        for r in READERS:
            d = np.array([lines_true[r][i] for i in ids], float) - np.array([lines_true["logit"][i] for i in ids], float)
            b = [d[k].mean() for k in np.random.default_rng(0).integers(0, len(ids), (4000, len(ids)))]
            rates[r][subset]["true_any_minus_logit"] = [round(float(d.mean()), 3), round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]
    json.dump(rates, open("runs/e66/u6_rates.json", "w"), indent=1)
    for subset in ["weak", "strong"]:
        print(f"\n{subset}: model's bridge / true bridge / one other option (mean of the 3)")
        for r in READERS:
            print(f"| {r} | " + " | ".join(f"{ln} {v['model']:.2f} / {v['true']:.2f} / {v['distractor']:.2f}" + (f" (votes {v['vote_model']:.2f} / {v['vote_true']:.2f})" if "vote_model" in v else "") for ln, v in rates[r][subset].items() if ln != "true_any_minus_logit") + f" | true(any) - logit {rates[r][subset]['true_any_minus_logit']} |")
