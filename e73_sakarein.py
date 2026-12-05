#%% E73 stage 0: Sakarein's public J-lens (a detached backward pass, "run B") against jlens-final-fw160.mean and the logit lens, at the nine visits its file holds, at the entry's position.
#   python e73_sakarein.py cos      each of its matrices against ours: cosine as flat vectors, and the ratio of norms
#   python e73_sakarein.py read     top 10 of the three lenses at the nine visits for every question -> runs/e73/tokens_<lens>.json
#   python e73_sakarein.py luna     one gpt-6-luna call per question and lens, nine lines each -> runs/e73/luna/<set>_<lens>/
#   python e73_sakarein.py table    per-line gold shares and pass rates of fixed lineups, per family
# Questions, states and families are E58's (clean, broad, cand, cand2 without conj; the appended <|content_text|> for chat, the last token for plain text). Everything runs on the CPU and nothing imports utils.py, which puts the unembedding on the GPU.
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoTokenizer

from mechtools import *

sys.path.append("looped-lens-challenge/final-evals")
from lens_eval import data
from lens_eval.run import evaluate

VIS = [32, 34, 36, 42, 43, 44, 45, 46, 47]
OUT = "runs/e73"
os.makedirs(OUT, exist_ok=True)
QS = {s: {i: q for i, q in data.read_questions(f"data/{s}.jsonl").items() if q["family"] != "conj"} for s in ("clean", "broad", "cand", "cand2")}
META = json.load(open("runs/e70/unknown.json"))  # E58's family of every question, and its gold
FAM, GOLD = META["family"], META["gold"]
GROUPS = {"hidden step": ("c-hop", "chain-d2", "chain-d3", "mmh", "mlh"), "story": ("assoc", "rba", "poem"), "next token": ("c-entity", "c-proc", "broad", "broad-arith")}
LINEUPS = {"32,34,36": ("32", "34", "36"), "43-46": ("43", "44", "45", "46"), "all 9": tuple(map(str, VIS))}

def matrices(name):
    """[9, d, d] fp32: the lens's matrix for the state entering each visit of VIS."""
    if name == "sak":
        with safe_open(hf_hub_download("Sakarein/inkling-2-mini-jlens", "jlens_run_B_v32_v34_v36_v42_v43_v44_v45_v46_v47.safetensors", revision="bc95e7e238d41877aa4679516d63e1b019aaebe0"), "pt") as f:
            return t.stack([f.get_tensor(f"visit_{v}") for v in VIS])
    with safe_open(hf_hub_download("eekay/looplens-jlens", "jlens-final-fw160/jlens.safetensors"), "pt") as f:
        return t.stack([f.get_slice("J_mean")[v] for v in VIS]).float()  # source v is the state entering visit v (none of VIS is 18 or 30)

def states(s):
    """[n, 9, d] fp32 at the entry's position, in QS[s] order."""
    if s == "cand2": return t.stack([t.load(f"acts/e45/{i}.pt", mmap=True)[VIS, -1] for i in QS[s]]).float()
    with safe_open(f"runs/sup/{s}_states.safetensors", "pt") as f:
        ids = json.loads(f.metadata()["ids"])
        return f.get_tensor("cstates")[[ids.index(i) for i in QS[s]]][:, VIS].float()

if sys.argv[1] == "cos":
    A, B = matrices("sak"), matrices("jlens")
    eye = t.eye(2304)
    for v, a, b in zip(VIS, A, B):
        cos = lambda x, y: ((x * y).sum() / x.norm() / y.norm()).item()
        print(f"visit {v}: cosine {cos(a, b):.3f} | norms {a.norm().item():.1f} and {b.norm().item():.1f} | cosine with the identity {cos(a, eye):.3f} and {cos(b, eye):.3f}")

if sys.argv[1] == "read":
    W = load_file("weights/unembed.safetensors")
    U, g = W["model.llm.unembed.weight"][:200058].float(), W["model.llm.norm.weight"].float()
    vocab = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini").batch_decode([[i] for i in range(len(U))])
    unembed = lambda x: (x * x.pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt() * g) @ U.T  # llm.norm, then the unembedding
    H = {s: states(s) for s in QS}
    for name in ("logit", "jlens", "sak"):
        M = None if name == "logit" else matrices(name)
        out = {}
        with t.inference_mode():
            for s in QS:
                for k in pbar(range(0, len(QS[s]), 32), desc=f"{name} {s}"):
                    h = H[s][k:k + 32]
                    top = unembed(h if M is None else t.einsum("vij,nvj->nvi", M, h)).topk(10).indices.tolist()
                    out |= {i: [[vocab[j] for j in row] for row in rows] for i, rows in zip(list(QS[s])[k:k + 32], top)}
        json.dump(out, open(f"{OUT}/tokens_{name}.json", "w"), ensure_ascii=False)

if sys.argv[1] == "luna":
    for name in sys.argv[2:] or ("logit", "jlens", "sak"):
        toks = json.load(open(f"{OUT}/tokens_{name}.json"))
        for s, qs in QS.items():
            subs = [{"id": i, "readouts": [{"layer": v, "tokens": x} for v, x in zip(VIS, toks[i])]} for i in qs]
            card = ThreadPoolExecutor().submit(evaluate, subs, name=f"e73_{s}_{name}", model="gpt-6-luna", questions=qs, out_dir=f"{OUT}/luna/{s}_{name}").result()
            print(f"{name} on {s}: calls {card['run']['judge_calls_made']}, cost ${card['run']['judge_cost_usd']}", flush=True)

if sys.argv[1] == "table":
    V = {name: {r["id"]: r["layer_votes"] for s in QS for r in map(json.loads, open(f"{OUT}/luna/{s}_{name}/results.jsonl"))} for name in ("logit", "jlens", "sak")}
    fams = [f for f in dict.fromkeys(FAM.values()) if f]
    def passed(votes, i, lines):
        count = Counter(votes[v] for v in lines if votes.get(v))
        return count[GOLD[i]] > max([n for o, n in count.items() if o != GOLD[i]], default=0)
    line = {name: {f: [float(np.mean([V[name][i].get(str(v)) == GOLD[i] for i in V[name] if FAM[i] == f])) for v in VIS] for f in fams} for name in V}
    ok = {name: {lu: {i: passed(V[name][i], i, lines) for i in V[name]} for lu, lines in LINEUPS.items()} for name in V}
    rate = lambda p, group: float(np.mean([np.mean([p[i] for i in p if FAM[i] == f]) for f in group]))
    def boot(a, b, group, n=2000):
        rng, d = np.random.default_rng(0), [np.array([a[i] - b[i] for i in a if FAM[i] == f], float) for f in group]
        return np.percentile([np.mean([rng.choice(x, len(x)).mean() for x in d]) for _ in range(n)], [2.5, 97.5])
    print("share of questions whose line votes for the gold, per visit (logit / jlens / sak)\n| family (n) | " + " | ".join(map(str, VIS)) + " |\n|" + "---|" * (len(VIS) + 1))
    for f in fams:
        print(f"| {f} ({sum(x == f for x in FAM.values())}) | " + " | ".join("/".join(f"{line[name][f][k]:.2f}" for name in V) for k in range(len(VIS))) + " |")
    for g, group in GROUPS.items():
        print(f"| mean, {g} | " + " | ".join("/".join(f"{np.mean([line[name][f][k] for f in group]):.2f}" for name in V) for k in range(len(VIS))) + " |")
    print("\npasses as a submission (logit / jlens / sak)\n| family (n) | " + " | ".join(LINEUPS) + " |\n|---|---|---|---|")
    for f in fams:
        print(f"| {f} ({sum(x == f for x in FAM.values())}) | " + " | ".join("/".join(str(sum(ok[name][lu][i] for i in ok[name][lu] if FAM[i] == f)) for name in V) for lu in LINEUPS) + " |")
    for g, group in list(GROUPS.items()) + [("all families", fams)]:
        print(f"\n{g}: " + "; ".join(f"{lu}: logit {rate(ok['logit'][lu], group):.3f}, jlens {rate(ok['jlens'][lu], group):.3f}, sak {rate(ok['sak'][lu], group):.3f}, sak - jlens {rate(ok['sak'][lu], group) - rate(ok['jlens'][lu], group):+.3f} ({'{:+.3f} to {:+.3f}'.format(*boot(ok['sak'][lu], ok['jlens'][lu], group))})" for lu in LINEUPS))
    json.dump({"line": line, "pass": {name: {lu: {f: int(sum(p[i] for i in p if FAM[i] == f)) for f in fams} for lu, p in ok[name].items()} for name in ok}, "n": {f: sum(x == f for x in FAM.values()) for f in fams}, "visits": VIS}, open(f"{OUT}/table.json", "w"), indent=1)
