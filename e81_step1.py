#%% E81 step 1: does a shippable mean vector (runs/e81/means.safetensors, e81_vec.py) reproduce E70's gain on the general lens? E70's questions, lines and judge.
#   python e81_step1.py read     tokens of lines 43-47 for arms tr-ml-l1.0-k50 (per format) and fw-ml-l1.0-k50 -> runs/e81/step1_tokens.json; checks the base tokens against E70's
#   python e81_step1.py luna     gpt-6-luna on E70's target and next-token families -> runs/e81/luna1/<set>_gen_<arm>/
#   python e81_step1.py score    E70's table for the general lens at 44-47: E70's base and primary arm beside the two new arms
import sys
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from glob import glob

from safetensors import safe_open

from mechtools import *

from e70_contrast import QS, VIS, LINES, family, states, gen_lens, logprobs, top10, subs_of, is_chat, TARGET, NEXTTOK, VOCAB
from lens_eval.run import evaluate

with safe_open("runs/e81/means.safetensors", "pt", device="cuda") as f:
    M, MV = {k: f.get_tensor(k) for k in f.keys()}, json.loads(f.metadata()["visits"])
ROWS = [MV.index(v) for v in LINES]
ARMS = {"tr-ml-l1.0-k50": lambda c: M["tr.chat" if c else "tr.plain"][ROWS], "fw-ml-l1.0-k50": lambda c: M["fw"][ROWS]}

if __name__ == "__main__" and sys.argv[1] == "read":
    lens, out = gen_lens(), {a: {} for a in ["base", *ARMS]}
    with t.inference_mode():
        for s in QS:
            for i, h in zip(pbar(QS[s], desc=s), states(s)[:, VIS]):
                lp = logprobs(lens, h)
                out["base"][i] = [[VOCAB[j] for j in row] for row in lp.topk(10).indices.tolist()]
                for a, m in ARMS.items(): out[a][i] = top10(lp, m(is_chat(QS[s][i])), 1.0, 50)
    old = json.load(open("runs/e70/tokens_gen.json"))["base"]
    print(f"base tokens equal to E70's on {np.mean([out['base'][i] == old[i] for i in old]):.4f} of {len(old)} questions")
    json.dump(out, open("runs/e81/step1_tokens.json", "w"), ensure_ascii=False)

if __name__ == "__main__" and sys.argv[1] == "luna":
    toks = json.load(open("runs/e81/step1_tokens.json"))
    for arm in ARMS:
        for s, qs in QS.items():
            qs = {i: q for i, q in qs.items() if family(s, q) in TARGET + NEXTTOK}
            card = ThreadPoolExecutor().submit(evaluate, subs_of(toks[arm], qs), name=f"e81_s1_{s}", model="gpt-6-luna", questions=qs, out_dir=f"runs/e81/luna1/{s}_gen_{arm}").result()
            print(f"{arm} on {s}: calls {card['run']['judge_calls_made']}", flush=True)

if __name__ == "__main__" and sys.argv[1] == "score":
    META = json.load(open("runs/e70/unknown.json"))
    FAM, GOLD = META["family"], META["gold"]
    M7, NT, SUB = ("assoc", "rba", "mmh", "mlh", "poem"), ("c-entity", "c-proc", "c-hop", "broad", "broad-arith"), ("44", "45", "46", "47")
    V = {}
    for path in glob("runs/e70/luna1/*_gen_base/results.jsonl") + glob("runs/e70/luna1/*_gen_fmt-ml-l1.0-k50/results.jsonl") + glob("runs/e81/luna1/*/results.jsonl"):
        arm = path.split("/")[3].split("_")[-1]
        V.setdefault(arm, {}).update({r["id"]: r.get("layer_votes") for r in map(json.loads, open(path))})
    assert not [k for k, v in V.items() if None in v.values()], "judge_failed rows"
    passed = lambda votes, i: (lambda c: c[GOLD[i]] > max([n for o, n in c.items() if o != GOLD[i]], default=0))(Counter(votes[v] for v in SUB if v in votes))
    P = {a: {i: passed(v, i) for i, v in vs.items()} for a, vs in V.items()}
    rate = lambda ok, fams: float(np.mean([np.mean([ok[i] for i in ok if FAM[i] == f]) for f in fams]))
    def boot(a, b, fams, n=2000):
        rng, d = np.random.default_rng(0), {f: np.array([a[i] - b[i] for i in a if FAM[i] == f], float) for f in fams}
        return np.percentile([np.mean([rng.choice(x, len(x)).mean() for x in d.values()]) for _ in range(n)], [2.5, 97.5])
    fams = [f for f in dict.fromkeys(FAM.values()) if f and any(FAM[i] == f for i in P["base"])]
    print("| arm | " + " | ".join(f"{f} ({sum(FAM[i] == f for i in P['base'])})" for f in fams) + " | M7 mean | next-token mean | M7 - base (95%) | next-token - base (95%) |\n|" + "---|" * (len(fams) + 5))
    for a, ok in P.items():
        d7, dn = (rate(ok, g) - rate(P["base"], g) for g in (M7, NT))
        (l7, h7), (ln, hn) = boot(ok, P["base"], M7), boot(ok, P["base"], NT)
        print(f"| {a} | " + " | ".join(str(sum(ok[i] for i in ok if FAM[i] == f)) for f in fams) + f" | {rate(ok, M7):.3f} | {rate(ok, NT):.3f} | {d7:+.3f} ({l7:+.3f} to {h7:+.3f}) | {dn:+.3f} ({ln:+.3f} to {hn:+.3f}) |")
    for a in P:
        if a != "base": print(f"{a} per family gained/lost: " + ", ".join(f"{f} +{sum(P[a][i] and not P['base'][i] for i in P[a] if FAM[i] == f)}/-{sum(P['base'][i] and not P[a][i] for i in P[a] if FAM[i] == f)}" for f in M7 + NT))
