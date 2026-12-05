#%% E70 (W5's M7): a fixed mean readout subtracted from a line's log-probabilities, for the logit lens, jlens-final-fw160.mean and E58's later-token reader (new) at lines 43-47.
# A line's tokens are the top 10 of  lp - lam * m,  lp = log_softmax(lens(h)),  m a fixed vector per lens, visit and reference set; with k = 50 only the line's own top 50 are re-ranked.
#   python e70_contrast.py read [lens ...]      the means, then every arm's top 10 at 43-47 for every question -> runs/e70/tokens_<lens>.json
#   python e70_contrast.py table [lens ...]     every arm's five lines judged per set with the luna table -> runs/e70/table/<set>_<lens>_<arm>/, never-judged shares -> runs/e70/unknown.json
#   python e70_contrast.py luna <draw> <lens>:<arm> ...    the same lines with gpt-6-luna on the target and next-token families -> runs/e70/luna<draw>/<set>_<lens>_<arm>/
# e70_score.py turns the per-line verdicts into pass rates of the 43-46 submission and per-line gold shares.
# States and families are E58's (e58_test.py): the entry's position, clean, broad, cand, cand2. No gold label is used anywhere before the judging.
# Reference sets for m. fw: 3,008 FineWeb positions (cache shard 8, which E58's reader was not trained on). fmt: the questions of the other three sets that have this question's format
# (chat, read at the appended <|content_text|>, or plain text, read at the last token), so a question's own set never enters its mean.
# Kinds of m. ml: the mean of the reference readouts' log-probabilities. ms: the log-probabilities of the lens applied to the mean reference state.
import sys
from concurrent.futures import ThreadPoolExecutor

from safetensors import safe_open

from mechtools import *

from utils import local, logit_lens, fitted_jlens, TableJudge
from lens_eval.run import evaluate
from e58_test import QS, VIS, VOCAB, family, states, e58_lens, TARGET, NEXTTOK
from lineups import sup_lens

OUT = "runs/e70"
os.makedirs(OUT, exist_ok=True)
LINES = [43, 44, 45, 46, 47]
ROWS = [VIS.index(v) for v in LINES]
ARMS = [(ref, kind, lam, k) for ref in ("fw", "fmt") for kind in ("ml", "ms") for lam in (0.5, 1.0) for k in (50, 0)]
arm_name = lambda a: "base" if a is None else f"{a[0]}-{a[1]}-l{a[2]}-k{a[3]}"
PRIMARY = "fmt-ml-l1.0-k50"  # fixed before any score
def gen_lens():
    """The v2 general lens (sup-logit-tr21522-r256oa, v8_plain's lines), which takes all 48 visits, wrapped to take the states of VIS."""
    gen = sup_lens("gen2-L-a1")[0]
    def lens(model, h):
        full = t.zeros(48, h.shape[-1], dtype=h.dtype, device=h.device)
        full[VIS] = h
        return gen(model, full)[VIS]
    return lens

LENSES = {"logit": lambda: logit_lens, "jlens": lambda: fitted_jlens(VIS), "new": lambda: e58_lens("new")[0], "gen": gen_lens}
is_chat = lambda q: q["model_input"].endswith("<|message_model|>")

def fw_states(shard=8, docs=188):
    """[docs * 16, len(VIS), d]: the state entering each visit of VIS at FineWeb positions (cache source u is the state entering visit u)."""
    with safe_open(f"acts/fwcache/cache/shard_{shard:03d}_out.safetensors", "pt") as f:
        return f.get_slice("sources")[:docs][:, :, VIS].flatten(0, 1)

def logprobs(lens, h):
    """[len(LINES), vocab] log-probabilities of the lens's lines 43-47 for one question's states h [len(VIS), d]."""
    return lens(local, h.cuda()).float()[ROWS].log_softmax(-1)

def means(lens, H):
    """(ml, ms) for reference states H [n, len(VIS), d]: the mean log-probabilities, and the log-probabilities of the mean state."""
    ml = sum(logprobs(lens, h) for h in pbar(H, desc="mean")) / len(H)
    return ml, logprobs(lens, H.float().mean(0).bfloat16())

def top10(lp, m, lam, k):
    score = lp - lam * m
    if k: score = t.full_like(score, -t.inf).scatter(1, lp.topk(k).indices, score.gather(1, lp.topk(k).indices))
    return [[VOCAB[j] for j in row] for row in score.topk(10).indices.tolist()]

if __name__ == "__main__" and sys.argv[1] == "read":
    H = {s: states(s)[:, VIS] for s in QS}
    chat = {s: t.tensor([is_chat(q) for q in QS[s].values()]) for s in QS}
    FW = fw_states()
    for name in sys.argv[2:] or LENSES:
        lens = LENSES[name]()
        with t.inference_mode():
            M = {("fw", c): means(lens, FW) for c in (True, False)}
            for s in QS:
                for c in (True, False):
                    M[s, c] = means(lens, t.cat([H[o][chat[o] == c] for o in QS if o != s]))
            out = {arm_name(a): {} for a in [None] + ARMS}
            for s in QS:
                for i, h, c in zip(pbar(QS[s], desc=f"{name} {s}"), H[s], chat[s].tolist()):
                    lp = logprobs(lens, h)
                    out["base"][i] = [[VOCAB[j] for j in row] for row in lp.topk(10).indices.tolist()]
                    for a in ARMS:
                        ref, kind, lam, k = a
                        out[arm_name(a)][i] = top10(lp, M[("fw" if ref == "fw" else s), c][kind == "ms"], lam, k)
        json.dump(out, open(f"{OUT}/tokens_{name}.json", "w"), ensure_ascii=False)
        del lens, M
        t.cuda.empty_cache()

def subs_of(toks, qs):
    return [{"id": i, "readouts": [{"layer": v, "tokens": x} for v, x in zip(LINES, toks[i])]} for i in qs]

if __name__ == "__main__" and sys.argv[1] == "table":
    judge, unknown = TableJudge(), json.load(open(f"{OUT}/unknown.json"))["unknown"] if os.path.exists(f"{OUT}/unknown.json") else {}
    for name in sys.argv[2:] or LENSES:
        toks = json.load(open(f"{OUT}/tokens_{name}.json"))
        for arm in toks:
            unk = 0
            for s, qs in QS.items():
                subs = subs_of(toks[arm], qs)
                unk += judge.unknown(qs, subs) * len(qs)
                ThreadPoolExecutor().submit(evaluate, subs, name=f"e70_{s}_{name}_{arm}", model="luna-table", judge=judge, questions=qs, out_dir=f"{OUT}/table/{s}_{name}_{arm}").result()
            unknown[f"{name}:{arm}"] = unk / sum(map(len, QS.values()))
            print(f"{name}:{arm} judged, never judged by luna {unknown[f'{name}:{arm}']:.1%}", flush=True)
    json.dump({"unknown": unknown, "family": {i: family(s, q) for s in QS for i, q in QS[s].items()}, "gold": {i: q["intermediate"] for s in QS for i, q in QS[s].items()}}, open(f"{OUT}/unknown.json", "w"))

if __name__ == "__main__" and sys.argv[1] == "luna":
    draw = sys.argv[2]
    for spec in sys.argv[3:]:
        name, arm = spec.split(":")
        toks = json.load(open(f"{OUT}/tokens_{name}.json"))[arm]
        for s, qs in QS.items():
            qs = {i: q for i, q in qs.items() if family(s, q) in TARGET + NEXTTOK}
            card = ThreadPoolExecutor().submit(evaluate, subs_of(toks, qs), name=f"e70_luna_{s}", model="gpt-6-luna", questions=qs, out_dir=f"{OUT}/luna{draw}/{s}_{name}_{arm}").result()
            print(f"{spec} on {s}: calls {card['run']['judge_calls_made']}, cost ${card['run']['judge_cost_usd']}", flush=True)
