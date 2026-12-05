#%% E33: what a restart edit changes in the model's output. E26's rs-plain reader edits the last token's state entering one of visits 37-41 and reads the model's final logits.
# Here the final log-probs with the edit are compared with those of the same prompt unedited, on 100 local plain two-hop questions (data/e22_hop.jsonl, seeded sample).
# One forward pass per question on 11 copies of the prompt: row 0 unedited; row k (1-5) the full edit at visit 36 + k; row 5 + k the edit's constant part only, h + rms(h) z.
#   python e33_diff.py ndif [N]  the NDIF run; writes runs/e33/diff<N>.pt
#   python e33_diff.py analyze   what rises and what falls, per visit
import sys

import nnsight
from nnsight import CONFIG, TransformersModel
from safetensors.torch import load_file

from mechtools import *

from utils import TableJudge
from lens_eval import scoring

STAGE = sys.argv[1]
VISITS = [37, 38, 39, 40, 41]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 100  # a smaller N for a smoke test
PER_REQUEST, K = 25, 50  # questions, questions per NDIF session, tokens kept at each end of each diff
OUT = f"runs/e33/diff{N}.pt"
qs = [json.loads(l) for l in open("data/e22_hop.jsonl")]
qs = [qs[i] for i in sorted(random.Random(0).sample(range(len(qs)), N))]

CONFIG.set_default_api_key(os.environ["NDIF_KEY"])
model = TransformersModel("thinkingmachines/Inkling-2-Mini", task="image-text-to-text")
tok = model.tokenizer
llm = model.model.language_model

def address(v):
    return (v, 0) if v < 6 else (6 + (v - 6) % 12, (v - 6) // 12) if v < 42 else (v - 24, 0)

def forms(s):
    """First token of each surface form of a word: as is, capitalized, each with and without a leading space."""
    return sorted({tok(x, add_special_tokens=False)["input_ids"][0] for w in {s, s.capitalize()} for x in (w, " " + w)})

#%% python e33_diff.py ndif
if STAGE == "ndif":
    W = load_file("runs/restart_hub/restart-e26/rs-plain.safetensors")  # X [5, d, 16], Y [5, 16, d], z [5, d], one slice per visit in VISITS
    rows = 1 + 2 * len(VISITS)
    got = []
    for start in range(0, N, PER_REQUEST):
        batch = qs[start : start + PER_REQUEST]
        watch = [t.tensor(sorted({i for o in q["options"] + [q["answer"]] for i in forms(o)})) for q in batch]  # ids whose log-probs come back in full
        with model.session(remote=True):
            res = []
            for q, ids_w in zip(batch, watch):
                ids = tok(q["model_input"], add_special_tokens=False, return_tensors="pt")["input_ids"].repeat(rows, 1)
                with model.trace({"input_ids": ids, "attention_mask": t.ones_like(ids)}) as tracer:
                    for j, v in enumerate(VISITS):  # the state entering v is the output of visit v - 1; visits 36-40 are layers 12-16 on pass 3, in forward order
                        layer, p = address(v - 1)
                        for _ in tracer.iter[p]:
                            o = llm.layers[layer].output
                            x = o[[1 + j, 1 + len(VISITS) + j], -1].float()  # [2, d]: the full-edit row and the z-only row
                            X, Y, z = (W[k][j].to(x.device).float() for k in ("X", "Y", "z"))
                            s = x.pow(2).mean(-1, keepdim=True).sqrt()
                            o[1 + j, -1] = (x[0] + s[0] * ((x[0] / s[0]) @ X @ Y + z)).to(o.dtype)
                            o[1 + len(VISITS) + j, -1] = (x[1] + s[1] * z).to(o.dtype)
                    lp = model.output.logits[:, -1].float().log_softmax(-1)  # [rows, vocab]
                    d = lp[1:] - lp[:1]  # log-prob diff: dominated by tail tokens that start near -40
                    pd = lp[1:].exp() - lp[:1].exp()  # probability diff: what gains or loses mass at the head
                    top, up, down, pup, pdown = lp.topk(K), d.topk(K), (-d).topk(K), pd.topk(K), (-pd).topk(K)
                    res.append({"top": top.indices.cpu(), "top_val": top.values.cpu(), "up": up.indices.cpu(), "up_val": up.values.cpu(), "down": down.indices.cpu(), "down_val": (-down.values).cpu(),
                                "pup": pup.indices.cpu(), "pup_val": pup.values.cpu(), "pdown": pdown.indices.cpu(), "pdown_val": (-pdown.values).cpu(), "watch": lp[:, ids_w.to(lp.device)].cpu()})
            nnsight.save(res)
        for q, ids_w, r in zip(batch, watch, res):
            got.append({"id": q["id"], "watch_ids": ids_w, **{k: v.clone() for k, v in r.items()}})
        print(f"{cyan}read {len(got)} of {N}{endc}", flush=True)
    os.makedirs("runs/e33", exist_ok=True)
    t.save(got, OUT)
    print(f"{green}saved {OUT}{endc}", flush=True)

#%% python e33_diff.py analyze
if STAGE == "analyze":
    R = {r["id"]: r for r in t.load(OUT)}
    qs = [q for q in qs if q["id"] in R]
    judge = TableJudge()
    dec = lambda i: tok.decode([int(i)])
    def kind(x, q):
        """What a token is, for one question: gold (names the bridge), option (names a distractor), answer (a form of the final answer), or other."""
        if judge.names(x, q["intermediate"]): return "gold"
        if any(judge.names(x, o) for o in q["options"] if o != q["intermediate"]): return "option"
        if scoring._norm(x) and scoring._norm(x) == scoring._norm(q["answer"]): return "answer"
        return "other"
    def watched(r, q, word):
        """Log-probs per row of the most likely form of a word: [rows]."""
        cols = [r["watch_ids"].tolist().index(i) for i in forms(word)]
        return r["watch"][:, cols].max(-1).values
    print(f"{len(qs)} questions; the unedited output names the gold in its top 10 on {np.mean([any(kind(dec(i), q) == 'gold' for i in R[q['id']]['top'][0, :10]) for q in qs]):.2f}")
    common = {}  # per row: tokens among the top 10 probability risers of at least 20% of questions, the part of the push that does not depend on the question
    for row, name in [(1 + j, f"full {v}") for j, v in enumerate(VISITS)] + [(6 + j, f"z-only {v}") for j, v in enumerate(VISITS)]:
        g = [R[q["id"]] for q in qs]
        gold_top10 = np.mean([any(kind(dec(i), q) == "gold" for i in r["top"][row, :10]) for r, q in zip(g, qs)])
        d_gold = np.mean([float(watched(r, q, q["intermediate"])[row] - watched(r, q, q["intermediate"])[0]) for r, q in zip(g, qs)])
        d_ans = np.mean([float(watched(r, q, q["answer"])[row] - watched(r, q, q["answer"])[0]) for r, q in zip(g, qs)])
        d_opt = np.mean([np.mean([float(watched(r, q, o)[row] - watched(r, q, o)[0]) for o in q["options"] if o != q["intermediate"]]) for r, q in zip(g, qs)])
        top1_kept = np.mean([int(r["top"][0, 0]) in r["top"][row].tolist() for r in g])  # the unedited top token is still in the edited top 50
        mass = np.mean([float(r["pup_val"][row - 1].sum()) for r in g])  # probability gained by the 50 largest risers
        rise = Counter(kind(dec(i), q) for r, q in zip(g, qs) for i in r["pup"][row - 1, :10])
        fall = Counter(kind(dec(i), q) for r, q in zip(g, qs) for i in r["pdown"][row - 1, :10])
        space_up = np.mean([dec(i).startswith(" ") for r in g for i in r["pup"][row - 1, :10]])
        space_down = np.mean([dec(i).startswith(" ") for r in g for i in r["pdown"][row - 1, :10]])
        space_lup = np.mean([dec(i).startswith(" ") for r in g for i in r["up"][row - 1, :10]])
        space_ldown = np.mean([dec(i).startswith(" ") for r in g for i in r["down"][row - 1, :10]])
        shared = Counter(int(i) for r in g for i in r["pup"][row - 1, :10])
        common[name] = [(dec(i), n) for i, n in shared.most_common() if n >= 0.2 * len(g)]
        n10 = 10 * len(g)
        print(f"{cyan}{name}{endc}: gold in top 10 {gold_top10:.2f}; mean d log-prob gold {d_gold:+.1f}, answer {d_ans:+.1f}, distractors {d_opt:+.1f}; unedited top token kept in top 50 {top1_kept:.2f}; mass moved {mass:.2f}")
        print(f"   top 10 p-risers: " + ", ".join(f"{k} {rise[k] / n10:.2f}" for k in ["gold", "option", "answer", "other"]) + f"; p-fallers: " + ", ".join(f"{k} {fall[k] / n10:.2f}" for k in ["gold", "option", "answer", "other"]))
        print(f"   leading space: p-risers {space_up:.2f}, p-fallers {space_down:.2f}; log-prob risers {space_lup:.2f}, log-prob fallers {space_ldown:.2f}; shared risers {common[name][:8]}")
    for q in qs[:8]:
        r = R[q["id"]]
        print(f"\n{yellow}{q['id']}{endc}: {q['model_input'][-90:]!r}  gold {q['intermediate']!r}, answer {q['answer']!r}")
        print(f"   unedited top: {[dec(i) for i in r['top'][0, :8]]}")
        print(f"   full 38 top:  {[dec(i) for i in r['top'][2, :8]]}")
        print(f"   p-risers:  {[(dec(i), round(float(x), 2)) for i, x in zip(r['pup'][1, :8], r['pup_val'][1, :8])]}")
        print(f"   p-fallers: {[(dec(i), round(float(x), 2)) for i, x in zip(r['pdown'][1, :8], r['pdown_val'][1, :8])]}")
