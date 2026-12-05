#%% E77: a LoRA activation reconstructor (AR), on a box with the model's weights. From ~/looplens on the box:
#   python e77_box.py ids                  FineWeb documents 0 to 61,439 (128 tokens each) to runs/e77/ids.pt; documents 19,456 to 20,479 (cache shard 19) are held out
#   python e77_box.py train <hours> <rows> train for <hours> of wall clock at <rows> spans per step; adapters and heads to runs/e77/ar.safetensors, held-out numbers to runs/e77/log.jsonl
#   python e77_box.py dict                 heads for EXTRA visits on the trained AR, then every vocabulary token alone through it: runs/e77/dict_lora.safetensors, rows [visits, 200058, d] fp16
# Target: the active block entering visit v at document position p, RMS-normed, from the frozen model on the 128-token document. The AR is the same weights with LoRA adapters
# on the attention projections (q, k, v, o) of all 24 stored layers, run on the span p+1..p+L alone (L uniform in 1 to 32, one L per step), read at the span's last token
# at the state entering the same visit, RMS-normed and whitened, then a linear head per visit from whitened state to whitened prediction (identity at the start).
# Loss: 1 - cosine in E65's whitened space (runs/e77/whiten.safetensors, from e77_whiten.py). Predictions are returned unwhitened, as RMS-normed states.
# The adapters are trained for VISITS. The dict stage adds a linear head at each of EXTRA, fit by least squares on the trained AR's state with the adapters fixed, so that the dictionary
# covers E74's lineups (43-46, and 40-42, 47). The state entering visit v is the output of the (v-1)-th layer call in run order (no visit here is 18 or 30).
import sys
import time
import math
import random

import torch as t
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from mechtools import *

from box_utils import MODEL_ID, load_model, fineweb_ids

STAGE = sys.argv[1]
OUT = "runs/e77"
VISITS = [36, 44, 46]
EXTRA = [40, 41, 42, 43, 45, 47]
ALL = sorted(VISITS + EXTRA)
N_FIT = 300  # steps of pairs for the EXTRA heads
RANK, LORA_SCALE = 32, 2.0
DOCS, MAXL, PMIN, N_DOCS = 4, 32, 16, 61440  # documents per step; span length 1 to MAXL; the target position p is at least PMIN
HELD = list(range(19456, 20480))
LR, HEAD_LR, WARM, CLIP = 5e-4, 1e-3, 100, 1.0
EVAL_EVERY, EVAL_LS, EVAL_N = 150, [1, 2, 4, 8, 16, 32], 256
VOCAB = 200058
rms = lambda h: h.float() * h.float().pow(2).mean(-1, keepdim=True).rsqrt()

if STAGE == "ids":
    t.save(fineweb_ids(AutoTokenizer.from_pretrained(MODEL_ID), 0, N_DOCS), f"{OUT}/ids.pt")
    sys.exit()

class LoRA(nn.Module):
    on = True
    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(t.randn(RANK, base.in_features, device="cuda") / base.in_features ** 0.5)
        self.B = nn.Parameter(t.zeros(base.out_features, RANK, device="cuda"))
    def forward(self, x):
        y = self.base(x)
        if not LoRA.on: return y
        return y + (LORA_SCALE * (x.float() @ self.A.T @ self.B.T)).to(y.dtype)

model, llm, tok = load_model()
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})  # per layer; without it 1,280 span tokens take 38 GB of activations
model.train()  # checkpointing runs only in training mode, which changes nothing else here (attention dropout is 0)
loras = []
for layer in llm.layers:
    for name in ["q_proj", "k_proj", "v_proj", "o_proj"]:
        proj = getattr(layer.self_attn, name)
        proj.linear = LoRA(proj.linear)
        loras.append(proj.linear)
d = llm.config.hidden_size
H = nn.Parameter(t.eye(d, device="cuda").repeat(len(VISITS), 1, 1))
Hb = nn.Parameter(t.zeros(len(VISITS), d, device="cuda"))
with safe_open(f"{OUT}/whiten.safetensors", "pt") as f:
    assert json.loads(f.metadata()["visits"]) == ALL
    MU, W = dict(zip(ALL, f.get_tensor("mu").cuda())), dict(zip(ALL, f.get_tensor("W").cuda()))
WINV = {v: t.linalg.inv(W[v]) for v in ALL}
caught = []
for layer in llm.layers: layer.register_forward_hook(lambda m, a, o: caught.append(o))
print(f"{cyan}weights on the GPU: {t.cuda.memory_allocated() / 1e9:.1f} GB, LoRA params {sum(m.A.numel() + m.B.numel() for m in loras) / 1e6:.1f}M{endc}", flush=True)

def states(ids, vs=VISITS):
    """The active block entering each visit of vs, [len(vs)] of [batch, seq, d], for ids [batch, seq]."""
    caught.clear()
    llm(inputs_embeds=llm.embed_tokens(ids), use_cache=False)
    assert len(caught) == 48, len(caught)
    out = [caught[v - 1] for v in vs]
    caught.clear()
    return out

def whiten(x, v): return (x - MU[v]) @ W[v]
def unwhiten(z, v): return z @ WINV[v] + MU[v]
def head(h, i): return unwhiten(whiten(rms(h), VISITS[i]) @ H[i] + Hb[i], VISITS[i])

def predict(span):
    """The AR's predicted RMS-normed state before each span, [len(VISITS)] of [batch, d], for spans [batch, L]."""
    return [head(s[:, -1], i) for i, s in enumerate(states(span))]

def metrics(y, x, v):
    """Held-out numbers for predictions y and RMS-normed targets x [n, d] at visit v. FVE uses one scale for the whole set, fit on it."""
    out = {"cos_unc": F.cosine_similarity(y, x).mean().item()}
    for name, a, b in [("raw", y - MU[v], x - MU[v]), ("wh", whiten(y, v), whiten(x, v))]:
        s = (a * b).sum() / (a * a).sum()
        out[f"cos_{name}"] = F.cosine_similarity(a, b).mean().item()
        out[f"fve_{name}"] = 1 - ((b - s * a).pow(2).sum() / b.pow(2).sum()).item()
        out[f"s_{name}"] = s.item()
    return out

ids = t.load(f"{OUT}/ids.pt")
train_docs = t.tensor(sorted(set(range(N_DOCS)) - set(HELD)))
g = t.Generator().manual_seed(0)
eval_docs = ids[HELD[:EVAL_N]].cuda()
eval_p = {L: (t.randint(0, 128 - L - PMIN, (EVAL_N,), generator=g) + PMIN).cuda() for L in EVAL_LS}
with t.no_grad():
    LoRA.on = False
    eval_states = dict(zip(ALL, [t.cat(c) for c in zip(*[states(eval_docs[j:j + 32], ALL) for j in range(0, EVAL_N, 32)])]))  # visit -> [EVAL_N, 128, d]
    LoRA.on = True
rows = t.arange(EVAL_N, device="cuda")

def evaluate(pred_fn=predict, vs=VISITS):
    res = {}
    with t.no_grad():
        for L in EVAL_LS:
            p = eval_p[L]
            span = eval_docs[rows[:, None], p[:, None] + 1 + t.arange(L, device="cuda")]
            preds = [t.cat(c) for c in zip(*[pred_fn(span[j:j + 128]) for j in range(0, EVAL_N, 128)])]
            res[L] = {v: metrics(preds[k], rms(eval_states[v][rows, p]), v) for k, v in enumerate(vs)}
    return res

def show(res, step, tokens, vs=VISITS):
    print(f"{purple}step {step}, {tokens / 1e6:.2f}M span tokens. whitened cos / whitened FVE / centered raw cos, by L, visit {vs}{endc}", flush=True)
    for L, r in res.items(): print(f"{cyan}  L={L:2d}  " + "   ".join(f"{r[v]['cos_wh']:.3f} {r[v]['fve_wh']:.3f} {r[v]['cos_raw']:.3f}" for v in vs) + endc, flush=True)

if STAGE == "train":
    hours, n_rows = float(sys.argv[2]), int(sys.argv[3])
    opt = t.optim.AdamW([{"params": [p for m in loras for p in (m.A, m.B)], "lr": LR}, {"params": [H, Hb], "lr": HEAD_LR}], weight_decay=0.0)
    log = open(f"{OUT}/log.jsonl", "a")
    res = evaluate()
    show(res, 0, 0)
    log.write(json.dumps({"step": 0, "tokens": 0, "time": 0, "eval": res}) + "\n")
    t0, step, tokens, run_loss = time.time(), 0, 0, []
    while (el := time.time() - t0) < hours * 3600:
        mult = min(1, (step + 1) / WARM) * 0.5 * (1 + math.cos(math.pi * el / (hours * 3600)))
        for grp, base in zip(opt.param_groups, [LR, HEAD_LR]): grp["lr"] = base * mult
        L = random.randint(1, MAXL)
        doc_ids = ids[train_docs[t.randint(0, len(train_docs), (DOCS,))]].cuda()
        p = t.stack([t.randperm(128 - L - PMIN)[:n_rows // DOCS] + PMIN for _ in range(DOCS)]).cuda()  # [DOCS, n_rows / DOCS], p + L <= 127
        with t.no_grad():
            LoRA.on = False
            tgt = [rms(s[t.arange(DOCS, device="cuda")[:, None], p].flatten(0, 1)) for s in states(doc_ids)]
            LoRA.on = True
        span = doc_ids[t.arange(DOCS, device="cuda")[:, None, None], p[:, :, None] + 1 + t.arange(L, device="cuda")].flatten(0, 1)  # [n_rows, L]
        pred = predict(span)
        losses = t.stack([1 - F.cosine_similarity(whiten(pred[i], v), whiten(tgt[i], v)).mean() for i, v in enumerate(VISITS)])
        losses.sum().backward()
        t.nn.utils.clip_grad_norm_([p for m in loras for p in (m.A, m.B)] + [H, Hb], CLIP)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step, tokens = step + 1, tokens + n_rows * L
        run_loss.append(losses.tolist())
        if step <= 5 or step % 50 == 0:
            print(f"{gray}step {step}  L {L}  loss {[round(x, 3) for x in t.tensor(run_loss).mean(0).tolist()]}  {tokens / 1e6:.2f}M tokens  {tokens / (time.time() - t0):.0f} tok/s  lr x{mult:.2f}  peak {t.cuda.max_memory_allocated() / 1e9:.1f} GB{endc}", flush=True)
            run_loss = []
        if step % EVAL_EVERY == 0:
            res = evaluate()
            show(res, step, tokens)
            log.write(json.dumps({"step": step, "tokens": tokens, "time": time.time() - t0, "eval": res}) + "\n")
            log.flush()
            save_file({"H": H.detach(), "Hb": Hb.detach(), **{f"l{j}.A": m.A.detach() for j, m in enumerate(loras)}, **{f"l{j}.B": m.B.detach() for j, m in enumerate(loras)}}, f"{OUT}/ar.safetensors",
                      metadata={"visits": json.dumps(VISITS), "rank": str(RANK), "scale": str(LORA_SCALE), "step": str(step), "tokens": str(tokens)})
    res = evaluate()
    show(res, step, tokens)
    log.write(json.dumps({"step": step, "tokens": tokens, "time": time.time() - t0, "eval": res, "final": True}) + "\n")
    save_file({"H": H.detach(), "Hb": Hb.detach(), **{f"l{j}.A": m.A.detach() for j, m in enumerate(loras)}, **{f"l{j}.B": m.B.detach() for j, m in enumerate(loras)}}, f"{OUT}/ar.safetensors",
              metadata={"visits": json.dumps(VISITS), "rank": str(RANK), "scale": str(LORA_SCALE), "step": str(step), "tokens": str(tokens)})

if STAGE == "dict":
    sd = load_file(f"{OUT}/ar.safetensors")
    with t.no_grad():
        H.copy_(sd["H"]), Hb.copy_(sd["Hb"])
        for j, m in enumerate(loras): m.A.copy_(sd[f"l{j}.A"]), m.B.copy_(sd[f"l{j}.B"])
    # EXTRA heads: least squares from the AR's whitened RMS-normed state (and a constant) to the whitened target, pairs drawn as in training: a whitened-MSE fit,
    # not the cosine loss of the trained heads.
    XtX, XtY = t.zeros(len(EXTRA), d + 1, d + 1, dtype=t.float64, device="cuda"), t.zeros(len(EXTRA), d + 1, d, dtype=t.float64, device="cuda")
    with t.no_grad():
        for step in range(N_FIT):
            L = random.randint(1, MAXL)
            doc_ids = ids[train_docs[t.randint(0, len(train_docs), (DOCS,))]].cuda()
            p = t.stack([t.randperm(128 - L - PMIN)[:64] + PMIN for _ in range(DOCS)]).cuda()
            LoRA.on = False
            tgt = [whiten(rms(s[t.arange(DOCS, device="cuda")[:, None], p].flatten(0, 1)), v) for s, v in zip(states(doc_ids, EXTRA), EXTRA)]
            LoRA.on = True
            span = doc_ids[t.arange(DOCS, device="cuda")[:, None, None], p[:, :, None] + 1 + t.arange(L, device="cuda")].flatten(0, 1)
            for j, (s, v) in enumerate(zip(states(span, EXTRA), EXTRA)):
                X = t.cat([whiten(rms(s[:, -1]), v), t.ones(len(s), 1, device="cuda")], 1).double()
                XtX[j] += X.T @ X
                XtY[j] += X.T @ tgt[j].double()
        sol = t.linalg.solve(XtX + 1e-4 * XtX.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * t.eye(d + 1, device="cuda", dtype=t.float64), XtY).float()
    HA = t.stack([H[VISITS.index(v)] if v in VISITS else sol[EXTRA.index(v), :d] for v in ALL]).detach()
    HbA = t.stack([Hb[VISITS.index(v)] if v in VISITS else sol[EXTRA.index(v), d] for v in ALL]).detach()
    predict_all = lambda span: [unwhiten(whiten(rms(s[:, -1]), v) @ HA[k] + HbA[k], v) for k, (s, v) in enumerate(zip(states(span, ALL), ALL))]
    res = evaluate(predict_all, ALL)
    show(res, f"loaded, EXTRA heads fit on {N_FIT * 256} pairs", 0, ALL)
    with open(f"{OUT}/log.jsonl", "a") as log: log.write(json.dumps({"stage": "dict", "visits": ALL, "eval": res}) + "\n")
    save_file({"H": HA, "Hb": HbA}, f"{OUT}/heads_all.safetensors", metadata={"visits": json.dumps(ALL)})
    HfApi().upload_file(path_or_fileobj=f"{OUT}/heads_all.safetensors", path_in_repo="ar-lora-e77/heads_all.safetensors", repo_id="eekay/looplens-sup")
    scale = [res[1][v]["s_raw"] for v in ALL]  # the one-token rows are put on the targets' scale about the mean (the loss leaves the scale free)
    out = t.zeros(len(ALL), VOCAB, d, dtype=t.float16)
    with t.no_grad():
        for c in range(0, VOCAB, 2048):
            pred = predict_all(t.arange(c, min(c + 2048, VOCAB), device="cuda")[:, None])
            for k, v in enumerate(ALL): out[k, c:c + 2048] = (MU[v] + scale[k] * (pred[k] - MU[v])).half().cpu()
    save_file({"rows": out}, f"{OUT}/dict_lora.safetensors", metadata={"visits": json.dumps(ALL), "scale": json.dumps(scale)})
    print(f"{green}dictionary saved: {tuple(out.shape)}{endc}", flush=True)
