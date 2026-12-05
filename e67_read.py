#%% E67: a matching-pursuit readout on the unembedding (W5's U1). For each question, at the entry's read position (the appended <|content_text|> for a chat prompt, else the last token),
# at visits 43-47, with the logit lens (x = norm(h)) and the J-lens jlens-final-fw160.mean (x = norm(J h)): the plain top 10 by logit, and 10 tokens picked by non-negative orthogonal
# matching pursuit over the unembedding rows of the line's top 500 tokens, in the order picked. Arms: center (x minus its mean over every question read here, per visit and lens, chat and
# plain prompts apart), guard (the first 3 slots are the top 3 by logit), unit (rows scaled to unit norm for the pick; the fit always uses raw rows).
#   python e67_read.py   -> runs/e67/read.pt = {"<set>|<id>": {"<lens>": {"<arm>": int32 [5, 10] token ids}}}, arm "base" or "p<center><guard><unit>" such as "p031"
import sys

from huggingface_hub import hf_hub_download
from safetensors import safe_open
from scipy.linalg import solve_triangular
from scipy.optimize import nnls

from mechtools import *

from utils import U, norm, data

VISITS = [43, 44, 45, 46, 47]
FAMS = {"clean": ("readout", "multihop"), "broad": ("broad",), "cand": ("mmh", "chain", "assoc"), "cand2": ("rba",), "shift": ("sh-3hop",), "arith2": ("arith2-eq",)}
ACTS = {"cand2": "acts/e45", "shift": "acts/e57_shift"}
ARMS = [f"p{c}{g}{u}" for c in (0, 1) for g in (0, 3) for u in (0, 1)]
os.makedirs("runs/e67", exist_ok=True)
t.set_grad_enabled(False)

def is_chat(q):
    return q["model_input"].endswith("<|message_model|>")

def load_states():
    """{"<set>|<id>": (question, [5, d] bf16 at the read position)}."""
    out = {}
    for s, fams in FAMS.items():
        qs = {i: q for i, q in data.read_questions(f"data/{s}.jsonl").items() if q["family"] in fams}
        if s in ACTS:
            out |= {f"{s}|{i}": (q, t.load(f"{ACTS[s]}/{i}.pt", mmap=True)[VISITS, -1].clone()) for i, q in qs.items()}
        else:
            with safe_open(f"runs/sup/{s}_states.safetensors", "pt") as f:
                ids, H = json.loads(f.metadata()["ids"]), f.get_slice("cstates")
                out |= {f"{s}|{i}": (qs[i], H[k][VISITS]) for k, i in enumerate(ids) if i in qs}
    return out

with safe_open(hf_hub_download("eekay/looplens-jlens", "jlens-final-fw160/jlens.safetensors"), "pt") as f:
    J = t.stack([f.get_slice("J_mean")[u] for u in VISITS]).cuda().float()  # [5, d, d]

def read_space(h, lens):
    """The vector the unembedding reads, float32 [5, d]: norm(h) or norm(J h), with the bf16 casts the lenses use."""
    h = h.cuda()
    y = h if lens == "logit" else t.einsum("vij,vj->vi", J, h.float()).to(t.bfloat16)
    return norm(y).float()

def nnls_gram(G, b, S):
    """Non-negative c minimizing ||x - D_S^T c||^2, from G = D D^T and b = D x."""
    L = np.linalg.cholesky(G[np.ix_(S, S)] + 1e-6 * np.trace(G[np.ix_(S, S)]) / len(S) * np.eye(len(S)))
    return nnls(L.T, solve_triangular(L, b[S], lower=True))[0]

def pursue(G, b, guard, unit, k=10):
    """Indices into the 500 (sorted by logit) in the order picked. When no row has a positive correlation with the residual, the rest are filled in logit order."""
    S, scale = list(range(guard)), np.sqrt(np.diag(G)) if unit else 1.0
    while len(S) < k:
        corr = b - G[:, S] @ nnls_gram(G, b, S) if S else b.copy()
        score = corr / scale
        score[S] = -np.inf
        j = int(score.argmax())
        if score[j] <= 0: break
        S.append(j)
    return S + [j for j in range(500) if j not in S][:k - len(S)], len(S)

if __name__ == "__main__":
    ST = load_states()
    print({s: sum(k.startswith(s + "|") for k in ST) for s in FAMS})
    X = {lens: {key: read_space(h, lens).cpu() for key, (q, h) in pbar(ST.items(), desc=lens)} for lens in ("logit", "jmean")}
    MU = {(lens, c): t.stack([x for key, x in X[lens].items() if is_chat(ST[key][0]) == c]).mean(0) for lens in X for c in (True, False)}
    out, filled = defaultdict(dict), Counter()
    for lens in X:
        for key, x in pbar(X[lens].items(), desc=f"pursue {lens}"):
            xg = x.cuda()
            top = (xg.bfloat16() @ U.T).float().topk(500).indices  # [5, 500], the same scores the lens gives
            D = U[top].float()  # [5, 500, d]
            G = t.bmm(D, D.transpose(1, 2)).double().cpu().numpy()
            b = {0: t.einsum("vkd,vd->vk", D, xg).double().cpu().numpy(), 1: t.einsum("vkd,vd->vk", D, xg - MU[lens, is_chat(ST[key][0])].cuda()).double().cpu().numpy()}
            top = top.cpu()
            arms = {"base": top[:, :10].int()}
            for arm in ARMS:
                c, g, u = int(arm[1]), int(arm[2]), int(arm[3])
                picks = [pursue(G[v], b[c][v], g, u) for v in range(len(VISITS))]
                arms[arm] = t.stack([top[v, p] for v, (p, n) in enumerate(picks)]).int()
                filled[lens, arm] += sum(n < 10 for p, n in picks)
            out[key][lens] = arms
    t.save(dict(out), "runs/e67/read.pt")
    print(f"{len(out)} questions written; lines where pursuit stopped before 10 picks (filled in logit order): {dict(filled)}")
