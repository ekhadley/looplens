#%% E73 follow-ups, the GPU side: every arm's matrices applied to stored states, as top-10 token ids. Runs on a box with any 24 GB card and no model, and does not import utils.py.
#   python e73_reads.py sites    every arm at all 145 sources (block states, attention inputs, MoE inputs), clean and arith2's `{e} = ` render -> runs/e73/sites_tokens.pt
#   python e73_reads.py grid     clean's 49 block states, each read with every arm's 49 block-state matrices (E9's grid) -> runs/e73/grid_tokens.pt
#   python e73_reads.py gram     per source: inner products between the arms' 16-prompt half fits (J_mean and J_last), and the arms' mapped clean states against each other -> runs/e73/gram.pt
# Needs weights/unembed.safetensors, runs/e24/{clean,arith2}_sites.safetensors, weights/e73/ and weights/jlens-final-fw160/{sums_000,sums_001,jlens}.safetensors (hf download eekay/looplens-jlens).
# Arms are e73_score.py's, plus plain-p3-160, jlens-final-fw160's 160-prompt matrices. A source is box_utils.run_visits's index: 0 the embedding, 1 + v the active block leaving visit v, 49 + v the attention input at visit v, 97 + v the MoE input at visit v.
import sys

from safetensors import safe_open
from safetensors.torch import load_file

from mechtools import *

OUT = "runs/e73"
ARMS = {"plain-p3": ("weights/jlens-final-fw160", [0, 1]), "nxgorh-p3": ("weights/e73/nxgorh-p3-fw0-32", [0, 1]), "plain-p1": ("weights/e73/plain-p1-fw0-64", [0, 1, 2, 3]), "plain-p2": ("weights/e73/plain-p2-fw0-32", [0, 1]), "nxgorh-p2": ("weights/e73/nxgorh-p2-fw0-48", [0, 1, 2])}
FULL = [*ARMS, "plain-p3-160"]

def sources(arm):
    """The sources the arm has a matrix for (a fit with fewer than 3 passes has only the visits that ran)."""
    if arm in ("logit", "plain-p3-160"): return list(range(145))
    with safe_open(f"{ARMS[arm][0]}/sums_000.safetensors", "pt") as f: return f.get_tensor("idx").tolist() if "idx" in f.keys() else list(range(145))

def J(arm, s, chunks=None, key="J_mean"):
    """[d, d] fp32 on the GPU: the arm's mean Jacobian at source s over these chunks of 16 prompts (default: all of the arm's)."""
    if arm == "plain-p3-160":
        with safe_open("weights/jlens-final-fw160/jlens.safetensors", "pt") as f: return f.get_slice(key)[s].float().cuda()
    folder, every = ARMS[arm]
    total, n = 0, 0
    for c in chunks or every:
        with safe_open(f"{folder}/sums_{c:03d}.safetensors", "pt") as f:
            row = f.get_tensor("idx").tolist().index(s) if "idx" in f.keys() else s
            total, n = total + f.get_slice(key)[row], n + (f.get_tensor("count")[row].item() if "count" in f.keys() else 16)
    return (total / n).cuda()

def states():
    """(ids, [n, 145, d] bf16): clean's 1,318 questions, then arith2's 402 in the `{e} = ` render, at the entry's position."""
    ids, H = [], []
    for s in ("clean", "arith2"):
        with safe_open(f"runs/e24/{s}_sites.safetensors", "pt") as f:
            every = json.loads(f.metadata()["ids"])
            assert json.loads(f.metadata()["srcs"]) == list(range(145))
            keep = [k for k, i in enumerate(every) if s == "clean" or i.startswith("arith2-eq")]
            ids, H = ids + [every[k] for k in keep], H + [f.get_tensor("cstates")[keep]]
    return ids, t.cat(H)

def top10(M, H):
    """[n, 10] int32 token ids of unembed(norm(M h)), on the GPU; with M None the logit lens. The steps and dtypes are utils.norm's."""
    def read(h):
        x = (h.float() if M is None else h.float() @ M.T).bfloat16().float()
        return ((G * (x * t.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6))).bfloat16() @ U.T).topk(10).indices.int()
    return t.cat([read(H[k:k + 2048].cuda()) for k in range(0, len(H), 2048)])

W = load_file("weights/unembed.safetensors", device="cuda")
U, G = W["model.llm.unembed.weight"][:200058], W["model.llm.norm.weight"].float()
ids, H = states()
SRC = {arm: sources(arm) for arm in [*FULL, "logit"]}
n_clean = sum(not i.startswith("arith2") for i in ids)

if sys.argv[1] == "sites":
    out = {"ids": ids, "tokens": {}}
    with t.inference_mode():
        for arm in SRC:
            out["tokens"][arm] = t.full((len(ids), 145, 10), -1, dtype=t.int32)  # -1 where the arm has no matrix
            for s in pbar(SRC[arm], desc=arm): out["tokens"][arm][:, s] = top10(None if arm == "logit" else J(arm, s), H[:, s]).cpu()
    t.save(out, f"{OUT}/sites_tokens.pt")

if sys.argv[1] == "grid":
    mats = [("logit", 0)] + [(arm, s) for arm in FULL for s in SRC[arm] if s < 49]
    flat = H[:n_clean, :49].transpose(0, 1).reshape(-1, 2304)  # state-major: [49 * n, d]
    T = t.empty((len(mats), 49, n_clean, 10), dtype=t.int32)
    with t.inference_mode():
        for k, (arm, s) in enumerate(pbar(mats)): T[k] = top10(None if arm == "logit" else J(arm, s), flat).view(49, n_clean, 10).cpu()
    t.save({"ids": ids[:n_clean], "mats": mats, "tokens": T}, f"{OUT}/grid_tokens.pt")

if sys.argv[1] == "gram":
    halves = [(arm, key, c) for arm in ARMS for key in ("J_mean", "J_last") for c in (0, 1)]  # the fits on prompts 0-15 and on 16-31, which are the same prompts in every arm
    names = [*FULL, "logit"]
    gram, func, gain = t.full((145, len(halves), len(halves)), t.nan), t.full((145, len(names), len(names)), t.nan), t.full((145, len(names)), t.nan)
    with t.inference_mode():
        for s in pbar(range(145)):
            have = [k for k, (arm, _, _) in enumerate(halves) if s in SRC[arm]]
            X = t.stack([J(arm, s, [c], key).flatten() for arm, key, c in (halves[k] for k in have)])
            have = t.tensor(have)
            gram[s, have[:, None], have] = (X @ X.T).cpu()  # Frobenius inner products
            h = H[:n_clean, s].cuda().float()
            have = [k for k, arm in enumerate(names) if s in SRC[arm]]
            Y = t.stack([h if names[k] == "logit" else h @ J(names[k], s).T for k in have])  # [arms, n, d]: each arm's estimate of the final state
            have = t.tensor(have)
            gain[s, have] = Y.norm(dim=-1).mean(1).cpu()
            Y = Y / Y.norm(dim=-1, keepdim=True)
            func[s, have[:, None], have] = (t.einsum("anx,bnx->ab", Y, Y) / n_clean).cpu()  # mean cosine between two arms' mapped states
    t.save({"halves": halves, "names": names, "gram": gram, "func": func, "gain": gain}, f"{OUT}/gram.pt")
