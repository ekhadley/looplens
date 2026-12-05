#%% E75 Part 3, Tav side: tuned lenses whose target is the model's own final state after 2 passes (tuned-p2end-fw18000) or 1 pass (tuned-p1end-fw18000), from the box's sums.
#   python e75_tuned.py    ridge solves for each source, the held-out FineWeb checks -> runs/e75/tuned_heldout.json, the maps -> runs/e75/tuned_maps.safetensors,
#                          and the top 10 of every lens on the test sets' states -> runs/e75/tuned_<set>.json
# Sources: the state leaving 29 (pass 2's finished core block-3 sum, llm.layers[17]'s output on its 2nd call), leaving 23, both concatenated; for 1 pass, leaving 17 and leaving 11.
# Readout: unembed(norm(h W + c)), as the model's own output is unembed(norm(final)). Ridge lam = alpha * mean eigenvalue of the source covariance; alpha chosen on held-out documents.
import torch as t
from safetensors.torch import load_file, save_file
from safetensors import safe_open

from mechtools import *

from utils import local, logit_lens, tok

D = 2304
sums = {p: load_file(f"runs/e75/sums_p{p}.safetensors") for p in (2, 1)}
n_of = {p: int(safe_open(f"runs/e75/sums_p{p}.safetensors", "pt").metadata()["n"]) for p in (2, 1)}
held = load_file("runs/e75/heldout.safetensors")
SOURCES = {"p2end.s29": (2, slice(0, D)), "p2end.s23": (2, slice(D, 2 * D)), "p2end.s29+23": (2, slice(0, 2 * D)), "p1end.s17": (1, slice(0, D)), "p1end.s17+11": (1, slice(0, 2 * D))}

def solve(p, sl, alpha):
    S, n = sums[p], n_of[p]
    mx, my = S["sum_x"][sl] / n, S["sum_y"] / n
    C = S["xtx"][sl, sl] / n - t.outer(mx, mx)
    Cxy = S["xty"][sl] / n - t.outer(mx, my)
    lam = alpha * C.diagonal().mean()
    W = t.linalg.solve(C + lam * t.eye(C.shape[0], dtype=C.dtype), Cxy)  # on the CPU: Tav's GPU is shared
    return W.float(), (my - mx @ W).float()

def top(h, k=10):
    """Top k token ids of unembed(norm(h)) for h [n, d], in chunks."""
    return t.cat([logit_lens(local, h[i:i + 64].cuda().bfloat16()).float().topk(k).indices.cpu() for i in range(0, len(h), 64)])

#%% held-out FineWeb: variance explained, and agreement of the top 10 with the model's own output at that pass count
out, maps = {}, {}
ref = {p: top(held[f"y_p{p}"]) for p in (2, 1)}
for name, (p, sl) in SOURCES.items():
    x, y = held[f"x_p{p}"][:, sl].float(), held[f"y_p{p}"].float()
    res = {}
    for alpha in [1e-4, 1e-3, 1e-2, 1e-1]:
        W, c = solve(p, sl, alpha)
        pred = x @ W + c
        r2 = 1 - ((pred - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()
        tp = top(pred)
        res[alpha] = {"r2": round(float(r2), 3), "top1": round(float((tp[:, 0] == ref[p][:, 0]).float().mean()), 3), "top10_overlap": round(float(np.mean([len(set(a) & set(b)) for a, b in zip(tp.tolist(), ref[p].tolist())])), 2)}
    best = max(res, key=lambda a: res[a]["top1"])
    W, c = solve(p, sl, best)
    maps[f"{name}.W"], maps[f"{name}.c"] = W.cpu().contiguous(), c.cpu().contiguous()
    out[name] = {"alpha": best, "by_alpha": res, "n_fit": n_of[p], "n_heldout": len(x)}
    print(f"{cyan}{name}: alpha {best}: {res[best]}{endc}", flush=True)
for name, p in {"logit.s29": 2, "logit.s17": 1}.items():  # the plain logit lens on the source state, against the same pass count's output
    tp = top(held[f"x_p{p}"][:, :D].float())
    out[name] = {"top1": round(float((tp[:, 0] == ref[p][:, 0]).float().mean()), 3), "top10_overlap": round(float(np.mean([len(set(a) & set(b)) for a, b in zip(tp.tolist(), ref[p].tolist())])), 2)}
    print(f"{cyan}{name}: {out[name]}{endc}")
json.dump(out, open("runs/e75/tuned_heldout.json", "w"), indent=1)
save_file(maps, "runs/e75/tuned_maps.safetensors", metadata={"sources": json.dumps({k: v[0] for k, v in SOURCES.items()}), "readout": "unembed(norm(h W + c))"})

#%% the test sets: top 10 of each lens at the entry's position (states leaving 11, 17, 23, 29 from e75_box.py states)
IDX = {"s11": 0, "s17": 1, "s23": 2, "s29": 3}
for s in ["e62_chain", "arith2", "clean", "cand", "shift", "cand2", "broad", "e66_wrongbridge"]:
    with safe_open(f"runs/e75/states_{s}.safetensors", "pt") as f:
        ids, X = json.loads(f.metadata()["ids"]), f.get_tensor("states").float()
    lenses = {"t29": X[:, IDX["s29"]] @ maps["p2end.s29.W"] + maps["p2end.s29.c"], "t29_23": t.cat([X[:, IDX["s29"]], X[:, IDX["s23"]]], -1) @ maps["p2end.s29+23.W"] + maps["p2end.s29+23.c"],
              "t17": X[:, IDX["s17"]] @ maps["p1end.s17.W"] + maps["p1end.s17.c"], "ll29": X[:, IDX["s29"]]}
    tops = {k: top(v).tolist() for k, v in lenses.items()}
    json.dump({i: {k: [tok.decode([j]) for j in tops[k][n]] for k in lenses} for n, i in enumerate(ids)}, open(f"runs/e75/tuned_{s}.json", "w"), ensure_ascii=False)
    print(f"{green}{s}: {len(ids)} rows{endc}", flush=True)
