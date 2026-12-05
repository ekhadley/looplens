#%% E54: the route gate retrained with arithmetic in words and chat arithmetic without the model's turn, and where it sends every local family.
# States: runs/e54/v44_<set>.safetensors (the state entering visit 44 at v5's read position; e54_slice.py for gate44w-c's training sets, e54_box.py states for the rest).
#   python e54_gate.py check            retrain gate44w-c from the slices (box_sup.py gate's recipe) and compare it with runs/sup/gate44w-c.safetensors
#   python e54_gate.py train            the new gates -> runs/e54/gate_<name>.safetensors
#   python e54_gate.py route            per set and family: how many go to the sum route under each gate, and the margin of each question -> runs/e54/route.json
#   python e54_gate.py lens <gate> <tau> <hub folder> <entry dir>   <hub folder>/lens.safetensors in eekay/looplens-sup (private; local copy runs/e54/<hub folder>/): v5-rsa2's file with
#                                   gate.W, gate.c replaced (tau is subtracted from c[arith2], a margin threshold); <entry dir>: submission_v5_rsa2 with WEIGHTS pointing at it.
#                                   Checks that the stored (fp16) gate makes the same choice as the fp32 one on every state in EVAL.
import shutil
import sys

import torch as t
from huggingface_hub import hf_hub_download, HfApi
from safetensors import safe_open
from safetensors.torch import save_file, load_file

from mechtools import *

STAGE = sys.argv[1]
OLD_SETS = ["train", "aritht", "aritht2", "v2a", "v2b", "v2c", "v2h", "e31tr"]
EVAL = {"shift": "data/shift.jsonl", "clean": "data/clean.jsonl", "broad": "data/broad.jsonl", "cand": "data/cand.jsonl", "cand2": "data/cand2.jsonl", "e22_hop": "data/e22_hop.jsonl", "e22_hops": "data/e22_hops.jsonl",
        **{s: f"data/{s}.jsonl" for s in ["arith2", "arith2b", "arith2t", "arith2s", "arith2r", "arith2x", "arith2h"]}, "A": "runs/e44_sets/A.jsonl", "B": "runs/e44_sets/B.jsonl", "C": "runs/e44_sets/C.jsonl", "D": "runs/e44_sets/D.jsonl", "e54tr": "data/e54tr.jsonl", "e54tr2": "data/e54tr2.jsonl", "e54_price": "data/e54_price.jsonl"}
GATES = ["old", "g2", "g2o", "g3", "g3o", "g4"]
SUM = 1  # index of arith2 among the sorted group names

def states(s):
    with safe_open(f"runs/e54/v44_{s}.safetensors", "pt") as f:
        return f.get_tensor("x").float(), json.loads(f.metadata()["ids"])

def group_of(q):  # box_sup.py gate's labels
    return q["group"] if "group" in q else {"multihop": "hop", "typo": "typo"}.get(q["family"]) or ("arith" if q["groups"]["kind"] == "arith" else "proc" if q["groups"]["kind"][:3] in ("day", "mon") else "know")

def rms(x): return x * x.pow(2).mean(-1, keepdim=True).rsqrt()

def train(sets, relabel=lambda q, g: g, seed=0):
    """box_sup.py gate with cfg visit 44, pos content, epochs 3, lr 1e-3: returns W, c, names, held-out accuracy and confusion"""
    t.manual_seed(seed)
    X, y, held = [], [], []
    for s in sets:
        rows = {q["id"]: q for q in map(json.loads, open(EVAL.get(s, f"data/{s}.jsonl")))}
        x, ids = states(s)
        labels = [relabel(rows[i], group_of(rows[i])) for i in ids]  # None: the row is left out
        keep = [k for k, g in enumerate(labels) if g is not None]
        X.append(x[keep])
        y += [labels[k] for k in keep]
        held += [rows[ids[k]]["split"] == "sel" for k in keep]
    names = sorted(set(y))
    assert names.index("arith2") == SUM, names
    X, y, held = rms(t.cat(X)).cuda(), t.tensor([names.index(g) for g in y], device="cuda"), t.tensor(held, device="cuda")
    W, c = t.zeros(len(names), X.shape[1], device="cuda", requires_grad=True), t.zeros(len(names), device="cuda", requires_grad=True)
    opt = t.optim.Adam([W, c], lr=1e-3)
    tr = (~held).nonzero()[:, 0]
    weight = (1 / t.bincount(y[tr], minlength=len(names)).float()).clamp(max=1e-3) * 1e3
    for epoch in range(3):
        for idx in tr[t.randperm(len(tr), device="cuda")].split(256):
            loss = t.nn.functional.cross_entropy(X[idx] @ W.T + c, y[idx], weight=weight)
            opt.zero_grad(); loss.backward(); opt.step()
    pred = (X[held] @ W.T + c).argmax(-1)
    conf = t.zeros(len(names), len(names), dtype=t.long, device="cuda").index_put_((y[held], pred), t.ones_like(pred), accumulate=True)
    return W.detach().cpu(), c.detach().cpu(), names, (pred == y[held]).float().mean().item(), conf.tolist()

def load_gate(name):
    path = "runs/sup/gate44w-c.safetensors" if name == "old" else f"runs/e54/gate_{name}.safetensors"
    with safe_open(path, "pt") as f:
        return f.get_tensor("W").float(), f.get_tensor("c").float(), json.loads(f.metadata()["groups"])

def margin(gate, x):
    """logit of arith2 minus the largest other logit: the gate sends the question to the sum route when this is above 0"""
    W, c, names = gate
    z = rms(x) @ W.T + c
    return z[:, SUM] - t.cat([z[:, :SUM], z[:, SUM + 1:]], 1).max(1).values

if STAGE == "check":
    W, c, names, acc, conf = train(OLD_SETS)
    print(f"{cyan}retrained gate44w-c: held-out accuracy {acc:.4f} (box run 0.9581){endc}\n{names}\n{conf}")
    old = load_gate("old")
    for s in ["clean", "arith2s", "shift", "e22_hops"]:
        x, _ = states(s)
        a, b = margin(old, x) > 0, margin((W, c, names), x) > 0
        print(f"{s}: old fires {a.sum().item()}, retrained {b.sum().item()}, agree {(a == b).float().mean():.4f}")

if STAGE == "train":
    neg_other = lambda q, g: "other" if q.get("family") == "e54-neg" else g
    no_one = lambda q, g: None if q.get("family") == "e54-neg" and q["group"] == "arith" else neg_other(q, g)  # one-step arithmetic left out: the sum route reads it (E54 pricing)
    for name, sets, relabel in [("g2", OLD_SETS + ["e54tr"], lambda q, g: g), ("g2o", OLD_SETS + ["e54tr"], neg_other), ("g3", OLD_SETS + ["e54tr2"], lambda q, g: g), ("g3o", OLD_SETS + ["e54tr2"], neg_other), ("g4", OLD_SETS + ["e54tr2"], no_one)]:
        W, c, names, acc, conf = train(sets, relabel)
        save_file({"W": W.contiguous(), "c": c.contiguous()}, f"runs/e54/gate_{name}.safetensors", metadata={"groups": json.dumps(names), "cfg": json.dumps({"visit": 44, "sets": ",".join(sets), "pos": "content", "epochs": 3, "lr": 1e-3, "seed": 0, "other": name == "g2o"})})
        print(f"{green}{name}: held-out accuracy {acc:.4f}{endc}\n{names}\n{conf}", flush=True)

if STAGE == "route":
    gates = {g: load_gate(g) for g in GATES}
    out = {}
    for s, path in EVAL.items():
        rows = {q["id"]: q for q in map(json.loads, open(path))}
        x, ids = states(s)
        m = {g: margin(gate, x).tolist() for g, gate in gates.items()}
        for k, i in enumerate(ids):
            q = rows[i]
            fam = q["family"] if not s.startswith("e54tr") else f"{q['family']}:{q['src']}:{q['form']}:{q['split']}"
            out[f"{s}/{i}"] = {"id": i, "set": s, "family": fam, "kind": q["groups"]["kind"] if "groups" in q else q["kind"], **{g: m[g][k] for g in gates}}
    json.dump(out, open("runs/e54/route.json", "w"))
    x, _ = states("anchor")  # 3,000 random FineWeb positions (eekay/looplens-acts sup2/anchor_states, visit 44)
    json.dump({g: margin(gate, x).tolist() for g, gate in gates.items()}, open("runs/e54/anchor_margins.json", "w"))
    by = defaultdict(list)
    for r in out.values(): by[r["set"], r["family"]].append(r)
    print(f"{'set':10} {'family':34} {'n':>5}  " + "  ".join(f"{g:>6}" for g in gates))
    for (s, fam), rs in by.items():
        print(f"{s:10} {fam:34} {len(rs):5}  " + "  ".join(f"{sum(r[g] > 0 for r in rs):6}" for g in gates))

if STAGE == "lens":
    gate, tau = sys.argv[2], float(sys.argv[3])
    W, c, names = load_gate(gate)
    c = c.clone()
    c[SUM] -= tau
    path = hf_hub_download("eekay/looplens-sup", "v5-rsa2/lens.safetensors")
    with safe_open(path, "pt") as f:
        meta, w = f.metadata(), {k: f.get_tensor(k) for k in f.keys()}
    assert w["gate.W"].shape[1] == W.shape[1] and names.index("arith2") == SUM, (w["gate.W"].shape, W.shape)  # main.py sends a prompt to the sum route when the argmax is index 1
    w["gate.W"], w["gate.c"] = W.to(w["gate.W"].dtype).contiguous(), c.to(w["gate.c"].dtype).contiguous()
    hub, entry = sys.argv[4], sys.argv[5]
    os.makedirs(f"runs/e54/{hub}", exist_ok=True)
    save_file(w, f"runs/e54/{hub}/lens.safetensors", metadata=(meta or {}) | {"gate": gate, "gate_tau": str(tau), "gate_groups": json.dumps(names)})
    stored = (w["gate.W"].float(), w["gate.c"].float(), names)
    for s_ in EVAL:
        x, _ = states(s_)
        assert ((margin(stored, x) > 0) == (margin((W, c, names), x) > 0)).all(), f"{s_}: the fp16 gate decides differently"
    HfApi().upload_file(path_or_fileobj=f"runs/e54/{hub}/lens.safetensors", path_in_repo=f"{hub}/lens.safetensors", repo_id="eekay/looplens-sup", repo_type="model")
    shutil.copytree("looped-lens-challenge/submission_v5_rsa2", entry, ignore=shutil.ignore_patterns("__pycache__"))
    src = open(f"{entry}/main.py").read()
    assert src.count('"v5-rsa2/lens.safetensors"') == 1
    open(f"{entry}/main.py", "w").write(src.replace('"v5-rsa2/lens.safetensors"', f'"{hub}/lens.safetensors"'))
    print(f"{green}eekay/looplens-sup {hub}/lens.safetensors: v5-rsa2 with gate {gate} (tau {tau}, gate dtype {w['gate.W'].dtype}); entry {entry}{endc}")
