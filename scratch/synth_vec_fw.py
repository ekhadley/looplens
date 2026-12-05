#%% E82: what is rs-gen's fixed edit vector in the model's terms? (a) how far FineWeb states reach along it, and which positions reach furthest; (b) the tokens it raises and lowers to first order
#   (the J-lens matrix of its visit applied to it); (c) whether a difference of FineWeb mean states (by the kind of the next token) points along it.
import json, random, re
from collections import Counter
from safetensors import safe_open
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download
from mechtools import *
from utils import tok, U

t.set_grad_enabled(False)
VISITS = [37, 38, 39, 40]
w = load_file("runs/e55_box/rsg-r16.safetensors")
X, Y, z = w["X"].float(), w["Y"].float(), w["z"].float()
rows = [json.loads(l) for l in open("data/clean.jsonl")]
random.Random(0).shuffle(rows)
fams = {"multihop": [], "typo": [], "readout": []}
for r in rows:
    if r["family"] in fams and len(fams[r["family"]]) < 150: fams[r["family"]].append(r["id"])
Hc = t.stack([t.load(f"acts/local/{i}.pt")[:, -1].float() for ids in fams.values() for i in ids])  # [450, 48, d]
def delta(H, i): return H @ X[i] @ Y[i] + H.pow(2).mean(-1, keepdim=True).sqrt() * z[i]
M = t.stack([delta(Hc[:, v], i).mean(0) for i, v in enumerate(VISITS)])  # [4, d] the fixed vectors
unit = lambda x: x / x.norm(dim=-1, keepdim=True)

with safe_open("acts/fwcache/cache/shard_008_out.safetensors", "pt") as f:
    S = f.get_slice("sources")[:512][:, :, VISITS].float()  # [512 docs, 16 positions, 4 visits, d]
    ids, pos = f.get_slice("ids")[:512], f.get_slice("pos")[:512]
F = S.flatten(0, 1)  # [8192, 4, d]
nxt = t.stack([ids[d, (pos[d] + 1).clamp(max=127)] for d in range(512)]).flatten()  # the document's next token at each position
cur = t.stack([ids[d, pos[d]] for d in range(512)]).flatten()
ctx = lambda n: tok.decode(ids[n // 16, max(0, pos[n // 16, n % 16] - 14) : pos[n // 16, n % 16] + 1]) + " ⟶ " + repr(tok.decode([nxt[n]]))

#%% (a)
print("(a) projection of states on the unit edit vector: FineWeb (8,192 positions) against the edit's own length")
for i, v in enumerate(VISITS):
    p, pc = F[:, i] @ unit(M[i]), Hc[:, v] @ unit(M[i])
    print(f"visit {v}: |edit| {M[i].norm():.0f}   FineWeb projection mean {p.mean():+.1f} sd {p.std():.1f} min {p.min():+.1f} max {p.max():+.1f}   clean last-token mean {pc.mean():+.1f} sd {pc.std():.1f}   |state| FineWeb {F[:, i].norm(dim=-1).mean():.0f}")
i = 1
p = F[:, i] @ unit(M[i])
for name, order in (("largest", p.argsort(descending=True)[:12]), ("smallest", p.argsort()[:12])):
    print(f"\nvisit 38, {name} projections:")
    for n in order.tolist(): print(f"  {p[n]:+6.1f}  {ctx(n)!r}"[:230])

#%% (b)
with safe_open(hf_hub_download("eekay/looplens-jlens", "jlens-final-fw160/jlens.safetensors"), "pt") as f:
    J = t.stack([f.get_slice("J_mean")[v] for v in VISITS]).float()  # [4, d, d], final first
print("\n(b) tokens raised and lowered by J_v applied to the vector (unembedding of the change in the final state, mean over the vocabulary removed)")
Uf = U.float().cpu()
for i, v in enumerate(VISITS):
    d = J[i] @ M[i]
    lg = Uf @ d; lg = lg - lg.mean()
    mf = (J[i] @ F[:, i].mean(0))
    print(f"visit {v}: |J m| {d.norm():.0f} against |J h| for the mean FineWeb state {mf.norm():.0f};  cos(J m, J mean h) {t.cosine_similarity(d, mf, dim=0):+.2f}")
    print(f"   raised:  {[tok.decode([j]) for j in lg.topk(25).indices.tolist()]}")
    print(f"   lowered: {[tok.decode([j]) for j in (-lg).topk(25).indices.tolist()]}")

#%% (c)
piece = [tok.decode([j]) for j in nxt.tolist()]
cpiece = [tok.decode([j]) for j in cur.tolist()]
kinds = {"next token starts a word (leading space)": t.tensor([x.startswith(" ") and x.strip().isalpha() for x in piece]), "next token continues a word (no space, letters)": t.tensor([x.isalpha() for x in piece]),
         "next token is capitalised word": t.tensor([x.strip()[:1].isupper() and x.startswith(" ") for x in piece]), "next token is punctuation": t.tensor([bool(re.fullmatch(r"\s*[^\w\s]+\s*", x)) for x in piece]),
         "next token is a newline": t.tensor(["\n" in x for x in piece]), "next token is a digit": t.tensor([x.strip().isdigit() for x in piece]), "current token ends a sentence": t.tensor([x.strip() in (".", "!", "?") or "\n" in x for x in cpiece]),
         "current token is a function word": t.tensor([x.strip().lower() in ("the", "a", "an", "of", "in", "to", "is", "was", "and", "for", "on", "with", "by", "at") for x in cpiece])}
print("\n(c) cosine of (mean state of the group minus mean state of the rest) with the edit vector, per visit; and the group's mean projection minus the rest's")
for name, m in kinds.items():
    out = []
    for i, v in enumerate(VISITS):
        d = F[m, i].mean(0) - F[~m, i].mean(0)
        out.append(f"{t.cosine_similarity(d, M[i], dim=0):+.2f} ({(F[m, i] @ unit(M[i])).mean() - (F[~m, i] @ unit(M[i])).mean():+.1f})")
    print(f"  {name:48s} n={int(m.sum()):5d}  " + "  ".join(out))
# the best any linear mix of FineWeb states can do: the share of the vector inside the span of the top principal directions of the centred FineWeb states
print("\nshare of the edit vector's squared norm inside the top-k principal directions of FineWeb states at its visit (k = 16, 64, 256, 1024), and of a random direction's")
for i, v in enumerate(VISITS):
    C = F[:, i] - F[:, i].mean(0)
    Vh = t.linalg.svd(C.cuda(), full_matrices=False).Vh.cpu()
    g = unit(t.randn(2304))
    print(f"visit {v}: " + "  ".join(f"k={k}: {(Vh[:k] @ unit(M[i])).pow(2).sum():.3f} (random {(Vh[:k] @ g).pow(2).sum():.3f})" for k in (16, 64, 256, 1024)) + f"   share on the mean FineWeb state's direction {(unit(F[:, i].mean(0)) @ unit(M[i])) ** 2:.4f}")
