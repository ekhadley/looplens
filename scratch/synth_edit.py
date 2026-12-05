#%% What direction is rs-gen's restart edit? delta = h X Y + rms(h) z at the last token, states entering visits 37-40 (acts/local).
import json, random, torch as t
from safetensors.torch import load_file

t.set_grad_enabled(False)
w = load_file("runs/e55_box/rsg-r16.safetensors")
X, Y, z = w["X"].float(), w["Y"].float(), w["z"].float()  # [5 visits 37-41, ...]
rows = [json.loads(l) for l in open("data/clean.jsonl")]
random.Random(0).shuffle(rows)
fams = {"multihop": [], "typo": [], "readout": []}
for r in rows:
    if r["family"] in fams and len(fams[r["family"]]) < 150: fams[r["family"]].append(r["id"])

last, generic = {f: [] for f in fams}, []  # last-token states [48, 2304]; a random earlier token per prompt
for f, ids in fams.items():
    for i in ids:
        a = t.load(f"acts/local/{i}.pt").float()
        last[f].append(a[:, -1])
        generic.append(a[:, random.Random(i).randrange(a.shape[1] - 1)])
last = {f: t.stack(v) for f, v in last.items()}  # [N, 48, 2304]
generic = t.stack(generic)
allH = t.cat(list(last.values()))

def unit(x): return x / x.norm(dim=-1, keepdim=True)
def cos(a, b): return t.cosine_similarity(a, b, dim=-1)
def delta(H, i): return H @ X[i] @ Y[i] + H.pow(2).mean(-1, keepdim=True).sqrt() * z[i]
def pair_cos(D): u = unit(D); n = len(u); return ((u.sum(0).norm() ** 2 - n) / (n * (n - 1))).item()

print("singular values of X Y at visit 38 (top 8):", [round(s, 2) for s in t.linalg.svdvals(X[1] @ Y[1])[:8].tolist()])
for i, v in enumerate(range(37, 41)):
    H, G, H2 = allH[:, v], generic[:, v], allH[:, v - 12]
    D, Dxy, Dz = delta(H, i), H @ X[i] @ Y[i], H.pow(2).mean(-1, keepdim=True).sqrt() * z[i]
    mD, mH, mG = D.mean(0), H.mean(0), G.mean(0)
    c = H @ X[i]  # what the edit reads: 16 numbers per prompt
    print(f"\nvisit {v}  (n={len(H)})")
    print(f"  |delta|/|h| {(D.norm(dim=-1) / H.norm(dim=-1)).mean():.2f}   |hXY|/|h| {(Dxy.norm(dim=-1) / H.norm(dim=-1)).mean():.2f}   |rms z|/|h| {(Dz.norm(dim=-1) / H.norm(dim=-1)).mean():.2f}")
    print(f"  mean pairwise cosine: delta {pair_cos(D):.3f}   hXY part {pair_cos(Dxy):.3f}   h itself {pair_cos(H):.3f}   generic-token h {pair_cos(G):.3f}")
    print(f"  share of delta's squared norm in its mean: {(mD.norm() ** 2 / D.pow(2).sum(-1).mean()):.3f}   same for hX (16 read coefficients): {(c.mean(0).norm() ** 2 / c.pow(2).sum(-1).mean()):.3f}")
    print(f"  cos(delta, h) {cos(D, H).mean():.3f}   cos(mean delta, mean h) {cos(mD, mH):.3f}   cos(mean delta, generic-token mean) {cos(mD, mG):.3f}")
    print(f"  projection of delta on mean-h direction, as a share of h's own: {((D @ unit(mH)) / (H @ unit(mH))).mean():.2f}")
    print(f"  cos(mean delta, pass-2 same-layer mean minus pass-3 mean) {cos(mD, H2.mean(0) - mH):.3f}   cos(h+delta, pass-2 mean) {cos(H + D, H2.mean(0)).mean():.3f} against cos(h, pass-2 mean) {cos(H, H2.mean(0)).mean():.3f}")
    print(f"  coordinate 2027 share of squared norm: h {(H[:, 2027] ** 2 / H.pow(2).sum(-1)).mean():.3f}   pass-2 h {(H2[:, 2027] ** 2 / H2.pow(2).sum(-1)).mean():.3f}   delta {(D[:, 2027] ** 2 / D.pow(2).sum(-1)).mean():.3f}")
    ms = {f: delta(x[:, v], i).mean(0) for f, x in last.items()}
    print(f"  cos of mean delta across families: hop/typo {cos(ms['multihop'], ms['typo']):.3f}   hop/chat readout {cos(ms['multihop'], ms['readout']):.3f}   delta on generic tokens vs last tokens {cos(delta(G, i).mean(0), mD):.3f}")

#%% Which shared component does the edit read? The share of the mean read coefficients (mean h @ X) that coordinate 2027 alone supplies, and the edit with only that coordinate as input.
for i, v in enumerate(range(37, 41)):
    H = allH[:, v]; mH = H.mean(0); c = mH @ X[i]; c27 = mH[2027] * X[i][2027]
    H27 = t.zeros_like(H); H27[:, 2027] = H[:, 2027]
    D, D27, Dm = delta(H, i), H27 @ X[i] @ Y[i], (mH @ X[i] @ Y[i]).expand_as(H)
    order = (mH[:, None] * X[i]).norm(dim=-1).argsort(descending=True)[:5].tolist()
    print(f"visit {v}: cos(c from coord 2027, c) {cos(c27, c):.3f}  norm ratio {c27.norm() / c.norm():.2f}   cos(delta from coord 2027 only, delta) {cos(D27, D).mean():.3f}   cos(delta from mean h, delta) {cos(Dm, D).mean():.3f}   |delta - mean-h delta|/|delta| {((D - Dm).norm(dim=-1) / D.norm(dim=-1)).mean():.2f}   top read coords {order}")

#%% The edit's size against the finished block-3 sum (the state entering 42), and whether the four visits' edits point the same way.
mds = [delta(allH[:, v], i).mean(0) for i, v in enumerate(range(37, 41))]
print("size:", "  ".join(f"v{v}: |h| {allH[:, v].norm(dim=-1).mean():.0f} |delta| {delta(allH[:, v], i).norm(dim=-1).mean():.0f}" for i, v in enumerate(range(37, 41))), f"  |h entering 42| {allH[:, 42].norm(dim=-1).mean():.0f}  |h entering 36| {allH[:, 36].norm(dim=-1).mean():.0f}")
print("cos between visits' mean edits:", [[round(cos(a, b).item(), 2) for b in mds] for a in mds])
print("cos(mean edit, mean state entering 42):", [round(cos(m, allH[:, 42].mean(0)).item(), 3) for m in mds], "  cos(mean edit, mean state entering 36):", [round(cos(m, allH[:, 36].mean(0)).item(), 3) for m in mds])
