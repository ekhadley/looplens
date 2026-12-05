#%% Check e69_mtp.py against FineWeb: at each context length n, with the document's token at n as the anchor, the share of blocks whose slot-j top token is the document's token at n+j (k = j+1 tokens after the last context position)
from mechtools import *
import sys
from safetensors.torch import load_file
from e69_mtp import load_head, features, draft, rms, OPTS, VOCAB

dev = "cuda"
W = load_head(dev)
A = [load_file(f"runs/e69/jlens-final-fw160/acts_00{i}.safetensors") for i in range(2)]
srcs, final, ids = (t.cat([a[k] for a in A]) for k in ("sources", "final", "ids"))  # [32, 145, 128, d], [32, 128, d], [32, 128]
print(srcs.shape, srcs.dtype, final.shape, ids.shape)
N, T = ids.shape
NS = t.arange(1, T - 7)  # context lengths whose block's slots all land inside the document

#%% sanity: source 0 is the trunk's normed embedding, and the logit lens on llm.norm(final) gives k=1
emb = rms(W["embed"][ids[:2]].to(dev), W["embed_norm"])
print("cos(normed embed, source 0):", t.nn.functional.cosine_similarity(emb, srcs[:2, 0].to(dev).float(), dim=-1).mean().item())
ll = t.cat([(rms(final[d].to(dev), W["norm"]).bfloat16() @ W["unembed"].T)[:, :VOCAB].argmax(-1).cpu()[None] for d in range(N)])
k1 = (ll[:, NS - 1] == ids[:, NS]).float().mean().item()
uni = t.bincount(ids.flatten(), minlength=VOCAB).argmax()
print(f"logit lens k=1: {k1:.3f}   unigram (most frequent token in these 32 documents, {uni.item()}): {(ids[:, NS] == uni).float().mean():.3f}")

#%% one arm: share of top-1 hits per slot
def arm(opts=OPTS, forced=True, one_pos=False, anchor="doc", chunk=40):
    hits, base_hits = t.zeros(7), t.zeros(7)
    for d in range(N):
        f = features(W, srcs[d].to(dev), final[d].to(dev), opts)
        for c in range(0, len(NS), chunk):
            ns = NS[c:c + chunk].to(dev)
            sh = opts["block_shift"]
            tgt = ids[d].to(dev)[ns[:, None] + sh + t.arange(1, 8, device=dev)]  # [B, 7] the tokens at n+1 .. n+7 (shifted with the block)
            anc = ids[d].to(dev)[ns + sh] if anchor == "doc" else ll[d].to(dev)[ns - 1]
            force = tgt[:, :6] if forced else None
            mask = (t.arange(T, device=dev)[None] == ns[:, None] - 1) if one_pos else None
            with t.no_grad(): _, toks, base = draft(W, f, ns, anc, force, mask, opts)
            hits += (toks == tgt).float().sum(0).cpu(); base_hits += (base.argmax(-1) == tgt).float().sum(0).cpu()
    n = N * len(NS)
    return (hits / n).tolist(), (base_hits / n).tolist()

arms = {
    "as in vLLM, markov fed the true previous token": dict(),
    "as in vLLM, markov fed its own argmax": dict(forced=False),
    "context = last position only": dict(one_pos=True),
    "features leaving visits 5, 23, 41 (sources 6, 24, 42)": dict(opts=OPTS | dict(feats=(6, 24, 42))),
    "4th feature llm.final_input output, not normed": dict(opts=OPTS | dict(final_normed=False)),
    "gptj rope": dict(opts=OPTS | dict(rope="gptj")),
}
if len(sys.argv) > 1: arms = {
    "anchor = the trunk's greedy token at n (logit lens on position n-1)": dict(anchor="greedy"),
    "block one position earlier: anchor = token at n-1, context < n": dict(opts=OPTS | dict(block_shift=-1)),
}
rows = {}
for name, kw in arms.items():
    rows[name] = arm(**kw); print(f"{name:55s}", " ".join(f"{x:.3f}" for x in rows[name][0]), "| base:", " ".join(f"{x:.3f}" for x in rows[name][1]), flush=True)
t.save(dict(rows=rows, k1=k1), f"runs/e69/validate{len(sys.argv) - 1}.pt")
