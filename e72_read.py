#%% E72: run the MTP head (e69_mtp.py) on the NDIF states of e72_harvest.py.
#   python e72_read.py m3     agreement with greedy continuations (FineWeb cuts, broad chat) -> runs/e72/m3.json
#   python e72_read.py m4     top 10 of slots 1-7 per question, per arm and control -> runs/e72/tokens.json {arm: {id: [7 lists of 10 tokens]}}
# Drafting mode throughout: anchor = the model's greedy next token, markov fed its own argmax (except the "forced" M3 arm).
import sys
from mechtools import *
from transformers import AutoTokenizer
from e69_mtp import load_head, draft, rms, VOCAB

S, dev = "runs/e72/states", os.environ.get("E72_DEV", "cuda")  # E72_DEV=cpu when the shared GPU is full
CUTS = [16, 33, 50, 67, 84, 101]  # as in e72_harvest.py
SETS = json.load(open("runs/e72/questions.json"))  # {set: [ids]}, written from e72_harvest.m4_questions
W = load_head(dev)
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
TOKS = tok.batch_decode([[i] for i in range(VOCAB)])
ld = lambda name: t.load(f"{S}/{name}.pt")

def run(feats, anchor, force=None, ctx_mask=None):
    """One block after the whole context feats [T, 4, d] (read position T-1). Returns (logits [7, V], drafted tokens [7])."""
    T = feats.shape[0]
    with t.no_grad():
        lg, toks, _ = draft(W, feats.to(dev), t.tensor([T], device=dev), t.tensor([anchor], device=dev), None if force is None else force[None].to(dev), None if ctx_mask is None else ctx_mask[None].to(dev))
    return lg[0], toks[0].cpu()

def agreement(rows):
    """rows: (drafted [7], greedy [n]) with greedy[0] the anchor. Per slot j: share of rows with a greedy token at j+1 whose slot-j token equals it; mean accepted prefix over rows with 8 greedy tokens."""
    hit, n = t.zeros(7), t.zeros(7)
    acc = []
    for d, g in rows:
        m = min(7, len(g) - 1)
        eq = (d[:m] == g[1:m + 1]).float()
        hit[:m] += eq; n[:m] += 1
        if m == 7: acc.append(int(eq.cumprod(0).sum()))
    return dict(agree=(hit / n).tolist(), n=n.tolist(), accepted=float(np.mean(acc)), n_accepted=len(acc))

if __name__ == "__main__" and sys.argv[1] == "m3":
    out = {}
    fw = {d: ld(f"fw{d}")["feats"] for d in range(32)}
    for arm in ("draft", "forced"):
        rows, first = [], []
        for d in range(32):
            for p in CUTS:
                g = ld(f"fw{d}_{p}")["gen"]
                f = fw[d][:p + 1]
                first.append(int(g[0]) == int((f[-1, 3].to(dev) @ W["unembed"].T)[:VOCAB].argmax()))
                rows.append((run(f, int(g[0]), g[1:7] if arm == "forced" else None)[1], g))
        out[f"fw_{arm}"] = agreement(rows) | dict(greedy_first_is_logit_lens_argmax=float(np.mean(first)))
        rows = []
        for i in [i for i in SETS["broad"] if os.path.exists(f"{S}/{i}.pt")]:
            r = ld(i)
            g = r["gen"]
            if len(g) < 2: continue
            force = t.cat([g[1:7], g.new_zeros(max(0, 7 - len(g)))])[:6] if arm == "forced" else None
            rows.append((run(r["feats"], int(g[0]), force)[1], g))
        out[f"chat_{arm}"] = agreement(rows)
        print(arm, out[f"fw_{arm}"], out[f"chat_{arm}"], flush=True)
    # E69's test (document anchor, markov fed the document's tokens) on the NDIF features of the same 32 documents and cuts, beside the stored-state version
    from safetensors.torch import load_file
    A = [load_file(f"runs/e69/jlens-final-fw160/acts_00{i}.safetensors") for i in range(2)]
    ids = t.cat([a["ids"] for a in A]); final = t.cat([a["final"] for a in A]); srcs = t.cat([a["sources"][:, [5, 23, 41]] for a in A])
    stored = t.cat([srcs, rms(final, W["norm"].cpu())[:, None].bfloat16()], 1).transpose(1, 2)
    for name, F in (("ndif", t.stack([fw[d] for d in range(32)])), ("stored", stored)):
        rows = [(run(F[d][:p + 1], int(ids[d, p + 1]), ids[d, p + 2:p + 8])[1], ids[d, p + 1:p + 9]) for d in range(32) for p in CUTS]
        out[f"fw_doc_forced_{name}"] = agreement(rows); print(name, out[f"fw_doc_forced_{name}"], flush=True)
    json.dump(out, open("runs/e72/m3.json", "w"), indent=1)

def top10(lg): return [[TOKS[j] for j in row] for row in lg.float().topk(10).indices.tolist()]

if __name__ == "__main__" and sys.argv[1] == "m4":
    QQ = {s: {i: json.loads(l) for l in open(f"data/{s}.jsonl") for i in [json.loads(l)["id"]] if i in set(SETS[s])} for s in SETS}
    Q = {i: q for qs in QQ.values() for i, q in qs.items() if sys.argv[2:] != ["partial"] or os.path.exists(f"{S}/{i}.pt")}  # partial: only what is on disk, for testing
    fam = {i: "chain-d3" if q["family"] == "chain" else "c-proc" if s == "clean" else "broad" if s == "broad" else q["family"] for s, qs in QQ.items() for i, q in qs.items() if i in Q}
    groups = {}
    for i in Q: groups.setdefault(fam[i], []).append(i)
    partner = {g[k]: g[(k + 1) % len(g)] for g in groups.values() for k in range(len(g))}  # the next question of the same family, cyclically
    mean = t.stack([ld(f"fw{d}")["feats"][4:].float() for d in range(32)]).flatten(0, 1).mean(0).bfloat16()  # [4, d] FineWeb mean of the four features
    R = {i: ld(i) for i in Q}
    out = {a: {} for a in ("full", "onepos", "minus4", "meanstates", "anchorswap", "pilot5")}
    for i in pbar(Q, desc="m4"):
        f, g = R[i]["feats"], R[i]["gen"]
        T, a = f.shape[0], int(g[0])
        pos = t.arange(T)
        out["full"][i] = top10(run(f, a)[0])
        out["onepos"][i] = top10(run(f, a, ctx_mask=pos == T - 1)[0])
        out["minus4"][i] = top10(run(f, a, ctx_mask=pos <= T - 5)[0])
        out["meanstates"][i] = top10(run(mean.expand(T, 4, -1), a)[0])
        out["anchorswap"][i] = top10(run(f, int(R[partner[i]]["gen"][0]))[0])
        ll = (f[-1, 3].to(dev) @ W["unembed"].T)[:VOCAB].float()
        top = ll.topk(5)
        w = top.values.softmax(-1)  # the anchors' probabilities, renormalized over the 5
        out["pilot5"][i] = top10(sum(wk * run(f, int(ak))[0].float().softmax(-1) for wk, ak in zip(w, top.indices.tolist())))
    out["sameKind"] = {i: out["full"][partner[i]] for i in Q}  # control (b): another question's readout, judged with this question's options
    json.dump(dict(tokens=out, family=fam, partner=partner, gen={i: R[i]["gen"].tolist() for i in Q}), open("runs/e72/tokens.json" if sys.argv[2:] != ["partial"] else "runs/e72/tokens_partial.json", "w"), ensure_ascii=False)

if __name__ == "__main__" and sys.argv[1] == "check":
    # NDIF features against the stored box states of the same 32 FineWeb documents (jlens-final-fw160 acts 000-001; the 4th stored feature is llm.norm of the stored final state)
    from safetensors.torch import load_file
    A = [load_file(f"runs/e69/jlens-final-fw160/acts_00{i}.safetensors") for i in range(2)]
    srcs, final = t.cat([a["sources"][:, [5, 23, 41]] for a in A]), t.cat([a["final"] for a in A])
    stored = t.cat([srcs, rms(final, W["norm"].cpu())[:, None].bfloat16()], 1).transpose(1, 2)  # [32, 128, 4, d]
    ndif = t.stack([ld(f"fw{d}")["feats"] for d in range(32)])
    c = t.nn.functional.cosine_similarity(ndif.float(), stored.float(), dim=-1)  # [32, 128, 4]
    out = {name: dict(median=c[..., j].median().item(), p01=c[..., j].flatten().quantile(0.01).item(), min=c[..., j].min().item()) for j, name in enumerate(["enter5", "enter23", "enter41", "norm_final"])}
    print(out); json.dump(out, open("runs/e72/check.json", "w"), indent=1)
