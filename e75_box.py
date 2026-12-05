import sys

import torch as t
from safetensors.torch import save_file

from mechtools import *

from box_utils import load_model, fineweb_ids, SEQ_LEN, SKIP_FIRST

# E75, box side. From the repo root on a box:
#   python e75_box.py patch <name> ...   the normal 3-pass forward with the coda's input at the read position replaced by pass p's finished blocks (p = 2, 1; "rp2", "rp1"):
#                                        the active block leaving visit 12p + 5 (layer 17's p-th call) and pass p's block-2 sum (layer 12's input on its p-th call) as the last completed block.
#                                        Top 10 with log-probabilities at the entry's position -> runs/e75/patch_<name>.json. The first batch is also patched at every position ("ap2"),
#                                        which has to equal E66's 2-pass forward.
#   python e75_box.py states <name> ...  the states leaving visits 11, 17, 23, 29 (layers 11 and 17, calls 1 and 2) at the entry's position -> runs/e75/states_<name>.safetensors
#   python e75_box.py sums               least-squares sums over FineWeb: [leaving 29, leaving 23] -> the 2-pass final state, and [leaving 17, leaving 11] -> the 1-pass final state,
#                                        from 2-pass and 1-pass forwards -> runs/e75/sums_p2.safetensors, sums_p1.safetensors; held-out documents -> runs/e75/heldout.safetensors
# Positions: chat prompts that stop at <|message_model|> get <|content_text|> appended (the entry's position); plain text is read at the last token.

STAGE = sys.argv[1]
OUT = "runs/e75"
os.makedirs(OUT, exist_ok=True)
CT = "<|content_text|>"
model, llm, tok = load_model()
cfg = llm.config
FIT_DOCS, HELD_DOCS, FIRST_DOC, BATCH = int(os.environ.get("E75_DOCS", 18000)), 64, 21000, 16  # documents from 21,000 on: past harvest_acts.py's cache (160 to 20,639) and box_sup's anchor

def ids_of(q):
    return tok(q["model_input"] + CT * q["model_input"].endswith("<|message_model|>"), add_special_tokens=False)["input_ids"]

def top10(logits):
    lp = logits.float().log_softmax(-1)
    v, i = lp.topk(10)
    return [[tok.decode([j]), round(x, 3)] for j, x in zip(i.tolist(), v.tolist())]

def by_length(items, key, max_tokens=12000):
    groups = defaultdict(list)
    for x in items: groups[len(key(x))].append(x)
    return [g[i:i + max(1, max_tokens // n)] for n, g in groups.items() for i in range(0, len(g), max(1, max_tokens // n))]

def capture_hooks(store):
    """Hooks that keep layer 12's input and layer 11's and 17's outputs on every call: store[(layer, call)] = [b, seq, d]."""
    calls = Counter()
    def keep(L, h):
        calls[L] += 1
        store[(L, calls[L])] = h
    return [llm.layers[12].register_forward_pre_hook(lambda m, a, kw: keep(12, a[0]), with_kwargs=True),
            llm.layers[11].register_forward_hook(lambda m, a, o: keep(11, o)), llm.layers[17].register_forward_hook(lambda m, a, o: keep(17, o))]

def forward_patched(ids, p, where):
    """Logits at the last position [b, vocab] of the 3-pass forward with the coda's input replaced by pass p's at the positions `where` ("last" or "all"); p = 3 is no patch."""
    store = {}
    hooks = capture_hooks(store)
    sl = slice(None) if where == "all" else slice(-1, None)
    def patch(m, a, kw, L):
        """The forward keeps its own block list, so every reader of it is patched: layer 18 gets [embedding, prelude, block-2 sum] and the active block; layers 19-23 and
        llm.final_input get [embedding, prelude, block-2 sum, block-3 sum] (block 3's sum is the active block that entered layer 18)."""
        if p == 3: return None
        bs = a[0 if L == 24 else 1].clone()
        assert bs.shape[-2] == (3 if L == 18 else 4), (L, bs.shape)
        bs[:, sl, 2] = store[(12, p)][:, sl]
        if L == 18:
            h = a[0].clone()
            h[:, sl] = store[(17, p)][:, sl]
            return (h, bs, *a[2:]), kw
        bs[:, sl, 3] = store[(17, p)][:, sl]
        return ((a[0], bs, *a[2:]) if L < 24 else (bs, *a[1:])), kw
    hooks += [llm.layers[L].register_forward_pre_hook(lambda m, a, kw, L=L: patch(m, a, kw, L), with_kwargs=True) for L in range(18, 24)]
    hooks.append(llm.final_input.register_forward_pre_hook(lambda m, a, kw: patch(m, a, kw, 24), with_kwargs=True))
    with t.no_grad():
        logits = model(input_ids=ids.cuda(), use_cache=False, logits_to_keep=1).logits[:, -1]
    for h in hooks: h.remove()
    return logits

if STAGE == "patch":
    checked = False
    for name in sys.argv[2:]:
        rows = [json.loads(l) for l in open(f"data/{name}.jsonl")]
        res = {}
        for part in pbar(by_length(rows, ids_of), desc=name):
            ids = t.tensor([ids_of(q) for q in part])
            out = {k: forward_patched(ids, p, "last") for k, p in [("rp2", 2), ("rp1", 1), ("p3", 3)]}
            if not checked:  # every position patched with pass 2's blocks has to equal the 2-pass forward
                cfg.loop_num_passes = 2
                with t.no_grad(): two = model(input_ids=ids.cuda(), use_cache=False, logits_to_keep=1).logits[:, -1]
                cfg.loop_num_passes = 3
                ap2 = forward_patched(ids, 2, "all")
                print(f"{cyan}check: all-position patch against the 2-pass forward, max |logit diff| {float((ap2 - two).abs().max()):.4f}, top-1 agrees {(ap2.argmax(-1) == two.argmax(-1)).float().mean():.2f}; "
                      f"read-position patch top-1 equals the 2-pass top-1 on {(out['rp2'].argmax(-1) == two.argmax(-1)).float().mean():.2f}{endc}", flush=True)
                checked = True
            for b, q in enumerate(part): res[q["id"]] = {k: top10(v[b]) for k, v in out.items()}
        json.dump(res, open(f"{OUT}/patch_{name}.json", "w"), ensure_ascii=False)
        print(f"{green}{name}: {len(res)} rows -> {OUT}/patch_{name}.json{endc}", flush=True)

if STAGE == "states":
    for name in sys.argv[2:]:
        rows = [json.loads(l) for l in open(f"data/{name}.jsonl")]
        S, order = [], []
        for part in pbar(by_length(rows, ids_of), desc=name):
            store = {}
            hooks = capture_hooks(store)
            with t.no_grad(): llm(input_ids=t.tensor([ids_of(q) for q in part]).cuda(), use_cache=False)
            for h in hooks: h.remove()
            S.append(t.stack([store[k][:, -1] for k in [(11, 1), (17, 1), (11, 2), (17, 2)]], 1).cpu())  # leaving 11, 17, 23, 29
            order += [q["id"] for q in part]
        save_file({"states": t.cat(S).to(t.bfloat16).contiguous()}, f"{OUT}/states_{name}.safetensors", metadata={"ids": json.dumps(order), "visits": "11,17,23,29 (leaving)"})
        print(f"{green}{name}: {len(order)} rows -> {OUT}/states_{name}.safetensors{endc}", flush=True)

if STAGE == "sums":
    ids = fineweb_ids(tok, FIRST_DOC, FIT_DOCS + HELD_DOCS)
    print(f"{gray}{len(ids)} documents tokenized{endc}", flush=True)
    d = cfg.hidden_size
    held = {}
    for p, src in [(2, [(17, 2), (11, 2)]), (1, [(17, 1), (11, 1)])]:  # sources: [leaving 29, leaving 23] for 2 passes, [leaving 17, leaving 11] for 1 pass
        cfg.loop_num_passes = p
        xtx, xty = t.zeros(2 * d, 2 * d, dtype=t.float64, device="cuda"), t.zeros(2 * d, d, dtype=t.float64, device="cuda")
        yty, sum_x, sum_y, n = t.zeros(d, d, dtype=t.float64, device="cuda"), t.zeros(2 * d, dtype=t.float64, device="cuda"), t.zeros(d, dtype=t.float64, device="cuda"), 0
        for b in pbar(range(0, FIT_DOCS + HELD_DOCS, BATCH), desc=f"sums, {p} passes"):
            store, final = {}, []
            hooks = capture_hooks(store) + [llm.final_input.register_forward_hook(lambda m, a, o: final.append(o[0]))]
            with t.no_grad(): llm(input_ids=ids[b:b + BATCH].cuda(), use_cache=False)
            for h in hooks: h.remove()
            x = t.cat([store[k] for k in src], -1)[:, SKIP_FIRST:].float().reshape(-1, 2 * d)
            y = final[0][:, SKIP_FIRST:].float().reshape(-1, d)
            if b >= FIT_DOCS:  # held out: keep the states and the final state
                held.setdefault(f"x_p{p}", []).append(x.to(t.bfloat16).cpu())
                held.setdefault(f"y_p{p}", []).append(y.to(t.bfloat16).cpu())
                continue
            xtx += (x.T @ x).double()
            xty += (x.T @ y).double()
            yty += (y.T @ y).double()
            sum_x += x.sum(0).double()
            sum_y += y.sum(0).double()
            n += len(x)
        cfg.loop_num_passes = 3
        save_file({"xtx": xtx.cpu(), "xty": xty.cpu(), "yty": yty.cpu(), "sum_x": sum_x.cpu(), "sum_y": sum_y.cpu()}, f"{OUT}/sums_p{p}.safetensors", metadata={"n": str(n), "sources": "29,23" if p == 2 else "17,11"})
        print(f"{green}sums over {n} positions, {p} passes -> {OUT}/sums_p{p}.safetensors{endc}", flush=True)
    save_file({k: t.cat(v).contiguous() for k, v in held.items()}, f"{OUT}/heldout.safetensors")
    print(f"{green}held-out documents -> {OUT}/heldout.safetensors{endc}", flush=True)
