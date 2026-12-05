import sys

import torch as t
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from mechtools import *

from box_utils import load_model, fineweb_ids

# E66, box side: the model's own output after 1, 2 or 3 passes of the loop (U8), and the replies and states for the wrong-bridge set (U6). From the repo root on a box:
#   python e66_box.py check                 does llm.config.loop_num_passes change the forward, and does 3 reproduce the model as loaded
#   python e66_box.py gen                   greedy 12-token continuations of 20 FineWeb prompts and 8 questions at 1, 2 and 3 passes -> runs/e66/gen.json
#   python e66_box.py passes <jsonl> ...    for every row of each data/<name>.jsonl, at the entry's read position (chat: <|content_text|> appended; plain: the last token) and at 1, 2, 3 passes:
#                                           the output's top 10 tokens with log-probabilities, and the logit lens on the active block entering each coda layer -> runs/e66/passes_<name>.json
#   python e66_box.py reply <jsonl> <out>   greedy replies to each row's asks (fields `asks`: [[prompt, max new tokens]]) -> runs/e66/<out>.json
#   python e66_box.py states <jsonl>        the active block entering all 48 visits at every token of model_input, as acts/local holds them -> acts/<name>/<id>.pt,
#                                           and rs-gen's restart lines 37-40 (v10's) at the last token -> runs/e66/rsg_<name>.json
# A coda layer L (18 to 23) is visit L + 24 at 3 passes; at p passes the same layer is called once, after the p-th pass. The keys of `lens` are the 3-pass visit numbers 42 to 47.

STAGE = sys.argv[1]
OUT = "runs/e66"
os.makedirs(OUT, exist_ok=True)
CT = "<|content_text|>"
model, llm, tok = load_model()
cfg = llm.config
tok.pad_token = tok.pad_token or tok.eos_token
MAX_TOKENS = 12000  # per batch

def ids_of(q):
    """The prompt's token ids as the entry reads it: a chat prompt that stops at <|message_model|> gets <|content_text|> appended."""
    return tok(q["model_input"] + CT * q["model_input"].endswith("<|message_model|>"), add_special_tokens=False)["input_ids"]

def top10(logits):
    """[(token, log-probability)] * 10 for logits [vocab]."""
    lp = logits.float().log_softmax(-1)
    v, i = lp.topk(10)
    return [[tok.decode([j]), round(x, 3)] for j, x in zip(i.tolist(), v.tolist())]

def run(ids, passes):
    """One forward of ids [b, seq] at this pass count: (logits at the last position [b, vocab], {coda layer: active block entering it at the last position [b, d]}, number of layer calls)."""
    cfg.loop_num_passes = passes
    coda, calls = {}, []
    hooks = [llm.layers[L].register_forward_pre_hook(lambda m, a, kw, L=L: coda.__setitem__(L, (a[0] if a else kw["hidden_states"])[:, -1].clone()), with_kwargs=True) for L in range(18, 24)]
    hooks += [layer.register_forward_hook(lambda m, a, o: calls.append(1)) for layer in llm.layers]
    with t.no_grad():
        logits = model(input_ids=ids.cuda(), use_cache=False, logits_to_keep=1).logits[:, -1]
    for h in hooks: h.remove()
    cfg.loop_num_passes = 3
    return logits, coda, len(calls)

def by_length(items, key):
    """Batches of items whose key (token ids) have one length, at most MAX_TOKENS tokens each."""
    groups = defaultdict(list)
    for x in items: groups[len(key(x))].append(x)
    return [g[i:i + max(1, MAX_TOKENS // n)] for n, g in groups.items() for i in range(0, len(g), max(1, MAX_TOKENS // n))]

def generate(ids, passes, n):
    cfg.loop_num_passes = passes
    with t.no_grad():
        out = model.generate(input_ids=ids.cuda(), attention_mask=t.ones_like(ids).cuda(), max_new_tokens=n, do_sample=False)
    cfg.loop_num_passes = 3
    return [tok.decode(row[ids.shape[1]:]) for row in out]

if STAGE == "check":
    rows = [json.loads(l) for l in open("data/e22_hop.jsonl")][:200]
    group = max(by_length(rows, ids_of), key=len)[:8]
    ids = t.tensor([ids_of(q) for q in group])
    assert cfg.loop_num_passes == 3, cfg.loop_num_passes
    with t.no_grad():
        ref = model(input_ids=ids.cuda(), use_cache=False, logits_to_keep=1).logits[:, -1].float()
    for p in [3, 1, 2, 3]:
        logits, coda, calls = run(ids, p)
        d = float((logits.float() - ref).abs().max())
        print(f"{cyan}passes {p}: {calls} layer calls, max |logit diff| to the model as loaded {d:.4f}, top-1 agrees on {(logits.argmax(-1) == ref.argmax(-1)).float().mean():.2f}; "
              f"top tokens {[tok.decode([j]) for j in logits.argmax(-1).tolist()]}{endc}", flush=True)
    print(f"{gray}{[tok.decode(r[-6:]) for r in ids.tolist()]}{endc}")

if STAGE == "gen":
    fw = fineweb_ids(tok, 1000, 20)[:, :48]
    qs = [json.loads(l) for l in open("data/clean.jsonl")]
    picks = [q for f in ["multihop", "readout", "typo"] for q in [x for x in qs if x["family"] == f][:2]] + [json.loads(l) for l in open("data/arith2.jsonl")][:1] + [json.loads(l) for l in open("data/e62_chain.jsonl")][:1]
    out = {"fineweb": [], "questions": []}
    for p in [1, 2, 3]:
        conts = generate(fw, p, 12)
        for k, c in enumerate(conts):
            if p == 1: out["fineweb"].append({"prompt": tok.decode(fw[k]), "cont": {}})
            out["fineweb"][k]["cont"][p] = c
        for k, q in enumerate(picks):
            c = generate(t.tensor([ids_of(q)]), p, 12)[0]
            if p == 1: out["questions"].append({"id": q["id"], "prompt": q["model_input"], "cont": {}})
            out["questions"][k]["cont"][p] = c
    json.dump(out, open(f"{OUT}/gen.json", "w"), ensure_ascii=False, indent=1)
    for x in out["fineweb"][:6] + out["questions"]:
        print(f"{purple}{x['prompt'][-80:]!r}{endc}")
        for p in [1, 2, 3]: print(f"  {p}: {x['cont'][p]!r}")

if STAGE == "passes":
    for name in sys.argv[2:]:
        rows = [json.loads(l) for l in open(f"data/{name}.jsonl")]
        res = {}
        for part in pbar(by_length(rows, ids_of), desc=name):
            ids = t.tensor([ids_of(q) for q in part])
            for p in [1, 2, 3]:
                logits, coda, calls = run(ids, p)
                assert calls == 24 + 12 * (p - 1), calls
                for b, q in enumerate(part):
                    res.setdefault(q["id"], {"pos": ids.shape[1] - 1})[p] = {"out": top10(logits[b]), "lens": {L + 24: [x for x, _ in top10(model.lm_head(llm.norm(coda[L][b:b + 1]))[0])] for L in range(18, 24)}}
        json.dump(res, open(f"{OUT}/passes_{name}.json", "w"), ensure_ascii=False)
        print(f"{green}{name}: {len(res)} rows -> {OUT}/passes_{name}.json{endc}", flush=True)

if STAGE == "reply":
    rows = [json.loads(l) for l in open(f"data/{sys.argv[2]}.jsonl")]
    asks = sorted({(a, n) for q in rows for a, n in q["asks"]}, key=lambda x: (x[1], len(x[0])))
    tok.padding_side = "left"
    got = {}
    for n in sorted({n for _, n in asks}):
        texts = [a for a, m in asks if m == n]
        for i in pbar(range(0, len(texts), 96), desc=f"replies of {n} tokens"):
            enc = tok(texts[i:i + 96], add_special_tokens=False, return_tensors="pt", padding=True).to("cuda")
            with t.no_grad():
                g = model.generate(**enc, max_new_tokens=n, do_sample=False)
            got |= {a: tok.decode(r[enc["input_ids"].shape[1]:]).replace(tok.pad_token, "") for a, r in zip(texts[i:i + 96], g)}
    some = [a for a, _ in asks[::max(1, len(asks) // 32)]][:32]
    alone = [generate(t.tensor([tok(a, add_special_tokens=False)["input_ids"]]), 3, dict(asks)[a])[0] for a in some]
    print(f"{cyan}batched replies equal batch-1 replies on {np.mean([got[a] == b for a, b in zip(some, alone)]):.0%} of {len(some)} asks{endc}", flush=True)
    json.dump(got, open(f"{OUT}/{sys.argv[3]}.json", "w"), ensure_ascii=False)
    print(f"{green}{len(got)} replies -> {OUT}/{sys.argv[3]}.json{endc}", flush=True)

if STAGE == "states":
    name = sys.argv[2]
    rows = [json.loads(l) for l in open(f"data/{name}.jsonl")]
    os.makedirs(f"acts/{name}", exist_ok=True)
    R = {k: v.cuda().float() for k, v in load_file(hf_hub_download("eekay/looplens-sup", "e55-rsg/rsg-r16.safetensors", token=os.environ["HF_TOKEN"])).items()}
    assert R["X"].shape[0] == 5, R["X"].shape  # rs-gen's maps for visits 37-41; v10 reads 37-40
    def rs_edit(k, h):  # as e59_box.py
        x = h.float()
        s = x.pow(2).mean(-1, keepdim=True).sqrt()
        return (x + s * ((x / s) @ R["X"][k] @ R["Y"][k] + R["z"][k])).to(h.dtype)
    rsg = {}
    for q in pbar(rows, desc=f"states {name}"):
        ids = t.tensor([tok(q["model_input"], add_special_tokens=False)["input_ids"]])
        got = []
        hooks = [layer.register_forward_pre_hook(lambda m, a, kw: got.append((a[0] if a else kw["hidden_states"])[0].clone()), with_kwargs=True) for layer in llm.layers]
        with t.no_grad():
            llm(input_ids=ids.cuda(), use_cache=False)
        for h in hooks: h.remove()
        assert len(got) == 48, len(got)
        t.save(t.stack(got).cpu(), f"acts/{name}/{q['id']}.pt")
        rsg[q["id"]] = {}
        for k, v in enumerate([37, 38, 39, 40]):  # visit v is the third call of layer v - 24
            n_calls = [0]
            def edit(m, a, kw, k=k):
                n_calls[0] += 1
                if n_calls[0] != 3: return None
                h = a[0].clone()
                h[:, -1] = rs_edit(k, h[:, -1])
                return (h, *a[1:]), kw
            hook = llm.layers[v - 24].register_forward_pre_hook(edit, with_kwargs=True)
            with t.no_grad():
                logits = model(input_ids=ids.cuda(), use_cache=False, logits_to_keep=1).logits[0, -1]
            hook.remove()
            assert n_calls[0] == 3
            rsg[q["id"]][v] = [x for x, _ in top10(logits)]
    json.dump(rsg, open(f"{OUT}/rsg_{name}.json", "w"), ensure_ascii=False)
    print(f"{green}{name}: {len(rows)} states -> acts/{name}/, rs-gen lines -> {OUT}/rsg_{name}.json{endc}", flush=True)
