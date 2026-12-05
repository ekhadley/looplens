import copy
import random
import sys

import torch as t
from safetensors.torch import load_file, save_file
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask, create_sliding_window_causal_mask
from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance

from mechtools import *

from box_utils import load_model

# E100: e96_box_restart.py for future-word rows (a content word the model writes 3 or more tokens after the read position). Changes from E96's trainer:
#   gen stage: greedy continuations (N_NEW tokens, default 96) of data/e100_gen.jsonl's token ids on a cached forward pass (e59_box.py's), batches of equal length -> runs/restart/e100_conts_<k>.json {id: ids}; SHARD=k/n (env) takes every n-th row from row k
#   chunk=<n>: each epoch trains on the next n rows of one fixed shuffle of the training rows (so an epoch is a chunk, and each visit's best chunk is kept on the held-out rows).
# The rest is E96's: TRAIN, TARGETS, VISITS, CUT (env); init= warm start from runs/restart/<reader>.safetensors, drop= kinds left out, focus/sub, each visit's epoch kept on the held-out rows.
#   python e100_box_restart.py gen
#   python e100_box_restart.py train <name> [key=value ...]   -> runs/restart/<name>-r16.safetensors and .json
#   python e100_box_restart.py read <names> <set> ...          top 10 of each reader ("model" for no edit) at VISITS on data/<set>.jsonl -> runs/restart/<set>_<name>_c<CUT>_tokens.json {id: {visit: top 10}}
# The construction: h' = rms(h) (x + x X Y + z), x = h / rms(h), on the state entering visit v at the read position (a forward hook on the output of visit v - 1); the model runs on and the readout
# is its final logits at that position.

STAGE = sys.argv[1]
OUT = "runs/restart"
os.makedirs(OUT, exist_ok=True)
VISITS = [int(v) for v in os.environ.get("VISITS", "37,38,39,40").split(",")]
CUT = int(os.environ.get("CUT", "0"))
TRAIN = os.environ.get("TRAIN", "data/e96_tr.jsonl")
TARGETS = os.environ.get("TARGETS", "data/e96_targets.json")
CT = "<|content_text|>"
model, llm, tok = load_model()
D = llm.config.hidden_size
nv = len(VISITS)
print(f"{cyan}visits {VISITS}, cut {CUT}, rows {TRAIN}{endc}", flush=True)

def address(v):
    """Visit 0-47 -> (layer, pass)."""
    return (v, 0) if v < 6 else (6 + (v - 6) % 12, (v - 6) // 12) if v < 42 else (v - 24, 0)

def run(ids, fns, grad=False):
    """The model's final logits at the last token [b, vocab] for ids [b, seq], with fns {visit u: f(output) -> output} applied to the output of visit u."""
    calls = defaultdict(int)
    def make(L):
        def hook(m, a, o):
            p = calls[L]
            calls[L] += 1
            for u, f in fns.items():
                if address(u) == (L, p): return f(o)
        return hook
    handles = [llm.layers[L].register_forward_hook(make(L)) for L in {address(u)[0] for u in fns}]
    with t.set_grad_enabled(grad):
        logits = model(input_ids=ids.cuda(), use_cache=False, logits_to_keep=1).logits[:, -1]
    for h in handles: h.remove()
    assert all(calls[L] == (3 if 6 <= L < 18 else 1) for L in calls), dict(calls)
    return logits

def edit(P, k, h):
    """Restart map k applied to states h [n, d]. Returns h's dtype."""
    x = h.float()
    s = x.pow(2).mean(-1, keepdim=True).sqrt()
    return (x + s * ((x / s) @ P["X"][k] @ P["Y"][k] + P["z"][k])).to(h.dtype)

def ids_of(q):
    """Token ids as read, less the last CUT: a chat prompt that stops at <|message_model|> gets <|content_text|> appended (e55tr's rows already have it)."""
    ids = tok(q["model_input"] + CT * q["model_input"].endswith("<|message_model|>"), add_special_tokens=False)["input_ids"]
    return ids[:len(ids) - CUT]

def load_set(s):
    return [(q, ids_of(q)) for q in map(json.loads, open(f"data/{s}.jsonl"))]

def by_length(lengths, batch, tokens=10 ** 9):
    """Batches of positions in lengths whose token counts are equal, so nothing is padded; at most batch prompts and, if more than one prompt, at most tokens tokens."""
    groups = defaultdict(list)
    for k, n in enumerate(lengths): groups[n].append(k)
    size = lambda n: max(1, min(batch, tokens // n))
    return [ks[i:i + size(n)] for n, ks in groups.items() for i in range(0, len(ks), size(n))]

def top_tokens(logits, k=10):
    return [[tok.decode([j]) for j in row] for row in logits.float().topk(k).indices.tolist()]

def readers(names):
    return {n: None if n == "model" else {k: v.cuda().float() for k, v in load_file(f"{OUT}/{n}.safetensors").items()} for n in names.split(",")}

def copies(P, b):
    """Hooks for a batch of b prompts repeated nv times: copy k is edited at VISITS[k] (no edit if P is None)."""
    def f(k):
        def fn(o):
            o = o.clone()
            h = o[k * b:(k + 1) * b, -1]
            o[k * b:(k + 1) * b, -1] = h if P is None else edit(P, k, h)
            return o
        return fn
    return {v - 1: f(k) for k, v in enumerate(VISITS)}

def forward_cached(ids, cache=None):
    """e59_box.forward without the callback: logits at the last position [b, vocab] (before the soft cap) for ids [b, seq], continuing cache if given, and the cache."""
    cfg = llm.config
    s0, s1 = cfg.loop_layer_index_start, cfg.loop_layer_index_end
    emb = llm.embed_tokens(ids.cuda())
    cache = cache if cache is not None else DynamicCache(config=cfg)
    pos = (t.arange(ids.shape[1], device=emb.device) + cache.get_seq_length())[None]
    mk = dict(config=cfg, inputs_embeds=emb, attention_mask=None, cache=cache, position_ids=pos)
    masks = {"full_attention": create_causal_mask(**mk), "sliding_attention": create_sliding_window_causal_mask(**mk), "linear_attention": create_recurrent_attention_mask(**mk)}
    rel = {"full_attention": get_relative_distance(emb, cache, is_sliding=False), "sliding_attention": get_relative_distance(emb, cache, is_sliding=True)}
    if len(cache.layers) == cfg.num_hidden_layers:
        cache.layers += [copy.deepcopy(layer) for layer in cache.layers[s0:s1] * (cfg.loop_num_passes - 1)]
    S = dict(hs=emb, bs=emb.new_zeros(*emb.shape[:-1], 0, emb.shape[-1]), pre_h=None, pre_bs=None, prev_bs=None, prev_h=None)
    def step(L, loop_idx=None, offset=None):
        kw = dict(attention_mask=masks[L.attention_type], relative_distance=rel[L.attention_type], conv_mask=masks["linear_attention"], cache=cache, position_ids=pos)
        new = L(S["hs"], S["bs"], **kw) if offset is None else L(S["hs"], S["bs"], llm.message_input(S["prev_bs"], S["prev_h"], loop_idx), cache_offset=offset, **kw)
        if L.is_block_boundary: S["bs"] = t.cat([S["bs"], S["hs"].unsqueeze(-2)], -2)
        S["hs"] = new
    for L in range(s0): step(llm.layers[L])
    S["pre_h"], S["pre_bs"] = S["hs"], S["bs"]
    n_pre = S["bs"].shape[-2]
    for L in range(s0, s1): step(llm.layers[L])
    for p in range(1, cfg.loop_num_passes):
        S["prev_bs"], S["prev_h"] = S["bs"][..., n_pre + 1:, :], S["hs"]
        S["hs"], S["bs"] = S["pre_h"], S["pre_bs"]
        offset = cfg.num_hidden_layers + (p - 1) * (s1 - s0) - s0
        for k, L in enumerate(range(s0, s1)): step(llm.layers[L], k, offset)
    for L in range(s1, cfg.num_hidden_layers): step(llm.layers[L])
    h = llm.final_input(S["bs"][:, -1:], S["hs"][:, -1:])[0]
    return model.lm_head(llm.norm(h).to(emb.dtype))[:, -1].float(), cache

if STAGE == "gen":
    n_new = int(os.environ.get("N_NEW", "96"))
    shard, n_shard = map(int, os.environ.get("SHARD", "0/1").split("/"))
    rows = [json.loads(l) for l in open("data/e100_gen.jsonl")][shard::n_shard]
    with t.no_grad():
        # the cached greedy continuation against a full re-forward's argmax, on one batch
        ids = t.tensor([q["ids"] for q in rows[:8]])
        logits, cache = forward_cached(ids)
        g = [logits.argmax(-1)]
        for _ in range(7):
            logits, cache = forward_cached(g[-1][:, None], cache)
            g.append(logits.argmax(-1))
        g = t.stack(g, 1).cpu()
        full = model(input_ids=t.cat([ids, g[:, :-1]], 1).cuda(), use_cache=False).logits.argmax(-1)[:, ids.shape[1] - 1:].cpu()
        print(f"{cyan}cached greedy against full re-forward argmax: agree {(full == g).float().mean():.3f}{endc}", flush=True)
        out = {}
        for ks in pbar(by_length([len(q["ids"]) for q in rows], 128), desc="gen"):
            ids = t.tensor([rows[k]["ids"] for k in ks])
            logits, cache = forward_cached(ids)
            g = []
            for i in range(n_new):
                g.append(logits.argmax(-1))
                if i < n_new - 1: logits, cache = forward_cached(g[-1][:, None], cache)
            for k, row in zip(ks, t.stack(g, 1).tolist()): out[rows[k]["id"]] = row
            del cache
        json.dump(out, open(f"{OUT}/e100_conts_{shard}.json", "w"))
    print(f"{green}{len(out)} continuations of {n_new} tokens{endc}", flush=True)

if STAGE == "train":
    cfg = dict(lr=1e-3, epochs=10, batch=24, tokens=480, lam=1.0, seed=0, nsel=400, init="", sub=0, focus="poem", drop="", mincommit=0, chunk=0)  # tokens: at most this many prompt tokens per batch (per copy)
    cfg.update({k: type(cfg[k])(v) for k, v in (a.split("=") for a in sys.argv[3:])})
    name, r = sys.argv[2], 16
    print(f"{cyan}{name}: {cfg}{endc}", flush=True)
    t.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    targets = json.load(open(TARGETS))
    items = [(q, ids_of(q)) for q in map(json.loads, open(TRAIN)) if q["e55kind"] not in cfg["drop"].split(",")]
    kind = [q["e55kind"] for q, _ in items]
    KINDS = sorted(set(kind))
    tr = [k for k, (q, _) in enumerate(items) if q["split"] != "sel" and not (kind[k] == "poem" and q["commit"] < cfg["mincommit"])]
    sel = []  # at most nsel held-out rows per kind, a fixed sample
    for kd in KINDS:
        pool = [k for k, (q, _) in enumerate(items) if q["split"] == "sel" and kind[k] == kd]
        sel += random.Random(kd).sample(pool, min(cfg["nsel"], len(pool)))
    print(f"train {len(tr)} {dict(Counter(kind[k] for k in tr))}; held out {len(sel)} {dict(Counter(kind[k] for k in sel))}", flush=True)
    n_gold, n_opt = max(len(targets[q["id"]]["gold"]) for q, _ in items), max(len(o) for q, _ in items for o in targets[q["id"]]["options"])
    G = t.tensor([targets[q["id"]]["gold"] + [-1] * (n_gold - len(targets[q["id"]]["gold"])) for q, _ in items], device="cuda")
    O = t.tensor([[o + [-1] * (n_opt - len(o)) for o in targets[q["id"]]["options"]] for q, _ in items], device="cuda")
    g = t.tensor([targets[q["id"]]["gold_index"] for q, _ in items], device="cuda")
    P = {"X": (t.randn(nv, D, r, device="cuda") / D ** 0.5), "Y": t.zeros(nv, r, D, device="cuda"), "z": t.zeros(nv, D, device="cuda")}
    if cfg["init"]: P = {k: v.cuda().float() for k, v in load_file(f"{OUT}/{cfg['init']}.safetensors").items()}
    assert P["X"].shape == (nv, D, r), P["X"].shape
    for p in P.values(): p.requires_grad_(True)
    opt = t.optim.AdamW(list(P.values()), lr=cfg["lr"], weight_decay=0.0)

    def pick(L, idx):
        """L [n, vocab], idx [n, ...] token ids with -1 padding: the logits at idx, -inf at padding."""
        flat = idx.reshape(len(idx), -1)
        return L.gather(-1, flat.clamp(min=0)).masked_fill(flat < 0, -float("inf")).reshape(idx.shape)

    def forward(P, ks, grad):
        """Logits [nv * b, vocab]: the batch copied once per visit, copy k edited at VISITS[k]."""
        return run(t.tensor([items[k][1] for k in ks]).repeat(nv, 1), copies(P, len(ks)), grad=grad)

    def evaluate(P):
        """On the held-out rows, per kind: [nv] the rate at which the readout's first option-naming token in its top 10 is the gold's."""
        out, order = [], []
        for ks in by_length([len(items[k][1]) for k in sel], 16, cfg["tokens"]):
            ks = [sel[k] for k in ks]
            order += ks
            top = forward(P, ks, grad=False).topk(10).indices.view(nv, len(ks), 10).transpose(0, 1)  # [b, nv, 10]
            is_opt = (top[:, :, :, None, None] == O[ks][:, None, None]).any(-1)  # [b, nv, 10, 5]
            first = is_opt.any(-1).float().argmax(-1)
            vote = t.where(is_opt.any(-1).any(-1), is_opt.float().argmax(-1).gather(-1, first[..., None])[..., 0], -1)
            out.append(vote == g[ks][:, None])
        ev, kd = t.cat(out).float().cpu(), np.array([kind[k] for k in order])
        return {k: ev[t.tensor(kd == k)].mean(0).tolist() for k in KINDS}

    macro = lambda e: t.tensor([e[k] for k in KINDS]).mean(0)  # [nv]: the mean over kinds of the held-out gold-vote rate
    show = lambda e: " | ".join(f"{k} {np.round(e[k], 2).tolist()}" for k in KINDS)

    # the identity check: a zero map gives the unedited model's logits, up to the kernels' run-to-run noise
    ks = [tr[k] for k in by_length([len(items[k][1]) for k in tr], 4)[0]]
    with t.no_grad():
        ids = t.tensor([items[k][1] for k in ks]).repeat(nv, 1)
        L0, L0b = run(ids, {}), run(ids, {})
        L1 = forward({"X": P["X"], "Y": t.zeros_like(P["Y"]), "z": t.zeros_like(P["z"])}, ks, grad=False)
    noise, diff = float((L0 - L0b).abs().max()), float((L0 - L1).abs().max())
    assert diff <= noise, f"the zero map changes the logits by {diff}, run-to-run noise {noise}"
    print(f"{green}identity check passed: zero map {diff}, run-to-run {noise}{endc}", flush=True)

    ev = evaluate(P)
    best = macro(ev)
    keep = {k: v.detach().clone() for k, v in P.items()}
    log = [{"epoch": 0, "held": ev}]
    print(f"{gray}epoch 0 (no edit or init), held out: {show(ev)}{endc}", flush=True)
    perm = random.Random(cfg["seed"]).sample(tr, len(tr))
    for epoch in range(1, cfg["epochs"] + 1):
        if cfg["chunk"]: rows = [perm[((epoch - 1) * cfg["chunk"] + j) % len(perm)] for j in range(cfg["chunk"])]
        else: rows = [k for k in tr if kind[k] in cfg["focus"].split(",")] + random.sample([k for k in tr if kind[k] not in cfg["focus"].split(",")], cfg["sub"]) if cfg["sub"] else list(tr)
        batches = [[rows[k] for k in ks] for ks in by_length([len(items[k][1]) for k in rows], cfg["batch"], cfg["tokens"])]
        random.shuffle(batches)
        total, n = 0.0, 0
        for bi, ks in enumerate(batches):
            L = forward(P, ks, grad=True)
            tgt = t.tensor(ks, device="cuda").repeat(nv)
            per_row = L.logsumexp(-1) - pick(L, G[tgt]).logsumexp(-1)
            o = pick(L, O[tgt]).logsumexp(-1)
            loss = (per_row + cfg["lam"] * (o.logsumexp(-1) - o.gather(-1, g[tgt][:, None])[:, 0])).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, n = total + float(loss) * len(ks), n + len(ks)
            if bi % 100 == 0: print(f"{gray}epoch {epoch} step {bi}/{len(batches)} loss {float(loss):.3f}{endc}", flush=True)
        ev = evaluate(P)
        sc = macro(ev)
        better = sc > best
        for k in P: keep[k][better] = P[k].detach()[better]
        best = t.where(better, sc, best)
        log.append({"epoch": epoch, "loss": total / n, "held": ev})
        print(f"epoch {epoch}: loss {total / n:.3f}; macro per visit {np.round(sc.tolist(), 3).tolist()}; held out: {show(ev)}", flush=True)
        save_file({k: v.contiguous() for k, v in keep.items()}, f"{OUT}/{name}-r{r}.safetensors", metadata={"cfg": json.dumps(cfg), "visits": json.dumps(VISITS), "cut": str(CUT)})
        json.dump({"cfg": cfg, "visits": VISITS, "cut": CUT, "train": TRAIN, "log": log, "kept": best.tolist()}, open(f"{OUT}/{name}-r{r}.json", "w"))
    print(f"{green}{name}: saved; kept held-out score per visit {np.round(best.tolist(), 3).tolist()}{endc}", flush=True)

if STAGE == "read":
    R = readers(sys.argv[2])
    for s in sys.argv[3:]:
        items = load_set(s)
        outs = {n: {} for n in R}
        with t.no_grad():
            for ks in pbar(by_length([len(ids) for _, ids in items], 16), desc=f"read {s}"):
                b, ids = len(ks), t.tensor([items[k][1] for k in ks]).repeat(nv, 1)
                for n, P in R.items():
                    top = top_tokens(run(ids, copies(P, b)) if P is not None else run(ids[:b], {}))
                    for kv, v in enumerate(VISITS):
                        for j, k in enumerate(ks):
                            outs[n].setdefault(items[k][0]["id"], {})[v] = top[(kv * b + j) if P is not None else j]
        for n, out in outs.items():
            json.dump(out, open(f"{OUT}/{s}_{n}_c{CUT}_tokens.json", "w"), ensure_ascii=False)
        print(f"{green}{s}: {len(items)} questions read with {list(R)} at cut {CUT}{endc}", flush=True)
