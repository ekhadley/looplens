import random
import sys

import torch as t
from safetensors.torch import load_file, save_file
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask, create_sliding_window_causal_mask
from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance

from mechtools import *

from box_utils import load_model

# E91: readers that run the coda on the state they read, meant to follow that state (W3). From the repo root on a box with the weights:
#   python e91_box.py check                       identity checks: the copied forward against model(), and a zero edit at every coda visit against the plain model
#   python e91_box.py train <tag> [key=value ...] train every arm of ARMS on the same batches (one trunk pass per batch, shared) -> runs/e91/<tag>-<arm>.safetensors and .json
#   python e91_box.py read <readers> <set> ...    top 10 of each reader at its visits on data/<set>.jsonl -> runs/e91/<set>_<reader>_tokens.json {id: {visit: top 10}}
#   python e91_box.py swap <readers> <set> ...    the swap test on a set, full-position and active-block: the read position's state at the visit comes from a donor of the same
#                                                 family whose intermediate and answer differ from the host's -> runs/e91/<set>_<reader>_swap.json {"donor", "full", "active"}
# Two kinds of reader, both reading the state entering visit v at the read position (a chat prompt's appended <|content_text|>, plain text's last token, as e87_box_restart.py):
#   jump (v in 36-41, pass 3's second block): leave pass 3 at v and run the coda (layers 18-23, or 18-22 with skip23) on the states entering v at every position. Layer 18 is a block
#        boundary, so the unfinished block sum is filed as the block before the coda, as the finished one is in the model. Bleepest's partial coda, read at 38-40.
#   coda (v in 42-46): the model's own coda from v on. With no edit this is the model itself.
# Either may add a rank-16 edit at the read position before running on (e87's form: h' = h + rms(h) ((h / rms(h)) X Y + z)), trained on e87's rows and targets. An arm with swap=p trains
# a fraction p of its batches on swapped states: each row's read-position state (active block and completed blocks) comes from the next row of the batch, and the target is that row's gold.
# The swap only replaces the read position; every other position keeps the host's states, so the coda can still read the host's context through attention and the short convolutions.

STAGE = sys.argv[1]
OUT = "runs/e91"
os.makedirs(OUT, exist_ok=True)
CT = "<|content_text|>"
JUMP, CODA = [36, 37, 38, 39, 40, 41], [42, 43, 44, 45, 46]
ARMS = {  # name: (kind, skip23, swap fraction)
    "jump": ("jump", 0, 0.0), "jump22": ("jump", 1, 0.0), "jumps": ("jump", 0, 0.5), "jump22s": ("jump", 1, 0.5),
    "coda": ("coda", 0, 0.0), "codas": ("coda", 0, 0.5),
}
model, llm, tok = load_model()
cfg = llm.config
D = cfg.hidden_size
s0, s1 = cfg.loop_layer_index_start, cfg.loop_layer_index_end

def visits_of(kind):
    return JUMP if kind == "jump" else CODA

def prep(ids):
    """The embedding and a function giving each layer's keyword arguments, for ids [b, seq] on the GPU, with no cache."""
    emb = llm.embed_tokens(ids)
    pos = t.arange(ids.shape[1], device=emb.device)[None]
    mk = dict(config=cfg, inputs_embeds=emb, attention_mask=None, cache=None, position_ids=pos)
    masks = {"full_attention": create_causal_mask(**mk), "sliding_attention": create_sliding_window_causal_mask(**mk), "linear_attention": create_recurrent_attention_mask(**mk)}
    rel = {"full_attention": get_relative_distance(emb, None, is_sliding=False), "sliding_attention": get_relative_distance(emb, None, is_sliding=True)}
    return emb, lambda L: dict(attention_mask=masks[L.attention_type], relative_distance=rel[L.attention_type], conv_mask=masks["linear_attention"], cache=None, position_ids=pos)

def step(L, hs, bs, kw, messages=None, offset=None):
    """One layer call: the new (active block, completed blocks)."""
    new = L(hs, bs, **kw(L)) if offset is None else L(hs, bs, messages, cache_offset=offset, **kw(L))
    if L.is_block_boundary: bs = t.cat([bs, hs.unsqueeze(-2)], -2)
    return new, bs

def readout(hs, bs):
    """The model's logits at the last position [b, vocab], soft cap included, from the active block and completed blocks after the last layer run."""
    h = llm.final_input(bs[:, -1:], hs[:, -1:])[0]
    return model.logit_softcap(model.lm_head(llm.norm(h).to(hs.dtype))[:, -1].float())

def trunk(ids, keep):
    """The text model's forward pass (Inkling2LoopTextModel.forward, copied, no cache) on ids [b, seq]. Returns ({visit u in keep: (active block, completed blocks) entering u}, the
    model's logits at the last position, kw)."""
    emb, kw = prep(ids.cuda())
    hs, bs = emb, emb.new_zeros(*emb.shape[:-1], 0, D)
    got = {}
    for L in range(s0):
        hs, bs = step(llm.layers[L], hs, bs, kw)
    pre_h, pre_bs, n_pre = hs, bs, bs.shape[-2]
    for L in range(s0, s1):
        if L in keep: got[L] = (hs, bs)
        hs, bs = step(llm.layers[L], hs, bs, kw)
    for p in range(1, cfg.loop_num_passes):
        prev_bs, prev_h = bs[..., n_pre + 1:, :], hs
        hs, bs = pre_h, pre_bs
        offset = cfg.num_hidden_layers + (p - 1) * (s1 - s0) - s0
        for k, L in enumerate(range(s0, s1)):
            u = s0 + 12 * p + k
            if u in keep: got[u] = (hs, bs)
            hs, bs = step(llm.layers[L], hs, bs, kw, llm.message_input(prev_bs, prev_h, k), offset)
    for L in range(s1, cfg.num_hidden_layers):
        if L + 24 in keep: got[L + 24] = (hs, bs)
        hs, bs = step(llm.layers[L], hs, bs, kw)
    return got, readout(hs, bs), kw

def tail(hs, bs, u, skip23, kw):
    """Logits at the last position after running on from the state entering visit u: a jump (u < 42) runs the coda from layer 18, a coda visit runs the coda from its own layer."""
    first = 18 if u < 42 else u - 24
    for L in range(first, 23 if skip23 else 24):
        hs, bs = step(llm.layers[L], hs, bs, kw)
    return readout(hs, bs)

def edit(P, k, h):
    """Edit k of reader P applied to states h [n, d]. Returns h's dtype."""
    x = h.float()
    s = x.pow(2).mean(-1, keepdim=True).sqrt()
    return (x + s * ((x / s) @ P["X"][k] @ P["Y"][k] + P["z"][k])).to(h.dtype)

def at_read(hs, bs, P, k, src=None, mode="full"):
    """hs, bs with the read position's state replaced by src (a pair of [b, d] and [b, nb, d]; mode full replaces both, active only the active block) and then edited by P's edit k."""
    hs = hs.clone()
    if src is not None:
        hs[:, -1] = src[0]
        if mode == "full":
            bs = bs.clone()
            bs[:, -1] = src[1]
    if P is not None: hs[:, -1] = edit(P, k, hs[:, -1])
    return hs, bs

def ids_of(q):
    return tok(q["model_input"] + CT * q["model_input"].endswith("<|message_model|>"), add_special_tokens=False)["input_ids"]

def by_length(lengths, batch, tokens=10 ** 9):
    groups = defaultdict(list)
    for k, n in enumerate(lengths): groups[n].append(k)
    size = lambda n: max(1, min(batch, tokens // n))
    return [ks[i:i + size(n)] for n, ks in groups.items() for i in range(0, len(ks), size(n))]

def top_tokens(logits, k=10):
    return [[tok.decode([j]) for j in row] for row in logits.topk(k).indices.tolist()]

def readers(names):
    """{name: (kind, skip23, P or None)}. A name is an arm's file in runs/e91 (its kind and skip23 from the metadata), or jump0 / jump220 / model: no edit, jump, jump without layer 23, the plain coda."""
    out = {}
    for n in names.split(","):
        if n in ("jump0", "jump220", "model"):
            out[n] = ("coda" if n == "model" else "jump", int(n == "jump220"), None)
        else:
            meta = json.load(open(f"{OUT}/{n}.json"))["cfg"]
            out[n] = (meta["kind"], meta["skip23"], {k: v.cuda().float() for k, v in load_file(f"{OUT}/{n}.safetensors").items()})
    return out

if STAGE == "check":
    rows = [json.loads(l) for l in open("data/e87rs_tr.jsonl")][:400]
    lens = [len(ids_of(q)) for q in rows]
    ks = max(by_length(lens, 8), key=len)
    ids = t.tensor([ids_of(rows[k]) for k in ks])
    with t.no_grad():
        ref = model(input_ids=ids.cuda(), use_cache=False, logits_to_keep=1).logits[:, -1].float()
        ref2 = model(input_ids=ids.cuda(), use_cache=False, logits_to_keep=1).logits[:, -1].float()
        got, mine, kw = trunk(ids, set(JUMP + CODA))
        noise = float((ref - ref2).abs().max())
        print(f"{cyan}copied forward against model(): max |logit diff| {float((mine - ref).abs().max()):.4f} (run-to-run {noise:.4f}), top-1 agree {(mine.argmax(-1) == ref.argmax(-1)).float().mean():.2f}{endc}", flush=True)
        for u in CODA:
            z = {"X": t.randn(len(CODA), D, 16, device="cuda"), "Y": t.zeros(len(CODA), 16, D, device="cuda"), "z": t.zeros(len(CODA), D, device="cuda")}
            hs, bs = at_read(*got[u], z, CODA.index(u))
            L = tail(hs, bs, u, 0, kw)
            print(f"{cyan}zero edit at {u} then the coda: max |logit diff| to the copied forward {float((L - mine).abs().max()):.4f}, top-1 agree {(L.argmax(-1) == mine.argmax(-1)).float().mean():.2f}{endc}", flush=True)
        for u in JUMP:
            L = tail(*got[u], u, 0, kw)
            print(f"{gray}jump at {u}: top-1 agrees with the model on {(L.argmax(-1) == mine.argmax(-1)).float().mean():.2f}; top 5 of row 0 {top_tokens(L, 5)[0]}{endc}", flush=True)
        print(f"{gray}model top 5 of row 0 {top_tokens(mine, 5)[0]}; prompt end {rows[ks[0]]['model_input'][-60:]!r}; gold {rows[ks[0]]['intermediate']!r}{endc}")

if STAGE == "train":
    cfg_t = dict(lr=1e-3, epochs=3, per_epoch=12000, batch=24, tokens=600, lam=1.0, seed=0, nsel=250, rank=16, arms=",".join(ARMS))
    cfg_t.update({k: type(cfg_t[k])(v) for k, v in (a.split("=") for a in sys.argv[3:])})
    tag, arms = sys.argv[2], cfg_t["arms"].split(",")
    print(f"{cyan}{tag}: {cfg_t}{endc}", flush=True)
    t.manual_seed(cfg_t["seed"])
    random.seed(cfg_t["seed"])
    targets = json.load(open("data/e87rs_targets.json"))
    items = [(q, ids_of(q)) for q in map(json.loads, open("data/e87rs_tr.jsonl"))]
    kind = [q["e55kind"] for q, _ in items]
    KINDS = sorted(set(kind))
    tr = [k for k, (q, _) in enumerate(items) if q["split"] != "sel"]
    sel = []
    for kd in KINDS:
        pool = [k for k, (q, _) in enumerate(items) if q["split"] == "sel" and kind[k] == kd]
        sel += random.Random(kd).sample(pool, min(cfg_t["nsel"], len(pool)))
    print(f"train {len(tr)} rows, {cfg_t['per_epoch']} per epoch; held out {len(sel)} {dict(Counter(kind[k] for k in sel))}", flush=True)
    n_gold, n_opt = max(len(targets[q["id"]]["gold"]) for q, _ in items), max(len(o) for q, _ in items for o in targets[q["id"]]["options"])
    G = t.tensor([targets[q["id"]]["gold"] + [-1] * (n_gold - len(targets[q["id"]]["gold"])) for q, _ in items], device="cuda")
    O = t.tensor([[o + [-1] * (n_opt - len(o)) for o in targets[q["id"]]["options"]] for q, _ in items], device="cuda")
    g = t.tensor([targets[q["id"]]["gold_index"] for q, _ in items], device="cuda")
    R = cfg_t["rank"]
    Ps = {a: {"X": t.randn(len(visits_of(ARMS[a][0])), D, R, device="cuda") / D ** 0.5, "Y": t.zeros(len(visits_of(ARMS[a][0])), R, D, device="cuda"), "z": t.zeros(len(visits_of(ARMS[a][0])), D, device="cuda")} for a in arms}
    for P in Ps.values():
        for p in P.values(): p.requires_grad_(True)
    opt = t.optim.AdamW([p for P in Ps.values() for p in P.values()], lr=cfg_t["lr"], weight_decay=0.0)
    keep_visits = set(JUMP + CODA)

    def pick(L, idx):
        flat = idx.reshape(len(idx), -1)
        return L.gather(-1, flat.clamp(min=0)).masked_fill(flat < 0, -float("inf")).reshape(idx.shape)

    def vote(L, rows):
        """Whether each row's top 10 votes for its gold option [n] (the first top-10 token that is any option's token decides)."""
        top = L.topk(10).indices
        is_opt = (top[:, :, None, None] == O[rows][:, None]).any(-1)  # [n, 10, 5]
        first = is_opt.any(-1).float().argmax(-1)
        v = t.where(is_opt.any(-1).any(-1), is_opt.float().argmax(-1).gather(-1, first[:, None])[:, 0], -1)
        return v == g[rows]

    def has_gold(L, rows):
        return (L.topk(10).indices[:, :, None] == G[rows][:, None]).any(-1).any(-1)

    def evaluate():
        """Per arm: {plain: {kind: [per visit gold-vote rate]}, full_d/full_h/active_d/active_h: {kind: [rate of the donor's / host's gold in the top 10]}} on the held-out rows."""
        acc = {a: defaultdict(list) for a in arms}
        order = []
        with t.no_grad():
            for ks in by_length([len(items[k][1]) for k in sel], 16, cfg_t["tokens"]):
                ks = [sel[k] for k in ks]
                order += ks
                rows = t.tensor(ks, device="cuda")
                got, _, kw = trunk(t.tensor([items[k][1] for k in ks]), keep_visits)
                perm = t.roll(t.arange(len(ks), device="cuda"), -1)
                for a in arms:
                    kd, skip, _ = ARMS[a]
                    res = defaultdict(list)
                    for j, u in enumerate(visits_of(kd)):
                        hs, bs = got[u]
                        res["plain"].append(vote(tail(*at_read(hs, bs, Ps[a], j), u, skip, kw), rows))
                        for mode in ["full", "active"]:
                            if len(ks) > 1:
                                L = tail(*at_read(hs, bs, Ps[a], j, (hs[perm, -1], bs[perm, -1]), mode), u, skip, kw)
                                res[mode + "_d"].append(has_gold(L, rows[perm]).float())
                                res[mode + "_h"].append(has_gold(L, rows).float())
                            else:
                                res[mode + "_d"].append(t.full((1,), float("nan"), device="cuda"))
                                res[mode + "_h"].append(t.full((1,), float("nan"), device="cuda"))
                    for m, v in res.items(): acc[a][m].append(t.stack(v, 1).float())  # [b, n visits]
        kd_arr = np.array([kind[k] for k in order])
        out = {}
        for a in arms:
            ev = {m: t.cat(v).cpu() for m, v in acc[a].items()}
            out[a] = {m: {k: ev[m][t.tensor(kd_arr == k)].nanmean(0).tolist() for k in KINDS} for m in ev}
        return out

    macro = lambda e: t.tensor([e["plain"][k] for k in KINDS]).mean(0)
    show = lambda e: f"plain {np.round(macro(e).tolist(), 3).tolist()} | full swap donor {np.round(np.nanmean([e['full_d'][k] for k in KINDS], 0), 2).tolist()} host {np.round(np.nanmean([e['full_h'][k] for k in KINDS], 0), 2).tolist()} | active donor {np.round(np.nanmean([e['active_d'][k] for k in KINDS], 0), 2).tolist()} host {np.round(np.nanmean([e['active_h'][k] for k in KINDS], 0), 2).tolist()}"

    ev = evaluate()
    best = {a: macro(ev[a]) for a in arms}
    keep = {a: {k: v.detach().clone() for k, v in Ps[a].items()} for a in arms}
    log = {a: [{"epoch": 0, **ev[a]}] for a in arms}
    for a in arms: print(f"{gray}{a} epoch 0 (no edit): {show(ev[a])}{endc}", flush=True)
    json.dump(log, open(f"{OUT}/{tag}_epoch0.json", "w"))
    for epoch in range(1, cfg_t["epochs"] + 1):
        rows_e = random.sample(tr, min(cfg_t["per_epoch"], len(tr)))
        batches = [[rows_e[k] for k in ks] for ks in by_length([len(items[k][1]) for k in rows_e], cfg_t["batch"], cfg_t["tokens"])]
        random.shuffle(batches)
        total, n = defaultdict(float), 0
        for bi, ks in enumerate(pbar(batches, desc=f"epoch {epoch}")):
            with t.no_grad():
                got, _, kw = trunk(t.tensor([items[k][1] for k in ks]), keep_visits)
            rows = t.tensor(ks, device="cuda")
            perm = t.roll(t.arange(len(ks), device="cuda"), -1)
            for a in arms:
                kd, skip, frac = ARMS[a]
                swap = len(ks) > 1 and random.random() < frac
                tgt = rows[perm] if swap else rows
                vs = visits_of(kd)
                for j, u in enumerate(vs):  # one backward per visit: the trunk has no graph and the arms and visits share no parameters, so this is the summed loss's gradient
                    hs, bs = got[u]
                    La = tail(*at_read(hs, bs, Ps[a], j, (hs[perm, -1], bs[perm, -1]) if swap else None), u, skip, kw)
                    per_row = La.logsumexp(-1) - pick(La, G[tgt]).logsumexp(-1)
                    o = pick(La, O[tgt]).logsumexp(-1)
                    per_row = per_row + cfg_t["lam"] * (o.logsumexp(-1) - o.gather(-1, g[tgt][:, None])[:, 0])
                    loss = per_row.mean() / len(vs)
                    loss.backward()
                    total[a] += float(loss) * len(ks)
            opt.step()
            opt.zero_grad()
            n += len(ks)
            if bi % 100 == 0: print(f"{gray}epoch {epoch} step {bi}/{len(batches)} loss " + " ".join(f"{a} {total[a] / n:.3f}" for a in arms) + endc, flush=True)
        ev = evaluate()
        for a in arms:
            sc = macro(ev[a])
            better = sc > best[a]
            for k in Ps[a]: keep[a][k][better] = Ps[a][k].detach()[better]
            best[a] = t.where(better, sc, best[a])
            log[a].append({"epoch": epoch, "loss": total[a] / n, **ev[a]})
            print(f"{a} epoch {epoch}: loss {total[a] / n:.3f}; {show(ev[a])}", flush=True)
            kd, skip, frac = ARMS[a]
            meta = cfg_t | {"arm": a, "kind": kd, "skip23": skip, "swap": frac, "visits": visits_of(kd)}
            save_file({k: v.contiguous() for k, v in keep[a].items()}, f"{OUT}/{tag}-{a}.safetensors", metadata={"cfg": json.dumps(meta)})
            json.dump({"cfg": meta, "log": log[a], "kept": best[a].tolist()}, open(f"{OUT}/{tag}-{a}.json", "w"))
    print(f"{green}{tag}: saved; kept macro score per visit " + "; ".join(f"{a} {np.round(best[a].tolist(), 3).tolist()}" for a in arms) + endc, flush=True)

if STAGE == "read":
    RD = readers(sys.argv[2])
    for s in sys.argv[3:]:
        items = [(q, ids_of(q)) for q in map(json.loads, open(f"data/{s}.jsonl"))]
        outs = {n: {} for n in RD}
        with t.no_grad():
            for ks in pbar(by_length([len(ids) for _, ids in items], 16, 6000), desc=f"read {s}"):
                got, _, kw = trunk(t.tensor([items[k][1] for k in ks]), set(JUMP + CODA))
                for n, (kd, skip, P) in RD.items():
                    for j, u in enumerate(visits_of(kd)):
                        top = top_tokens(tail(*at_read(*got[u], P, j), u, skip, kw))
                        for r, k in enumerate(ks): outs[n].setdefault(items[k][0]["id"], {})[u] = top[r]
        for n, out in outs.items(): json.dump(out, open(f"{OUT}/{s}_{n}_tokens.json", "w"), ensure_ascii=False)
        print(f"{green}{s}: {len(items)} questions read with {list(RD)}{endc}", flush=True)

if STAGE == "swap":
    RD = readers(sys.argv[2])
    nm = lambda x: str(x).strip().lower()
    for s in sys.argv[3:]:
        items = [(q, ids_of(q)) for q in map(json.loads, open(f"data/{s}.jsonl")) if q.get("intermediate") and q.get("answer")]
        index = {q["id"]: k for k, (q, _) in enumerate(items)}
        fam = defaultdict(list)
        for q, _ in items: fam[q["family"], q.get("e55kind")].append(q["id"])
        donor = {}
        for ids in fam.values():
            order = list(ids)
            random.Random(0).shuffle(order)
            qs = {i: items[index[i]][0] for i in order}
            for a, i in enumerate(order):
                donor[i] = next((j for j in order[a + 1:] + order[:a] if nm(qs[j]["intermediate"]) != nm(qs[i]["intermediate"]) and nm(qs[j]["answer"]) != nm(qs[i]["answer"])), None)
        donor = {i: j for i, j in donor.items() if j is not None}
        hosts = [k for k, (q, _) in enumerate(items) if q["id"] in donor]
        with t.no_grad():
            own = {}  # visit -> (active block [n, d], completed blocks [n, nb, d]) of each prompt at its read position, on the CPU
            for ks in by_length([len(ids) for _, ids in items], 16, 6000):
                got, _, _ = trunk(t.tensor([items[k][1] for k in ks]), set(JUMP + CODA))
                for u, (hs, bs) in got.items():
                    if u not in own: own[u] = (t.zeros(len(items), D, dtype=hs.dtype), t.zeros(len(items), bs.shape[-2], D, dtype=bs.dtype))
                    own[u][0][ks], own[u][1][ks] = hs[:, -1].cpu(), bs[:, -1].cpu()
            outs = {n: {"full": {}, "active": {}} for n in RD}
            for ks in pbar(by_length([len(items[k][1]) for k in hosts], 16, 6000), desc=f"swap {s}"):
                ks = [hosts[k] for k in ks]
                got, _, kw = trunk(t.tensor([items[k][1] for k in ks]), set(JUMP + CODA))
                dk = [index[donor[items[k][0]["id"]]] for k in ks]
                for n, (kd, skip, P) in RD.items():
                    for j, u in enumerate(visits_of(kd)):
                        src = (own[u][0][dk].cuda(), own[u][1][dk].cuda())
                        for mode in ["full", "active"]:
                            top = top_tokens(tail(*at_read(*got[u], P, j, src, mode), u, skip, kw))
                            for r, k in enumerate(ks): outs[n][mode].setdefault(items[k][0]["id"], {})[u] = top[r]
        qs = {items[k][0]["id"]: items[k][0] for k in hosts}
        for n, out in outs.items():
            json.dump({"donor": donor} | out, open(f"{OUT}/{s}_{n}_swap.json", "w"), ensure_ascii=False)
            for mode in ["full", "active"]:
                vs = visits_of(RD[n][0])
                d = [np.mean([any(nm(w) == nm(qs[donor[i]]["intermediate"]) for w in out[mode][i][u]) for i in qs]) for u in vs]
                h = [np.mean([any(nm(w) == nm(qs[i]["intermediate"]) for w in out[mode][i][u]) for i in qs]) for u in vs]
                print(f"{cyan}{s} {n} {mode} swap, intermediate in top 10 (exact) per visit {vs}: donor {np.round(d, 2).tolist()} host {np.round(h, 2).tolist()}{endc}", flush=True)
