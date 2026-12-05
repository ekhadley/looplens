import random
import sys

import torch as t
from safetensors.torch import load_file, save_file

from mechtools import *

from box_utils import load_model

# E101: E98's trainer (e98_box_restart.py) for leave-kinds-out runs, on data/e101_tr.jsonl (e101_data.py). drop=<kinds> leaves kinds of row out of training and out of the epoch choice,
# but their held-out rows are still scored every epoch, as are the kinds named x-<family>, which no run trains on. The epoch kept per visit is the best mean over the trained kinds.
# Other options as E98's: init=<reader> starts from runs/restart/<reader>.safetensors; sub=<n> trains each epoch on every dplan and plan row and n other rows drawn at random. The rest is E55's:
# one general restart reader (rs-gen) at visits 37-41, trained on every kind of the training file, beside the specialists rs-plain (E26) and rs-a2 (E29).
# From the repo root on a box with the weights:
#   python e98_box_restart.py train <name> [key=value ...]   train readers at all five visits at once; ranks=16,64 trains one arm per rank on the same batches in one forward pass
#                                                             (copies of the batch per arm and visit), saved as runs/restart/<name>-r<rank>.safetensors; bal=1 samples every kind
#                                                             equally each epoch (with replacement for small kinds) instead of in proportion to its rows, and with rows=<n> an epoch is n rows whatever the number of kinds
#   python e98_box_restart.py read <names> <set> ...          top 10 of each reader (comma-separated names of runs/restart/<name>.safetensors, or "model" for no edit) at 37-41 on
#                                                             data/<set>.jsonl -> runs/restart/<set>_<name>_tokens.json {id: {visit: top 10}}. Set e55sel is the held-out rows of e55tr.
#   python e98_box_restart.py swap <names> <set> ...          the swap test: the state entering the visit at the read position comes from a donor of the same family (and e55 kind),
#                                                             whose intermediate and answer differ from the host's -> runs/restart/<set>_<name>_swap.json {"donor", "tokens"}
# The construction is box_restart.py's (mingly's restart map): h' = rms(h) (x + x X Y + z), x = h / rms(h), on the state entering visit v at the read position, applied as a forward hook
# on the output of visit v - 1; the model runs on and the readout is its final logits. The read position is v5's: a chat prompt's appended <|content_text|>, plain text's last token.

STAGE = sys.argv[1]
OUT = "runs/restart"
os.makedirs(OUT, exist_ok=True)
VISITS = [int(v) for v in os.environ.get("VISITS", "37,38,39,40,41").split(",")]  # the visits a reader is trained and read at
CT = "<|content_text|>"
model, llm, tok = load_model()
D = llm.config.hidden_size
nv = len(VISITS)
TRAIN = os.environ.get("TRAIN", "e101")
NEW_KINDS = ("dplan", "plan")  # the kinds of row that sub= keeps whole each epoch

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
    """Token ids as read: a chat prompt that stops at <|message_model|> gets <|content_text|> appended (e55tr's rows already have it)."""
    return tok(q["model_input"] + CT * q["model_input"].endswith("<|message_model|>"), add_special_tokens=False)["input_ids"]

def load_set(s):
    if s == "e55sel":
        return [(q, ids_of(q)) for q in map(json.loads, open(f"data/{TRAIN}_tr.jsonl")) if q["split"] == "sel"]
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

def copies(P, b, srcs=None):
    """Hooks for a batch of b prompts repeated nv times: copy k is edited at VISITS[k] (no edit if P is None), with its state first replaced by srcs[k] [b, d] if given."""
    def f(k):
        def fn(o):
            o = o.clone()
            h = o[k * b:(k + 1) * b, -1] if srcs is None else srcs[k]
            o[k * b:(k + 1) * b, -1] = h if P is None else edit(P, k, h)
            return o
        return fn
    return {v - 1: f(k) for k, v in enumerate(VISITS)}

if STAGE == "train":
    cfg = dict(ranks="16", lr=1e-3, epochs=2, batch=24, tokens=600, lam=1.0, bal=0, rows=0, seed=0, nsel=400, init="", sub=0, drop="")  # tokens: at most this many prompt tokens per batch (per copy)
    cfg.update({k: type(cfg[k])(v) for k, v in (a.split("=") for a in sys.argv[3:])})
    name = sys.argv[2]
    ranks = [int(r) for r in cfg["ranks"].split(",")]
    na = len(ranks)
    print(f"{cyan}{name}: {cfg}{endc}", flush=True)
    t.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    targets = json.load(open(f"data/{TRAIN}_targets.json"))
    items = [(q, ids_of(q)) for q in map(json.loads, open(f"data/{TRAIN}_tr.jsonl"))]
    kind = [q["e55kind"] for q, _ in items]
    KINDS = sorted(set(kind))
    TRAINED = [kd for kd in KINDS if kd not in cfg["drop"].split(",") and not kd.startswith("x-")]
    tr = [k for k, (q, _) in enumerate(items) if q["split"] != "sel" and kind[k] in TRAINED]
    sel = []  # at most nsel held-out rows per kind, a fixed sample
    for kd in KINDS:
        pool = [k for k, (q, _) in enumerate(items) if q["split"] == "sel" and kind[k] == kd]
        sel += random.Random(kd).sample(pool, min(cfg["nsel"], len(pool)))
    print(f"trained kinds {TRAINED}; train {len(tr)} {dict(Counter(kind[k] for k in tr))}; held out {len(sel)} {dict(Counter(kind[k] for k in sel))}", flush=True)
    n_gold, n_opt = max(len(targets[q["id"]]["gold"]) for q, _ in items), max(len(o) for q, _ in items for o in targets[q["id"]]["options"])
    G = t.tensor([targets[q["id"]]["gold"] + [-1] * (n_gold - len(targets[q["id"]]["gold"])) for q, _ in items], device="cuda")
    O = t.tensor([[o + [-1] * (n_opt - len(o)) for o in targets[q["id"]]["options"]] for q, _ in items], device="cuda")
    g = t.tensor([targets[q["id"]]["gold_index"] for q, _ in items], device="cuda")
    Ps = [{"X": (t.randn(nv, D, r, device="cuda") / D ** 0.5), "Y": t.zeros(nv, r, D, device="cuda"), "z": t.zeros(nv, D, device="cuda")} for r in ranks]
    if cfg["init"]: Ps = [{k: v.cuda().float() for k, v in load_file(f"{OUT}/{cfg['init']}.safetensors").items()}]
    for P in Ps:
        for p in P.values(): p.requires_grad_(True)
    opt = t.optim.AdamW([p for P in Ps for p in P.values()], lr=cfg["lr"], weight_decay=0.0)

    def pick(L, idx):
        """L [n, vocab], idx [n, ...] token ids with -1 padding: the logits at idx, -inf at padding."""
        flat = idx.reshape(len(idx), -1)
        return L.gather(-1, flat.clamp(min=0)).masked_fill(flat < 0, -float("inf")).reshape(idx.shape)

    def forward(Ps, ks, swap, grad):
        """Logits [na * nv * b, vocab]: the batch copied once per (arm, visit), copy (a, k) edited by arm a at VISITS[k]. With swap, each row's state comes from the next row of the batch."""
        ids = t.tensor([items[k][1] for k in ks]).repeat(na * nv, 1)
        b = len(ks)
        perm = t.roll(t.arange(b), -1) if swap else t.arange(b)
        def f(k):
            def fn(o):
                o = o.clone()
                for a, P in enumerate(Ps):
                    rows = slice((a * nv + k) * b, (a * nv + k + 1) * b)
                    o[rows, -1] = edit(P, k, o[rows, -1][perm])
                return o
            return fn
        return run(ids, {v - 1: f(k) for k, v in enumerate(VISITS)}, grad=grad), perm

    def evaluate(Ps):
        """Per arm, on the held-out rows: [n, nv] whether the readout votes for the gold option, and on swapped batches whether its top 10 holds a gold token of the donor or of the host."""
        out, order = [defaultdict(list) for _ in Ps], []
        for ks in by_length([len(items[k][1]) for k in sel], 16, cfg["tokens"]):
            ks = [sel[k] for k in ks]
            order += ks
            for mode in ["plain", "swap"]:
                L, perm = forward(Ps, ks, mode == "swap" and len(ks) > 1, grad=False)
                for a in range(na):
                    top = L[a * nv * len(ks):(a + 1) * nv * len(ks)].topk(10).indices.view(nv, len(ks), 10).transpose(0, 1)  # [b, nv, 10]
                    has = lambda rows: (top[:, :, :, None] == G[rows][:, None, None]).any(-1).any(-1)
                    if mode == "plain":
                        is_opt = (top[:, :, :, None, None] == O[ks][:, None, None]).any(-1)  # [b, nv, 10, 5]
                        first = is_opt.any(-1).float().argmax(-1)
                        vote = t.where(is_opt.any(-1).any(-1), is_opt.float().argmax(-1).gather(-1, first[..., None])[..., 0], -1)
                        out[a]["plain"].append(vote == g[ks][:, None])
                    else:
                        out[a]["donor"].append(has(t.tensor(ks, device="cuda")[perm.cuda()]) if len(ks) > 1 else t.full((1, nv), float("nan"), device="cuda"))
                        out[a]["host"].append(has(t.tensor(ks, device="cuda")) if len(ks) > 1 else t.full((1, nv), float("nan"), device="cuda"))
        kd = np.array([kind[k] for k in order])
        res = []
        for a in range(na):
            ev = {m: t.cat(v).float().cpu() for m, v in out[a].items()}
            res.append({m: {k: ev[m][t.tensor(kd == k)].nanmean(0).tolist() for k in KINDS} for m in ev})
        return res

    macro = lambda e: t.tensor([e["plain"][k] for k in TRAINED]).mean(0)  # [nv]: the mean over the trained kinds of the held-out gold-vote rate
    show = lambda e: " | ".join(f"{k} {np.round(e['plain'][k], 2).tolist()} (swap d/h {e['donor'][k][0]:.2f}/{e['host'][k][0]:.2f})" for k in KINDS)

    # the identity check: a zero map gives the unedited model's logits, up to the kernels' run-to-run noise
    ks = [tr[k] for k in by_length([len(items[k][1]) for k in tr], 4)[0]]
    with t.no_grad():
        ids = t.tensor([items[k][1] for k in ks]).repeat(na * nv, 1)
        L0, L0b = run(ids, {}), run(ids, {})
        Z = [{"X": P["X"], "Y": t.zeros_like(P["Y"]), "z": t.zeros_like(P["z"])} for P in Ps]
        L1, _ = forward(Z, ks, False, grad=False)
    noise, diff = float((L0 - L0b).abs().max()), float((L0 - L1).abs().max())
    assert diff <= noise, f"the zero map changes the logits by {diff}, run-to-run noise {noise}"
    print(f"{green}identity check passed: zero map {diff}, run-to-run {noise}{endc}", flush=True)
    big = [tr[k] for k in max(by_length([len(items[k][1]) for k in tr], cfg["batch"], cfg["tokens"]), key=lambda ks: len(ks) * len(items[tr[ks[0]]][1]))]  # the largest training batch, so that a run that does not fit fails here
    forward(Ps, big, False, grad=True)[0].logsumexp(-1).sum().backward()
    print(f"largest batch: {len(big)} prompts of {len(items[big[0]][1])} tokens in {na * nv} copies, peak {t.cuda.max_memory_allocated() / 2 ** 30:.1f} GB", flush=True)

    ev = evaluate(Ps)
    best = [macro(e) for e in ev]
    keep = [{k: v.detach().clone() for k, v in P.items()} for P in Ps]
    log = [[{"epoch": 0, **e}] for e in ev]
    for a in range(na): print(f"{gray}r{ranks[a]} epoch 0 (no edit), held out: {show(ev[a])}{endc}", flush=True)
    for epoch in range(1, cfg["epochs"] + 1):
        if cfg["bal"]:  # every kind equally often: rows / kinds rows of each (rows=0: len(tr) / kinds), drawn with replacement where a kind has fewer
            per = {kd: [k for k in tr if kind[k] == kd] for kd in TRAINED}
            m = (cfg["rows"] or len(tr)) // len(TRAINED)
            rows = [k for kd in TRAINED for k in (random.sample(per[kd], m) if len(per[kd]) >= m else random.choices(per[kd], k=m))]
        else:
            rows = [k for k in tr if kind[k] in NEW_KINDS] + random.sample([k for k in tr if kind[k] not in NEW_KINDS], cfg["sub"]) if cfg["sub"] else list(tr)
        batches = [[rows[k] for k in ks] for ks in by_length([len(items[k][1]) for k in rows], cfg["batch"], cfg["tokens"])]
        random.shuffle(batches)
        total, n = 0.0, 0
        for bi, ks in enumerate(pbar(batches, desc=f"epoch {epoch}")):
            L, _ = forward(Ps, ks, False, grad=True)
            tgt = t.tensor(ks, device="cuda").repeat(nv)
            loss = 0
            for a in range(na):
                La = L[a * nv * len(ks):(a + 1) * nv * len(ks)]
                per_row = La.logsumexp(-1) - pick(La, G[tgt]).logsumexp(-1)
                o = pick(La, O[tgt]).logsumexp(-1)
                per_row = per_row + cfg["lam"] * (o.logsumexp(-1) - o.gather(-1, g[tgt][:, None])[:, 0])
                loss = loss + per_row.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, n = total + float(loss) / na * len(ks), n + len(ks)
            if bi % 200 == 0: print(f"{gray}epoch {epoch} step {bi}/{len(batches)} loss {float(loss) / na:.3f}{endc}", flush=True)
        ev = evaluate(Ps)
        for a in range(na):
            sc = macro(ev[a])
            better = sc > best[a]
            for k in Ps[a]: keep[a][k][better] = Ps[a][k].detach()[better]
            best[a] = t.where(better, sc, best[a])
            log[a].append({"epoch": epoch, "loss": total / n, **ev[a]})
            print(f"r{ranks[a]} epoch {epoch}: loss {total / n:.3f}; macro per visit {np.round(sc.tolist(), 3).tolist()}; held out: {show(ev[a])}", flush=True)
        for a, r in enumerate(ranks):  # saved after every epoch, so a killed run keeps its best maps so far
            save_file({k: v.contiguous() for k, v in keep[a].items()}, f"{OUT}/{name}-r{r}.safetensors", metadata={"cfg": json.dumps(cfg | {"rank": r}), "visits": json.dumps(VISITS)})
            json.dump({"cfg": cfg | {"rank": r}, "log": log[a], "kept": best[a].tolist()}, open(f"{OUT}/{name}-r{r}.json", "w"))
    print(f"{green}{name}: saved; kept macro score per visit " + "; ".join(f"r{r} {np.round(best[a].tolist(), 3).tolist()}" for a, r in enumerate(ranks)) + endc, flush=True)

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
            json.dump(out, open(f"{OUT}/{s}_{n}_tokens.json", "w"), ensure_ascii=False)
        print(f"{green}{s}: {len(items)} questions read with {list(R)}{endc}", flush=True)

if STAGE == "swap":
    R = readers(sys.argv[2])
    nm = lambda x: str(x).strip().lower()
    for s in sys.argv[3:]:
        items = load_set(s)
        index = {q["id"]: k for k, (q, _) in enumerate(items)}
        fam = defaultdict(list)
        for q, _ in items: fam[q["family"], q.get("e55kind")].append(q["id"])
        donor = {}  # within a family: the next question of a shuffled order whose intermediate and answer both differ from the host's
        for ids in fam.values():
            order = list(ids)
            random.Random(0).shuffle(order)
            qs = {i: items[index[i]][0] for i in order}
            for a, i in enumerate(order):
                donor[i] = next(j for j in order[a + 1:] + order[:a] if nm(qs[j]["intermediate"]) != nm(qs[i]["intermediate"]) and nm(qs[j]["answer"]) != nm(qs[i]["answer"]))
        with t.no_grad():
            states = t.zeros(len(items), nv, D, dtype=t.bfloat16, device="cuda")  # each prompt's own state entering each visit at the read position
            for ks in by_length([len(ids) for _, ids in items], 16):
                got = {}
                def keep(u):
                    def f(o):
                        got[u] = o[:, -1].clone()
                        return o
                    return f
                run(t.tensor([items[k][1] for k in ks]), {v - 1: keep(v - 1) for v in VISITS})
                states[ks] = t.stack([got[v - 1] for v in VISITS], 1)
            outs = {n: {} for n in R}
            for ks in pbar(by_length([len(ids) for _, ids in items], 16), desc=f"swap {s}"):
                b, ids = len(ks), t.tensor([items[k][1] for k in ks]).repeat(nv, 1)
                src = states[[index[donor[items[k][0]["id"]]] for k in ks]]  # [b, nv, d]
                for n, P in R.items():
                    top = top_tokens(run(ids, copies(P, b, [src[:, kv] for kv in range(nv)])))
                    for kv, v in enumerate(VISITS):
                        for j, k in enumerate(ks):
                            outs[n].setdefault(items[k][0]["id"], {})[v] = top[kv * b + j]
        for n, out in outs.items():
            json.dump({"donor": donor, "tokens": out}, open(f"{OUT}/{s}_{n}_swap.json", "w"), ensure_ascii=False)
            qs = {q["id"]: q for q, _ in items}
            d = np.mean([any(nm(w) == nm(qs[donor[i]]["intermediate"]) for w in out[i][39]) for i in qs])
            h = np.mean([any(nm(w) == nm(qs[i]["intermediate"]) for w in out[i][39]) for i in qs])
            print(f"{cyan}{s} {n} swap at 39 (exact match): donor {d:.2f} host {h:.2f}{endc}", flush=True)
