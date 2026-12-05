import random
import sys

import torch as t
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file

from mechtools import *

from box_utils import load_model

# E26, box side: restart readers at visits 37-41 for two-hop bridges, and swap tests. From the repo root on a box with the weights:
#   python box_restart.py train <name> [key=value ...]   train the readers at all five visits at once (keys: cfg below; swap=1 trains on swapped states in half the batches;
#                                                         data=a2 trains on the first step of two-step arithmetic, data/e29tr.jsonl from e29_rsa2.py, as E29)
#   python box_restart.py eval <name> [set ...]           read local two-hop (data/e22_hop.jsonl, data/e22_hops.jsonl) or the sets given with the readers, and run the swap test on them
#   python box_restart.py eval model                      the same with no edit (the model's own output), as a control
#   python box_restart.py downstream                      swap the state entering visit 36, 41 or 42 from a donor prompt, read the v2 general lens at 43-47
# A restart reader edits the state entering visit v (the active block, at the last token) as mingly's restart maps do, h' = rms(h) (x + x X Y + z) with x = h / rms(h),
# lets the model run on from there, and reads the model's final logits. The edit is a forward hook on the output of visit v - 1, which is the state entering v. Hooking the
# output, not the next layer's input, matters at a block boundary: the text model appends its own copy of that state to the completed blocks.
# The swap test (mingly's): the active block at the last token entering visit v is taken from a donor prompt and put into the host prompt's forward pass; the host keeps its
# prompt, its other positions and its completed blocks. A reader that reads the state names the donor's bridge; one that recomputes from the context names the host's.

STAGE = sys.argv[1]
OUT = "runs/restart"
os.makedirs(OUT, exist_ok=True)
VISITS = [37, 38, 39, 40, 41]
SPACE = 220  # the tokenizer's lone ' ', the last token of a prompt that ends in a trailing space
TRAIN_SETS = ["train", "v2a", "v2b", "v2c", "v2h"]
TEST_SETS = ["e22_hop", "e22_hops"]  # local two-hop (data/clean.jsonl's 450) as clean.jsonl has them, and with the trailing space (E22, space_c.py build)
model, llm, tok = load_model()
D = llm.config.hidden_size

def address(v):
    """Visit 0-47 -> (layer, pass)."""
    return (v, 0) if v < 6 else (6 + (v - 6) % 12, (v - 6) // 12) if v < 42 else (v - 24, 0)

def run(ids, fns, grad=False):
    """The model's final logits at the last token [b, vocab] (float, soft-capped) for ids [b, seq], with fns {visit u: f(output) -> output} applied to the output of visit u."""
    calls, handles = defaultdict(int), []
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

def capture(ids, visits):
    """The output of each visit u in visits (the state entering u + 1) at the last token, for ids [b, seq]: [b, len(visits), d]."""
    got = {}
    def keep(u):
        def f(o):
            got[u] = o[:, -1].clone()
            return o
        return f
    run(ids, {u: keep(u) for u in visits})
    return t.stack([got[u] for u in visits], 1)

def edit(P, k, h):
    """Restart map k applied to states h [n, d]: h + rms(h) (x X + ... ) as in mingly's card. Returns bf16."""
    x = h.float()
    s = x.pow(2).mean(-1, keepdim=True).sqrt()
    return (x + s * ((x / s) @ P["X"][k] @ P["Y"][k] + P["z"][k])).to(h.dtype)

def rows_of(name, ending):
    """The plain-text two-hop or two-step arithmetic questions of data/<name>.jsonl, with the ending appended: [(row, ids)]."""
    out = []
    for q in map(json.loads, open(f"data/{name}.jsonl")):
        if not (q.get("group") in ("hop", "arith2") or q["family"] == "multihop" or q["family"].startswith("arith2")) or q["model_input"].endswith("<|message_model|>"): continue
        ids = tok(q["model_input"] + ending, add_special_tokens=False)["input_ids"]
        if ending:
            assert ids[-1] == SPACE and ids[:-1] == tok(q["model_input"], add_special_tokens=False)["input_ids"], q["id"]
        out.append((q, ids))
    return out

def by_length(items, batch):
    """Batches of item indices whose token ids have one length, so nothing is padded."""
    groups = defaultdict(list)
    for k, (_, ids) in enumerate(items): groups[len(ids)].append(k)
    return [ks[i:i + batch] for ks in groups.values() for i in range(0, len(ks), batch)]

def top_tokens(logits, k=10):
    return [[tok.decode([j]) for j in row] for row in logits.float().topk(k).indices.tolist()]

def pairs(qs):
    """A donor for each host: the next question in a fixed shuffled order whose bridge and answer both differ from the host's."""
    order = list(qs)
    random.Random(0).shuffle(order)
    nm = lambda x: str(x).strip().lower()
    out = {}
    for a, i in enumerate(order):
        out[i] = next(j for j in order[a + 1:] + order[:a] if nm(qs[j]["intermediate"]) != nm(qs[i]["intermediate"]) and nm(qs[j]["answer"]) != nm(qs[i]["answer"]))
    return out

if STAGE == "train":
    cfg = dict(rank=16, lr=1e-3, epochs=6, batch=24, lam=1.0, swap=0, seed=0, data="hop")
    cfg.update({k: type(cfg[k])(v) for k, v in (a.split("=") for a in sys.argv[3:])})
    name = sys.argv[2]
    print(f"{cyan}{name}: {cfg}{endc}", flush=True)
    t.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    if cfg["data"] == "a2":  # the first step of two-step arithmetic; each row's model_input already ends as its render does
        targets = json.load(open("data/e31_targets.json"))
        items = [(q, ids) for q, ids in rows_of("e29tr", "") if targets[q["id"]]["gold"]]
    else:
        targets = json.load(open("data/sup_targets2.json"))  # id -> {"gold": token ids, "options": [token ids] * 5, "gold_index"}
        items = [(q, ids) for s in TRAIN_SETS for e in ("", " ") for q, ids in rows_of(s, e) if q["id"] in targets and targets[q["id"]]["gold"]]
    tr = [k for k, (q, _) in enumerate(items) if q.get("split", "train") != "sel"]
    sel = [k for k, (q, _) in enumerate(items) if q.get("split") == "sel"]
    print(f"train {len(tr)}, held out {len(sel)} (both endings)", flush=True)
    n_gold, n_opt = max(len(targets[q["id"]]["gold"]) for q, _ in items), max(len(o) for q, _ in items for o in targets[q["id"]]["options"])
    G = t.tensor([targets[q["id"]]["gold"] + [-1] * (n_gold - len(targets[q["id"]]["gold"])) for q, _ in items], device="cuda")
    O = t.tensor([[o + [-1] * (n_opt - len(o)) for o in targets[q["id"]]["options"]] for q, _ in items], device="cuda")
    g = t.tensor([targets[q["id"]]["gold_index"] for q, _ in items], device="cuda")
    nv, r = len(VISITS), cfg["rank"]
    P = {"X": (t.randn(nv, D, r, device="cuda") / D ** 0.5), "Y": t.zeros(nv, r, D, device="cuda"), "z": t.zeros(nv, D, device="cuda")}
    for p in P.values(): p.requires_grad_(True)
    opt = t.optim.AdamW(list(P.values()), lr=cfg["lr"], weight_decay=0.0)

    def pick(L, idx):
        """L [n, vocab], idx [n, ...] token ids with -1 padding: the logits at idx, -inf at padding."""
        flat = idx.reshape(len(idx), -1)
        return L.gather(-1, flat.clamp(min=0)).masked_fill(flat < 0, -float("inf")).reshape(idx.shape)

    def forward(P, ks, swap, grad):
        """Logits [nv * b, vocab] for the batch's prompts copied once per visit: copy k is edited at VISITS[k]. With swap, each row's state comes from the next row of the batch."""
        ids = t.tensor([items[k][1] for k in ks]).repeat(nv, 1)
        b = len(ks)
        perm = t.roll(t.arange(b), -1) if swap else t.arange(b)
        def f(k):
            def fn(o):
                o = o.clone()
                o[k * b:(k + 1) * b, -1] = edit(P, k, o[k * b:(k + 1) * b, -1][perm])
                return o
            return fn
        return run(ids, {v - 1: f(k) for k, v in enumerate(VISITS)}, grad=grad), perm

    def evaluate(P):
        """On the held-out questions, per visit: whether the plain readout votes for the gold option (the first of its top 10 tokens that is an option's token), and on swapped
        batches whether the readout's top 10 holds a token of the donor's bridge or of the host's. [n, nv] each."""
        out = defaultdict(list)
        for ks in by_length([items[k] for k in sel], 16):
            ks = [sel[k] for k in ks]
            for mode in (["plain", "swap"] if len(ks) > 1 else ["plain"]):
                L, perm = forward(P, ks, mode == "swap", grad=False)
                top = L.topk(10).indices.view(nv, len(ks), 10).transpose(0, 1)  # [b, nv, 10]
                has = lambda rows: (top[:, :, :, None] == G[rows][:, None, None]).any(-1).any(-1)  # [b, nv]: a token of that row's gold among the top 10
                if mode == "plain":
                    is_opt = (top[:, :, :, None, None] == O[ks][:, None, None]).any(-1)  # [b, nv, 10, 5]
                    first = is_opt.any(-1).float().argmax(-1)
                    vote = t.where(is_opt.any(-1).any(-1), is_opt.float().argmax(-1).gather(-1, first[..., None])[..., 0], -1)
                    out["plain"].append(vote == g[ks][:, None])
                else:
                    out["donor"].append(has(t.tensor(ks, device="cuda")[perm.cuda()]))
                    out["host"].append(has(t.tensor(ks, device="cuda")))
        return {k: t.cat(v).float().mean(0) for k, v in out.items()}

    # the identity check: a map that is zero changes nothing, so a run with it gives the unedited model's logits, up to the run-to-run noise of the kernels
    ks = by_length([items[k] for k in tr], 4)[0]
    with t.no_grad():
        ids = t.tensor([items[tr[k]][1] for k in ks]).repeat(nv, 1)
        L0, L0b = run(ids, {}), run(ids, {})
        Z = {"X": P["X"], "Y": t.zeros_like(P["Y"]), "z": t.zeros_like(P["z"])}
        L1, _ = forward(Z, [tr[k] for k in ks], False, grad=False)
    noise, diff = float((L0 - L0b).abs().max()), float((L0 - L1).abs().max())
    assert diff <= noise, f"the zero map changes the logits by {diff}, run-to-run noise {noise}"
    print(f"{green}identity check passed: zero map {diff}, run-to-run {noise}{endc}", flush=True)

    select = lambda ev: (ev["plain"] + ev["donor"]) / 2 if cfg["swap"] else ev["plain"]  # the swap-trained reader is chosen on its 50/50 objective: gold votes and following the donor
    ev = evaluate(P)
    best, keep = select(ev), {k: v.detach().clone() for k, v in P.items()}
    show = lambda ev: " ".join(f"{k} {[round(x, 3) for x in v.tolist()]}" for k, v in ev.items())
    log = [{"epoch": 0, **{k: v.tolist() for k, v in ev.items()}}]
    print(f"{gray}epoch 0 (no edit), held out per visit: {show(ev)}{endc}", flush=True)
    for epoch in range(1, cfg["epochs"] + 1):
        batches = by_length([items[k] for k in tr], cfg["batch"])
        random.shuffle(batches)
        total, n = 0.0, 0
        for bi, ks in enumerate(pbar(batches, desc=f"epoch {epoch}")):
            ks = [tr[k] for k in ks]
            swap = bool(cfg["swap"]) and len(ks) > 1 and bi % 2 == 0
            L, perm = forward(P, ks, swap, grad=True)
            tgt = t.tensor(ks, device="cuda")[perm.cuda()].repeat(nv)  # the row whose bridge is the target: the donor's on a swapped batch
            per = L.logsumexp(-1) - pick(L, G[tgt]).logsumexp(-1)
            if cfg["lam"]:
                o = pick(L, O[tgt]).logsumexp(-1)  # [n, 5]: each option scored by its tokens
                per = per + cfg["lam"] * (o.logsumexp(-1) - o.gather(-1, g[tgt][:, None])[:, 0])
            loss = per.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, n = total + float(loss) * len(ks), n + len(ks)
        ev = evaluate(P)
        better = select(ev) > best
        for k in P: keep[k][better] = P[k].detach()[better]
        best = t.where(better, select(ev), best)
        log.append({"epoch": epoch, "loss": total / n, **{k: v.tolist() for k, v in ev.items()}})
        print(f"epoch {epoch}: loss {total / n:.3f}; held out per visit: {show(ev)}", flush=True)
    save_file({k: v.contiguous() for k, v in keep.items()}, f"{OUT}/{name}.safetensors", metadata={"cfg": json.dumps(cfg), "visits": json.dumps(VISITS)})
    json.dump({"cfg": cfg, "log": log, "kept": best.tolist()}, open(f"{OUT}/{name}.json", "w"))
    print(f"{green}{name}: saved; kept selection score per visit {[round(x, 3) for x in best.tolist()]}{endc}", flush=True)

if STAGE == "eval":  # top 10 of the restart readouts on local two-hop, plain and in the swap test. name "model" is no edit at all.
    name = sys.argv[2]
    P = None if name == "model" else {k: v.cuda() for k, v in load_file(f"{OUT}/{name}.safetensors").items()}
    for s in sys.argv[3:] or TEST_SETS:
        items = [(q, ids) for q, ids in rows_of(s, "")]  # the endings are already in the file's model_input
        qs = {q["id"]: q for q, _ in items}
        donor = pairs(qs)
        index = {q["id"]: k for k, (q, _) in enumerate(items)}
        with t.no_grad():
            states = t.zeros(len(items), len(VISITS), D, dtype=t.bfloat16, device="cuda")  # each prompt's own state entering each visit
            for ks in by_length(items, 32):
                states[ks] = capture(t.tensor([items[k][1] for k in ks]), [v - 1 for v in VISITS])
            plain, swapped = {}, {}
            for ks in pbar(by_length(items, 16), desc=f"eval {name} {s}"):
                ids = t.tensor([items[k][1] for k in ks])
                for kv, v in enumerate(VISITS):
                    for mode, out in [("plain", plain), ("swap", swapped)]:
                        src = states[ks, kv] if mode == "plain" else states[[index[donor[items[k][0]["id"]]] for k in ks], kv]
                        def fn(o, src=src):
                            o = o.clone()
                            o[:, -1] = src if P is None else edit(P, kv, src)
                            return o
                        for k, row in zip(ks, top_tokens(run(ids, {v - 1: fn}))):
                            out.setdefault(items[k][0]["id"], {})[v] = row
        json.dump(plain, open(f"{OUT}/{s}_{name}_tokens.json", "w"), ensure_ascii=False)
        json.dump({"donor": donor, "tokens": swapped}, open(f"{OUT}/{s}_{name}_swap.json", "w"), ensure_ascii=False)
        nm = lambda x: str(x).strip().lower()
        for v in VISITS:
            own = np.mean([any(nm(w) == nm(qs[i]["intermediate"]) for w in plain[i][v]) for i in qs])
            d = np.mean([any(nm(w) == nm(qs[donor[i]]["intermediate"]) for w in swapped[i][v]) for i in qs])
            h = np.mean([any(nm(w) == nm(qs[i]["intermediate"]) for w in swapped[i][v]) for i in qs])
            print(f"{cyan}{name} {s} visit {v}: names its own bridge {own:.2f}; swapped: names the donor's bridge {d:.2f}, the host's {h:.2f}{endc}", flush=True)

if STAGE == "downstream":  # the v2 general lens (gen2-L-a1, fp16 in the entry's file) at its plain-text visits, with no swap and after the state entering 36, 41 or 42 is swapped in from a donor
    W = load_file(hf_hub_download("eekay/looplens-sup", "v2-routed/lens.safetensors", token=os.environ["HF_TOKEN"]), device="cuda")
    READ = [12, 24, 36, 43, 44, 45, 46, 47]  # the v2 entry's plain-text route; with no swap these are its readouts
    SITES = [36, 41, 42]
    def gen_lens(h, v):
        """unembed(alpha norm(h) + B A rms(h) + b) for states h [n, d] entering visit v, as submission_v2/lenses.py."""
        A, B, b, alpha = (W[f"gen.v{v}.{k}"].float() for k in ("A", "B", "b", "alpha"))
        x = h.float()
        rms = x * x.pow(2).mean(-1, keepdim=True).rsqrt()
        return model.lm_head((alpha * llm.norm(h).float() + rms @ A.T @ B.T + b).to(h.dtype))
    for s in TEST_SETS:
        items = rows_of(s, "")
        qs = {q["id"]: q for q, _ in items}
        donor = pairs(qs)
        index = {q["id"]: k for k, (q, _) in enumerate(items)}
        out = {}
        with t.no_grad():
            site_states = t.zeros(len(items), len(SITES), D, dtype=t.bfloat16, device="cuda")
            for ks in by_length(items, 32):
                site_states[ks] = capture(t.tensor([items[k][1] for k in ks]), [u - 1 for u in SITES])
            for ks in pbar(by_length(items, 16), desc=f"downstream {s}"):
                ids = t.tensor([items[k][1] for k in ks])
                for ksite, site in enumerate([None, *SITES]):
                    got = {}
                    src = None if site is None else site_states[[index[donor[items[k][0]["id"]]] for k in ks], ksite - 1]
                    def at(u, src):
                        """The hook on the output of visit u - 1 (the state entering u): put the donor's state in if u is the swap site, then keep it if u is read."""
                        def f(o):
                            if u == site:
                                o = o.clone()
                                o[:, -1] = src
                            if u in READ:
                                got[u] = o[:, -1].clone()
                            return o
                        return f
                    fns = {u - 1: at(u, src) for u in sorted(set(READ) | ({site} if site else set()))}
                    L = run(ids, fns)
                    for j, k in enumerate(ks):
                        row = out.setdefault(items[k][0]["id"], {}).setdefault(str(site), {})
                        for v in READ:
                            row[v] = top_tokens(gen_lens(got[v][j:j + 1], v))[0]
                        row["model"] = top_tokens(L[j:j + 1])[0]
        json.dump({"donor": donor, "tokens": out}, open(f"{OUT}/{s}_downstream.json", "w"), ensure_ascii=False)
        nm = lambda x: str(x).strip().lower()
        for site in ["None", *map(str, SITES)]:
            for v in [*READ, "model"]:
                d = np.mean([any(nm(w) == nm(qs[donor[i]]["intermediate"]) for w in out[i][site][v]) for i in qs])
                h = np.mean([any(nm(w) == nm(qs[i]["intermediate"]) for w in out[i][site][v]) for i in qs])
                da = np.mean([any(nm(w) == nm(qs[donor[i]]["answer"]) for w in out[i][site][v]) for i in qs])
                ha = np.mean([any(nm(w) == nm(qs[i]["answer"]) for w in out[i][site][v]) for i in qs])
                print(f"{cyan}{s} swap at {site}, read {v}: bridge donor {d:.2f} host {h:.2f}; answer donor {da:.2f} host {ha:.2f}{endc}", flush=True)

if STAGE == "read":  # python box_restart.py read <name> <set> ...: every question of data/<set>.jsonl read with the restart readers at 37-41, at the v2 entry's position (the appended
    # <|content_text|> token for a chat prompt, the last token for plain text), into runs/restart/<set>_<name>_tokens.json in lineups' format {id: {visit: top 10}}.
    # One forward pass per batch on five copies of it, copy k edited at VISITS[k]. Prompts of one length share a batch, so nothing is padded.
    name = sys.argv[2]
    P = {k: v.cuda() for k, v in load_file(f"{OUT}/{name}.safetensors").items()}
    nv = len(VISITS)
    for s in sys.argv[3:]:
        rows = [json.loads(l) for l in open(f"data/{s}.jsonl")]
        items = [(q, tok(q["model_input"] + "<|content_text|>" * q["model_input"].endswith("<|message_model|>"), add_special_tokens=False)["input_ids"]) for q in rows]
        out = {}
        with t.no_grad():
            for ks in pbar(by_length(items, 16), desc=f"read {name} {s}"):
                b = len(ks)
                ids = t.tensor([items[k][1] for k in ks]).repeat(nv, 1)
                def f(kv):
                    def fn(o):
                        o = o.clone()
                        o[kv * b:(kv + 1) * b, -1] = edit(P, kv, o[kv * b:(kv + 1) * b, -1])
                        return o
                    return fn
                top = top_tokens(run(ids, {v - 1: f(kv) for kv, v in enumerate(VISITS)}))
                for kv, v in enumerate(VISITS):
                    for j, k in enumerate(ks):
                        out.setdefault(items[k][0]["id"], {})[v] = top[kv * b + j]
        json.dump(out, open(f"{OUT}/{s}_{name}_tokens.json", "w"), ensure_ascii=False)
        print(f"{green}{s}: {len(out)} questions read with {name}{endc}", flush=True)
