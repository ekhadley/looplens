import sys

import torch as t
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopRMSNorm

from mechtools import *

from box_utils import load_model, fineweb_ids, SEQ_LEN

# E62: box_sup.py with the chain rows of data/e62tr.jsonl in training (targets data/e62_targets.json, the held-out chain kind among the groups epochs are chosen on) and a read stage:
#   python e62_box_sup.py read <lens names> <set> ...  top 10 tokens of each lens (comma-separated names of runs/sup/<name>.safetensors on the logit base, or "logit") at all 48 visits, at the
#                                                      appended position of runs/sup/<set>_states.safetensors -> runs/sup/<set>_<name>_tokens.json {id: {visit: top 10}}
# The rest is box_sup.py: the box side of the sup lenses (E10, and E14 to E16 in the claudelog). From the repo root on a box with the weights:
#   python box_sup.py reply <set>                  the model's replies to each candidate's questions in data/<set>_cands.jsonl, for the gate of trainset.py and trainset2.py
#   python box_sup.py states <set> [batch]         the states of the questions in data/<set>.jsonl at each one's last token, last "?" and appended <|content_text|> token
#   python box_sup.py anchor                       the states at 3,000 random positions of FineWeb text, for the anchor loss
#   python box_sup.py check                        the states of a few dev questions, to compare with acts/local
#   python box_sup.py gate <name> [key=value ...]   train a linear gate on the state at one visit that says which group of question a prompt belongs to, for choosing a lens per prompt
#   python box_sup.py train <name> [key=value ...]  train a sup lens on the gated sets' states, choosing each visit's epoch on the held-out kinds of trainset2.py's sets (keys: cfg below)
# Inputs are made on Tav: data/<set>_cands.jsonl, the gated data/<set>.jsonl and data/sup_targets2.json (trainset.py, trainset2.py), and data/box_check.jsonl (dev questions).

STAGE = sys.argv[1]
OUT = "runs/sup"
os.makedirs(OUT, exist_ok=True)

def entering_states(llm, ids, pos):
    """The active block entering each of the 48 visits, for ids [b, seq] at each row's token positions pos [b, p]: [b, 48, p, d]. The same states as utils.harvest reads on NDIF (layer.input[0])."""
    got, rows = [], t.arange(len(ids))[:, None]
    hooks = [layer.register_forward_pre_hook(lambda m, a, kw: got.append((a[0] if a else kw["hidden_states"])[rows, pos].clone()), with_kwargs=True) for layer in llm.layers]
    with t.no_grad():
        llm(input_ids=ids.cuda(), use_cache=False)
    for h in hooks: h.remove()
    assert len(got) == 48, len(got)
    return t.stack(got, 1)

def replies(model, tok, texts, batch, max_new_tokens=12):
    """Greedy replies of up to max_new_tokens tokens, special tokens shown, as utils.gen gives them. Left-padded batches of `batch` texts."""
    tok.padding_side = "left"
    out = []
    for i in pbar(range(0, len(texts), batch), desc="replies"):
        enc = tok(texts[i:i + batch], add_special_tokens=False, return_tensors="pt", padding=True).to("cuda")
        with t.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        out += [tok.decode(row[enc["input_ids"].shape[1]:]).replace(tok.pad_token, "") for row in gen]
    return out

if STAGE in ("reply", "states", "check", "anchor"):
    model, llm, tok = load_model()
    tok.pad_token = tok.pad_token or tok.eos_token
if STAGE == "reply":  # data/<set>_cands.jsonl -> runs/sup/<set>_replies.json
    name = sys.argv[2]
    cands = [json.loads(l) for l in open(f"data/{name}_cands.jsonl")]
    asks = list(dict.fromkeys([c["ask"] for c in cands] + [c["hop_ask"] for c in cands if "hop_ask" in c]))
    asks = sorted(asks, key=len)  # batches of similar length need little padding
    batched = replies(model, tok, asks, 96)
    json.dump(dict(zip(asks, batched)), open(f"{OUT}/{name}_replies.json", "w"), ensure_ascii=False)
    some = list(range(0, len(asks), len(asks) // 48))[:48]
    agree = np.mean([a == b for a, b in zip(replies(model, tok, [asks[k] for k in some], 1), [batched[k] for k in some])])
    print(f"{cyan}batched replies are the same string as batch-1 replies on {agree:.0%} of 48 asks{endc}", flush=True)
    assert agree >= 0.5, "batched generation is broken"
if STAGE == "states":  # python box_sup.py states <set> [batch]: data/<set>.jsonl -> runs/sup/<set>_states.safetensors. A batch holds prompts of one length, so nothing is padded.
    # Three positions per question: the prompt's last token ("states"), its last token with a "?" in it, else the last ("qstates"), and for a chat prompt, which ends in
    # <|message_model|>, the <|content_text|> token appended after it, where the model is about to write its answer; for plain text the last token again ("cstates").
    name, batch = sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1
    rows = [json.loads(l) for l in open(f"data/{name}.jsonl")]
    is_chat = [q["model_input"].endswith("<|message_model|>") for q in rows]
    enc = [tok(q["model_input"] + "<|content_text|>" * c, add_special_tokens=False)["input_ids"] for q, c in zip(rows, is_chat)]
    assert all(ids[:len(ids) - c] == tok(q["model_input"], add_special_tokens=False)["input_ids"] for q, c, ids in list(zip(rows, is_chat, enc))[:200]), "appending <|content_text|> changed the prompt's tokens"
    has_q = {j for ids in enc for j in set(ids) if "?" in tok.decode([j])}
    pos = [[len(ids) - 1 - c, max((k for k, j in enumerate(ids) if j in has_q), default=len(ids) - 1 - c), len(ids) - 1] for ids, c in zip(enc, is_chat)]
    by_len = defaultdict(list)
    for k, ids in enumerate(enc): by_len[len(ids)].append(k)
    batches = [ks[i:i + batch] for ks in by_len.values() for i in range(0, len(ks), batch)]
    states = t.zeros(len(rows), 48, 3, llm.config.hidden_size, dtype=t.bfloat16)
    for ks in pbar(batches, desc=f"states {name}"):
        states[ks] = entering_states(llm, t.tensor([enc[k] for k in ks]), t.tensor([pos[k] for k in ks])).cpu()
    if batch > 1:  # how far a batched state is from the same prompt run alone
        ks = list(range(0, len(rows), max(1, len(rows) // 64)))[:64]
        alone = t.cat([entering_states(llm, t.tensor([enc[k]]), t.tensor([pos[k]])).cpu() for k in ks])
        cos = t.cosine_similarity(alone.float(), states[ks].float(), dim=-1)
        print(f"{cyan}batched against batch 1, cosine over 64 prompts: median {cos.median():.4f}, lowest visit mean {cos.mean((0, 2)).min():.4f}{endc}", flush=True)
    save_file({k: states[:, :, i].contiguous() for i, k in enumerate(["states", "qstates", "cstates"])}, f"{OUT}/{name}_states.safetensors", metadata={"ids": json.dumps([q["id"] for q in rows])})
    print(f"{green}{name}: states {tuple(states.shape)} saved{endc}", flush=True)
if STAGE == "anchor":  # runs/sup/anchor_states.safetensors: 5 random positions (past the first 16) of each of 600 FineWeb documents, from document 200 on (fit_jlens.py used the first 160)
    g = t.Generator().manual_seed(0)
    states = t.cat([entering_states(llm, ids[None], t.randperm(SEQ_LEN - 16, generator=g)[None, :5] + 16)[0].transpose(0, 1) for ids in pbar(fineweb_ids(tok, 200, 600), desc="anchor states")])
    save_file({"states": states.to(t.bfloat16).cpu().contiguous()}, f"{OUT}/anchor_states.safetensors")
    print(f"{green}anchor: states {tuple(states.shape)} saved{endc}", flush=True)
if STAGE == "check":  # the states of the dev questions in data/box_check.jsonl, to compare with acts/local (harvested on NDIF)
    check = [json.loads(l) for l in open("data/box_check.jsonl")]
    states = t.cat([entering_states(llm, tok(r["model_input"], add_special_tokens=False, return_tensors="pt")["input_ids"], t.tensor([[-1]]))[:, :, 0] for r in check])
    save_file({"states": states.to(t.bfloat16).cpu().contiguous()}, f"{OUT}/check_states.safetensors", metadata={"ids": json.dumps([r["id"] for r in check])})

# A sup lens: at each of the 48 visits, logits = unembed(alpha * base(h) + B A rms(h) + b), with A [rank, d], B [d, rank] and b [d] trained, as in Peter Lu's ink lens.
# base is the logit lens's norm(h), or norm(J h) with J the visit's matrix of jlens-final-fw160 (J_mean). B and b start at zero and alpha at one, so training starts from the base lens.
# The loss at each visit is the cross-entropy of the gold option's tokens (every token that names it after the scoring code's normalization), plus `lam` times the cross-entropy
# over the five options, each scored by its best token, plus `anchor` times the KL divergence from the base lens to the trained lens on states of generic text (FineWeb),
# which holds the trained lens to its base where there is no question. Arithmetic questions weigh `arith_w` in the loss.
# mlp=1 puts a GELU between A and B, which makes the added map a one-hidden-layer network of width `rank`.
# pos is the position the lens is trained at: last, qmark, or content (the states stage describes them).
# Selection uses only the held-out kinds of trainset2.py's sets (split "sel"), never a test set: each visit keeps the epoch whose line score there is best. A line's score is
# the share of questions on which it votes for the gold option (a token names an option only if it is one of the option's tokens, the leaderboard's string-match judge),
# averaged over the groups in SELECT (typo and multilingual questions are reported but not selected on). groups= trains a specialist on some groups only. With full=1 the held-out kinds are trained on too and the last epoch is kept.
if STAGE == "train":
    cfg = dict(base="jlens", rank=256, lr=1e-3, wd=0.0, epochs=12, lam=1.0, batch=64, sets="train,aritht,aritht2,v2a,v2b,v2c", sel="v2a,v2b,v2c", groups="", pos="last", anchor=0.0, abatch=16, arith_w=1.0, a2n=20000, bias=1, mlp=0, full=0, seed=0)
    cfg.update({k: type(cfg[k])(v) for k, v in (a.split("=") for a in sys.argv[3:])})
    name = sys.argv[2]
    print(f"{cyan}{name}: {cfg}{endc}", flush=True)
    t.manual_seed(cfg["seed"])
    SEL_SETS = cfg["sel"].split(",")  # the sets whose held-out questions (split "sel") the epochs are chosen on
    LINEUPS = {"43-46": [43, 44, 45, 46], "24,36,43-46": [24, 36, 43, 44, 45, 46], "44-47": [44, 45, 46, 47], "36,43-46": [36, 43, 44, 45, 46], "43-47": [43, 44, 45, 46, 47], "42-47": [42, 43, 44, 45, 46, 47], "43-45": [43, 44, 45]}  # fixed lineups, reported on the held-out kinds

    with safe_open(hf_hub_download("thinkingmachines/Inkling-2-Mini", "model-00001-of-00001.safetensors"), "pt", device="cuda") as f:
        U = f.get_tensor("model.llm.unembed.weight")[:200058].to(t.bfloat16)
        norm = Inkling2LoopRMSNorm(U.shape[1]).cuda()
        norm.weight.data = f.get_tensor("model.llm.norm.weight").to(t.bfloat16)
    if cfg["base"] == "jlens":
        with safe_open(hf_hub_download("eekay/looplens-jlens", "jlens-final-fw160/jlens.safetensors"), "pt") as f:
            J = t.stack([f.get_slice("J_mean")[6 if u in (18, 30) else u] for u in range(48)]).cuda().float()

    targets = json.load(open("data/e62_targets.json"))  # id -> {"gold": token ids, "options": [token ids] * 5, "gold_index"}
    sets = cfg["sets"].split(",")
    def group_of(q):
        """The question's group: trainset2.py's, or for trainset.py's questions the matching one."""
        return q["group"] if "group" in q else {"multihop": "hop", "typo": "typo"}.get(q["family"]) or ("arith" if q["groups"]["kind"] == "arith" else "proc" if q["groups"]["kind"][:3] in ("day", "mon") else "know")
    rows = {q["id"]: q | {"set": s, "group": group_of(q)} for s in dict.fromkeys(sets + SEL_SETS) for q in map(json.loads, open(f"data/{s}.jsonl"))}
    if cfg["groups"]:  # a specialist: trained and selected on these groups only
        rows = {i: q for i, q in rows.items() if q["group"] in cfg["groups"].split(",")}
    X, ids = [], []
    for s in dict.fromkeys(sets + SEL_SETS):
        with safe_open(f"{OUT}/{s}_states.safetensors", "pt") as f:
            all_ids = json.loads(f.metadata()["ids"])
            keep = [k for k, i in enumerate(all_ids) if i in rows and targets[i]["gold"]]
            X.append(f.get_tensor({"last": "states", "qmark": "qstates", "content": "cstates"}[cfg["pos"]])[keep])
            ids += [all_ids[k] for k in keep]
    X = t.cat(X)  # on the CPU: with the two-step arithmetic set it is too large for four runs to share a card
    is_sel = t.tensor([rows[i]["split"] == "sel" for i in ids], device="cuda")
    tr = t.tensor([(cfg["full"] or rows[i]["split"] != "sel") and rows[i]["set"] in sets for i in ids], device="cuda").nonzero()[:, 0]
    sel = is_sel.nonzero()[:, 0]
    a2 = t.tensor([rows[ids[k]]["group"] == "arith2" for k in tr.tolist()], device="cuda")  # the two-step arithmetic set is four times the rest, so an epoch takes a2n of its questions, drawn afresh (0: all)
    groups = sorted({rows[ids[k]]["group"] for k in sel.tolist()})
    SELECT = [s for s in ["know", "proc", "hop", "arith", "arith2", "chain"] if s in groups] or groups
    grp = t.tensor([groups.index(rows[ids[k]]["group"]) for k in sel.tolist()], device="cuda")
    n_opt = max(len(o) for i in ids for o in targets[i]["options"])
    n_gold = max(len(targets[i]["gold"]) for i in ids)
    G = t.tensor([targets[i]["gold"] + [-1] * (n_gold - len(targets[i]["gold"])) for i in ids], device="cuda")  # [n, n_gold]
    O = t.tensor([[o + [-1] * (n_opt - len(o)) for o in targets[i]["options"]] for i in ids], device="cuda")  # [n, 5, n_opt]
    g = t.tensor([targets[i]["gold_index"] for i in ids], device="cuda")
    w = t.tensor([cfg["arith_w"] if rows[i]["groups"]["kind"].startswith("arith") else 1.0 for i in ids], device="cuda")
    if cfg["anchor"]:
        with safe_open(f"{OUT}/anchor_states.safetensors", "pt") as f:
            Xa = f.get_tensor("states").cuda()
    print(f"train {len(tr)}, held out {len(sel)} {dict(zip(groups, t.bincount(grp).tolist()))}", flush=True)

    d, r = U.shape[1], cfg["rank"]
    P = {"A": (t.randn(48, r, d, device="cuda") / d ** 0.5), "B": t.zeros(48, d, r, device="cuda"), "b": t.zeros(48, d, device="cuda"), "alpha": t.ones(48, device="cuda")}
    trained = [p.requires_grad_(True) for k, p in P.items() if k != "b" or cfg["bias"]]
    opt = t.optim.AdamW(trained, lr=cfg["lr"], weight_decay=cfg["wd"])

    def logits(P, H):
        """[b, 48, vocab] for states H [b, 48, d]. P None gives the base lens."""
        H = H.float()
        base = norm(t.einsum("vij,bvj->bvi", J, H).bfloat16() if cfg["base"] == "jlens" else H.bfloat16()).float()
        if P is None: return base.bfloat16() @ U.T
        rms = H * H.pow(2).mean(-1, keepdim=True).rsqrt()
        mid = t.einsum("vre,bve->bvr", P["A"], rms)
        return (P["alpha"][:, None] * base + t.einsum("vdr,bvr->bvd", P["B"], t.nn.functional.gelu(mid) if cfg["mlp"] else mid) + P["b"]).bfloat16() @ U.T

    def pick(L, idx):
        """L [b, 48, vocab], idx [b, ...] token ids with -1 for padding: the logits at idx, -inf at padding. [b, 48, ...]"""
        flat = idx.reshape(len(idx), -1)
        got = L.gather(-1, flat.clamp(min=0)[:, None].expand(-1, 48, -1)).float()
        return got.masked_fill(flat[:, None] < 0, -float("inf")).reshape(*L.shape[:2], *idx.shape[1:])

    def votes_of(P):
        """[n_sel, 48]: the option index each line votes for on the held-out questions (-1: none), by the first of its top 10 tokens that is an option's token."""
        votes = []
        with t.no_grad():
            for k in range(0, len(sel), 64):
                top = logits(P, X[sel[k:k + 64].cpu()].cuda()).topk(10).indices  # [b, 48, 10]
                is_opt = (top[:, :, :, None, None] == O[sel[k:k + 64]][:, None, None]).any(-1)  # [b, 48, 10, 5]
                first = is_opt.any(-1).float().argmax(-1)  # the first top-10 token naming some option
                votes.append(t.where(is_opt.any(-1).any(-1), is_opt.float().argmax(-1).gather(-1, first[..., None])[..., 0], -1))
        return t.cat(votes)

    by_group = lambda x: t.stack([x[grp == k].float().mean(0) for k in range(len(groups))])  # [n_sel, ...] -> [group, ...]
    line_scores = lambda votes: by_group(votes == g[sel][:, None])[[groups.index(s) for s in SELECT]].mean(0)  # [48]
    def lineup_scores(votes):
        """{lineup: {group: pass rate}}: a question passes when the gold option has strictly the most votes among the lineup's lines."""
        out = {}
        for k, visits in LINEUPS.items():
            c = (votes[:, visits, None] == t.arange(5, device="cuda")).sum(1)
            passed = c.gather(1, g[sel][:, None])[:, 0] > c.scatter(1, g[sel][:, None], -1).max(1).values
            out[k] = dict(zip(groups, by_group(passed).tolist())) | {"select": float(by_group(passed)[[groups.index(s) for s in SELECT]].mean())}
        return out
    show = lambda ls: " ".join(f"{k} {v['select']:.3f}" for k, v in ls.items())

    votes = votes_of(None)
    best_line, keep = line_scores(votes), {k: v.detach().clone() for k, v in P.items()}
    log = [{"epoch": 0, "line": best_line.tolist(), "lineups": lineup_scores(votes)}]
    print(f"{gray}epoch 0 (the base lens): mean line score {best_line.mean():.3f}; lineups {show(log[0]['lineups'])}{endc}", flush=True)
    for epoch in range(1, cfg["epochs"] + 1):
        order = t.cat([tr[~a2], tr[a2][t.randperm(int(a2.sum()), device="cuda")[:cfg["a2n"]]]]) if cfg["a2n"] else tr
        order = order[t.randperm(len(order), device="cuda")]
        total = 0.0
        for k in range(0, len(order), cfg["batch"]):
            idx = order[k:k + cfg["batch"]]
            L = logits(P, X[idx.cpu()].cuda())
            per = L.float().logsumexp(-1) - pick(L, G[idx]).logsumexp(-1)  # [b, 48]
            if cfg["lam"]:
                opt_scores = pick(L, O[idx]).logsumexp(-1)  # [b, 48, 5]
                per = per + cfg["lam"] * (opt_scores.logsumexp(-1) - opt_scores.gather(-1, g[idx, None, None].expand(-1, 48, 1))[..., 0])
            loss = (w[idx, None] * per).sum() / w[idx].sum() / 48
            if cfg["anchor"]:
                Ha = Xa[t.randint(len(Xa), (cfg["abatch"],), device="cuda")]
                with t.no_grad():
                    ref = logits(None, Ha).float().log_softmax(-1)
                loss = loss + cfg["anchor"] * (ref.exp() * (ref - logits(P, Ha).float().log_softmax(-1))).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        votes = votes_of(P)
        ls = line_scores(votes)
        better = t.ones_like(ls, dtype=t.bool) if cfg["full"] else ls > best_line
        for k in P:
            keep[k][better] = P[k].detach()[better]
        best_line = t.where(better, ls, best_line)
        log.append({"epoch": epoch, "loss": total / len(order), "line": ls.tolist(), "lineups": lineup_scores(votes)})
        print(f"epoch {epoch}: loss {total / len(order):.3f}, mean line score {ls.mean():.3f} (kept {best_line.mean():.3f}); lineups {show(log[-1]['lineups'])}", flush=True)
    votes = votes_of(keep)
    final = {"line": line_scores(votes).tolist(), "line_by_group": dict(zip(groups, by_group(votes == g[sel][:, None]).tolist())), "lineups": lineup_scores(votes)}
    print(f"{green}{name}: kept epochs; lineups {show(final['lineups'])}{endc}\n" + "\n".join(f"  {k}: " + " ".join(f"{gk} {gv:.3f}" for gk, gv in v.items()) for k, v in final["lineups"].items()), flush=True)
    print("line scores at visits 20-47: " + " ".join(f"{v}:{final['line'][v]:.2f}" for v in range(20, 48)), flush=True)
    save_file({k: v.contiguous() for k, v in keep.items()}, f"{OUT}/{name}.safetensors", metadata={"cfg": json.dumps(cfg), "n_train": str(len(tr))})
    json.dump({"cfg": cfg, "log": log, "final": final, "n_train": len(tr)}, open(f"{OUT}/{name}.json", "w"))

# A gate: logistic regression from rms(h) at one visit to the question's group (know, proc, arith, hop, typo, multi, arith2), trained on the training questions and scored on the
# held-out kinds. An entry reads the gate's visit, takes the most likely group, and reads the prompt with that group's lens. Saved as W [groups, d] and c [groups], with the group names.
if STAGE == "gate":
    cfg = dict(visit=44, sets="train,aritht,aritht2,v2a,v2b,v2c,v2h,arith2tr", pos="content", epochs=3, lr=1e-3, seed=0)
    cfg.update({k: type(cfg[k])(v) for k, v in (a.split("=") for a in sys.argv[3:])})
    name = sys.argv[2]
    t.manual_seed(cfg["seed"])
    def group_of(q):
        return q["group"] if "group" in q else {"multihop": "hop", "typo": "typo"}.get(q["family"]) or ("arith" if q["groups"]["kind"] == "arith" else "proc" if q["groups"]["kind"][:3] in ("day", "mon") else "know")
    X, y, held = [], [], []
    for s_ in cfg["sets"].split(","):
        rows = {q["id"]: q for q in map(json.loads, open(f"data/{s_}.jsonl"))}
        with safe_open(f"{OUT}/{s_}_states.safetensors", "pt") as f:
            ids = json.loads(f.metadata()["ids"])
            X.append(f.get_tensor({"last": "states", "qmark": "qstates", "content": "cstates"}[cfg["pos"]])[:, cfg["visit"]].float())
        y += [group_of(rows[i]) for i in ids]
        held += [rows[i]["split"] == "sel" for i in ids]
    names = sorted(set(y))
    X, y, held = t.cat(X).cuda(), t.tensor([names.index(g) for g in y], device="cuda"), t.tensor(held, device="cuda")
    X = X * X.pow(2).mean(-1, keepdim=True).rsqrt()
    W, c = t.zeros(len(names), X.shape[1], device="cuda", requires_grad=True), t.zeros(len(names), device="cuda", requires_grad=True)
    opt = t.optim.Adam([W, c], lr=cfg["lr"])
    tr = (~held).nonzero()[:, 0]
    weight = (1 / t.bincount(y[tr], minlength=len(names)).float()).clamp(max=1e-3) * 1e3  # the two-step arithmetic set is four times the rest
    for epoch in range(cfg["epochs"]):
        for idx in tr[t.randperm(len(tr), device="cuda")].split(256):
            loss = t.nn.functional.cross_entropy(X[idx] @ W.T + c, y[idx], weight=weight)
            opt.zero_grad(); loss.backward(); opt.step()
    pred = (X[held] @ W.T + c).argmax(-1)
    conf = t.zeros(len(names), len(names), dtype=t.long, device="cuda").index_put_((y[held], pred), t.ones_like(pred), accumulate=True)
    print(f"{green}{name}: visit {cfg['visit']}, held-out accuracy {(pred == y[held]).float().mean():.4f}{endc}\nrows true, columns predicted: {names}\n{conf.tolist()}", flush=True)
    save_file({"W": W.detach().contiguous(), "c": c.detach().contiguous()}, f"{OUT}/{name}.safetensors", metadata={"cfg": json.dumps(cfg), "groups": json.dumps(names)})

if STAGE == "read":
    names, tok = sys.argv[2].split(","), AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
    with safe_open(hf_hub_download("thinkingmachines/Inkling-2-Mini", "model-00001-of-00001.safetensors"), "pt", device="cuda") as f:
        U = f.get_tensor("model.llm.unembed.weight")[:200058].to(t.bfloat16)
        norm = Inkling2LoopRMSNorm(U.shape[1]).cuda()
        norm.weight.data = f.get_tensor("model.llm.norm.weight").to(t.bfloat16)
    for s in sys.argv[3:]:
        with safe_open(f"{OUT}/{s}_states.safetensors", "pt") as f:
            ids, X = json.loads(f.metadata()["ids"]), f.get_tensor("cstates")
        for name in names:
            P = None if name == "logit" else {k: v.cuda().float() for k, v in load_file(f"{OUT}/{name}.safetensors").items()}
            out = {}
            with t.no_grad():
                for k in range(0, len(ids), 32):
                    H = X[k:k + 32].cuda().float()
                    x = norm(H.bfloat16()).float()
                    if P is not None:
                        rms = H * H.pow(2).mean(-1, keepdim=True).rsqrt()
                        x = P["alpha"][:, None] * x + t.einsum("vdr,bvr->bvd", P["B"], t.einsum("vre,bve->bvr", P["A"], rms)) + P["b"]
                    top = (x.bfloat16() @ U.T).float().topk(10).indices
                    for i, row in zip(ids[k:k + 32], top.tolist()): out[i] = {v: [tok.decode([j]) for j in toks] for v, toks in enumerate(row)}
            json.dump(out, open(f"{OUT}/{s}_{name}_tokens.json", "w"), ensure_ascii=False)
            print(f"{green}{s} {name}: {len(out)} questions read{endc}", flush=True)
