#%% E97, box side: a future lens, trained on the model's own continuations. From ~/looplens on a box with the weights:
#   python e97_box.py gen        greedy 64-token continuations of data/e97_prompts.jsonl -> runs/e97/conts.json ({id: {"nat": ids, "ans": ids}}); a chat prompt (ends <|message_model|>) gets
#                                its natural reply ("nat", thinking first) and the reply with <|content_text|> appended ("ans", answer text first); plain text gets "nat" only
#   python e97_box.py states     the active block entering all 48 visits at two read positions, for the training prompts and for data/e97_eval.jsonl -> runs/e97/{train,eval}_states.safetensors
#                                ([n, 48, 2, d]: position 0 is the entry's (a chat prompt's appended <|content_text|>, plain text's read_ids position), position 1 a chat prompt's <|message_model|>
#                                (plain text: position 0 again))
#   python e97_box.py train <pos> <cont> <win> [key=value ...]   one reader at all 48 visits -> runs/e97/lens_<pos>-<cont>-<win>.safetensors
#                                pos app|mm: the chat state read (plain text always position 0); cont ans|nat|uni: the chat continuation whose tokens are the targets (uni: both; plain text always nat);
#                                win 64|16|disc: all 64 tokens, the first 16, or each target weighted 0.93^k by the position k of its first occurrence
#   python e97_box.py read       top 10 tokens of every lens at every visit and both positions on the eval rows -> runs/e97/tops.safetensors ({lens: [n, 48, 2, 10]} int32, -1 where a lens has no
#                                map); held-out recall of future content tokens on the training prompts -> runs/e97/recall.json
#   python e97_box.py selftest   the target and training code on random states, with no model (on Tav)
# The form is the sup lens's on the logit lens: logits = unembed(alpha * norm(h) + B A rms(h) + b), rank 256, B and b from zero, alpha from one. The loss is the weighted mean over a row's
# targets of -log p(token). Each visit keeps the epoch with the lowest loss on the held-out prompts (split "held", 10% of prompt texts).
# A target is a content token of the continuation: word-initial (starts with a space, or follows whitespace, a special token or the continuation's start), alphabetic with at least 3 letters or
# all digits, not a stopword, its word not a prompt word or the start of one (lowercased), and in at most 3% of the training rows' target sets for that continuation type (numbers exempt). Each id counts once.
import glob
import random
import re
import sys

import torch as t
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopRMSNorm

from mechtools import *

STAGE = sys.argv[1]
OUT = "runs/e97"
os.makedirs(OUT, exist_ok=True)
NEW = 64
BATCH = int(os.environ.get("E97_BATCH", 256))
VOCAB = 200058
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
REPLY, TEXT, END, USER = tok.convert_tokens_to_ids(["<|message_model|>", "<|content_text|>", "<|end_message|>", "<|message_user|>"])
OPENERS = set(tok.convert_tokens_to_ids(["<|message_system|>", "<|message_user|>", "<|message_model|>", "<|message_tool|>"]))
SPECIAL = set(tok.all_special_ids)
TEXTS = tok.batch_decode([[i] for i in range(VOCAB)])
PROMPTS = [json.loads(l) for l in open("data/e97_prompts.jsonl")]
EVAL = [json.loads(l) for l in open("data/e97_eval.jsonl")]
STOP = set("the and for are but not you all any can had her was one our out his has how man new now old see two way who did its let put say she too use that with have this will your from they know want been good much some time very when come here just like long make many more only over such take than them well were what which their there about would these other could after first never where those shall while also into most then even being does done each made both same said should because through before again between under around might without within upon whether however therefore thus since answer question user asks asked need needs final reply word words number step steps ensure only".split())

def read_ids(ids):
    """v11m's read_ids (looped-lens-challenge/submission_v11m/main.py): (ids to run, chat). The last of the ids run is the one position read."""
    if ids[-1] == REPLY: return ids + [TEXT], True
    if ids[-2:] == [REPLY, TEXT]: return ids, True
    if ids[-1] == END and [i for i in ids if i in OPENERS][-1:] == [USER]: return ids + [REPLY, TEXT], True
    piece = lambda i: TEXTS[ids[i]] if ids[i] < VOCAB else tok.decode([ids[i]])
    j = len(ids) - 1
    if not piece(j)[:1].isalnum(): return ids, False
    while j > 0 and not piece(j)[:1].isspace() and piece(j - 1)[-1:].isalnum(): j -= 1
    if j == 0 or not (piece(j)[:1].isspace() or piece(j - 1)[-1:].isspace()): return ids, False
    return ids[: j + 1], False

def positions(model_input):
    """(ids to run, [entry's position, <|message_model|> position or the entry's again])."""
    run, chat = read_ids(enc(model_input))
    return run, [len(run) - 1, len(run) - 2 if chat else len(run) - 1]

def candidates(prompt, cont):
    """[(id, k)]: the content tokens of a continuation (ids), at their first position k."""
    words = {w[:n] for w in re.findall(r"\w+", prompt.lower()) for n in range(1, len(w) + 1)}  # the prompt's words and their prefixes, so that ' Cow' of 'Cowboys' is dropped
    out, seen = [], set()
    for k, j in enumerate(cont):
        if j in SPECIAL or j >= VOCAB or j in seen: continue
        x = TEXTS[j]
        prev = cont[k - 1] if k else None
        initial = x.startswith(" ") or k == 0 or prev in SPECIAL or (prev < VOCAB and TEXTS[prev][-1:].isspace())
        w = x.strip()
        content = (w.isalpha() and len(w) >= 3) or w.isdigit()
        if initial and content and w.lower() not in STOP and w.lower() not in words:
            out.append((j, k))
            seen.add(j)
    return out

def target_table(conts, rows):
    """{cont type: {id: [(token, k)]}} with the 3% document-frequency filter applied per type."""
    table = {}
    for c in ("nat", "ans"):
        cand = {q["id"]: candidates(q["prompt"], conts[q["id"]][c]) for q in rows if c in conts[q["id"]]}
        df = Counter(j for v in cand.values() for j, _ in v)
        common = {j for j, n in df.items() if n > 0.03 * len(cand) and not TEXTS[j].strip().isdigit()}  # numbers are kept: a first-step value is one
        table[c] = {i: [(j, k) for j, k in v if j not in common] for i, v in cand.items()}
    return table

def row_targets(table, q, pos, cont, win):
    """[(id, weight)] for one training row under a variant."""
    c = cont if q["chat"] else "nat"
    got = table["nat"][q["id"]] + table["ans"][q["id"]] if c == "uni" else table[c][q["id"]]
    best = {}
    for j, k in got: best[j] = min(best.get(j, k), k)
    if win == "16": return [(j, 1.0) for j, k in best.items() if k < 16]
    if win == "disc": return [(j, 0.93 ** k) for j, k in best.items()]
    return [(j, 1.0) for j in best]

def lens_logits(P, H, norm, U):
    """[b, V, vocab] for H [b, V, d]. P None gives the logit lens."""
    H = H.float()
    base = norm(H.bfloat16()).float()
    if P is None: return base.bfloat16() @ U.T
    rms = H * H.pow(2).mean(-1, keepdim=True).rsqrt()
    return (P["alpha"][:, None] * base + t.einsum("vdr,vre,bve->bvd", P["B"], P["A"], rms) + P["b"]).bfloat16() @ U.T

def pad(rows_tw):
    w = max(1, max(map(len, rows_tw)))
    ids = t.tensor([[j for j, _ in r] + [-1] * (w - len(r)) for r in rows_tw])
    wt = t.tensor([[x for _, x in r] + [0.0] * (w - len(r)) for r in rows_tw])
    return ids, wt

def loss_rows(L, ids, wt):
    """[b, V]: the weighted mean over each row's targets of -log p."""
    lp = L.float().log_softmax(-1)
    got = lp.gather(-1, ids.clamp(min=0)[:, None].expand(-1, L.shape[1], -1))
    return -(got * wt[:, None]).sum(-1) / wt.sum(-1, keepdim=True)

def recall_at10(L, ids):
    """[b, V] recall (share of a row's targets in the top 10) and [b, V] hit (any target in the top 10)."""
    top = L.topk(10).indices
    inside = (top[..., None] == ids[:, None, None]).any(-2) & (ids >= 0)[:, None]  # [b, V, w]
    n = (ids >= 0).sum(-1, keepdim=True).clamp(min=1)
    return inside.sum(-1) / n, inside.any(-1).float()

def train(X, T, is_held, norm, U, cfg):
    """X [n, 48, d] bf16 on the GPU, T (ids, weights), is_held [n]. Returns the kept parameters and the log."""
    V, d, r = X.shape[1], X.shape[2], cfg["rank"]
    ids_all, wt_all = T
    keep_rows = (wt_all.sum(-1) > 0)
    tr, va = (keep_rows & ~is_held).nonzero()[:, 0], (keep_rows & is_held).nonzero()[:, 0]
    P = {"A": t.randn(V, r, d, device="cuda") / d ** 0.5, "B": t.zeros(V, d, r, device="cuda"), "b": t.zeros(V, d, device="cuda"), "alpha": t.ones(V, device="cuda")}
    opt = t.optim.AdamW([p.requires_grad_(True) for p in P.values()], lr=cfg["lr"], weight_decay=cfg["wd"])
    def val(P):
        ls, rc, ht = [], [], []
        with t.no_grad():
            for idx in va.split(cfg.get("vbatch", 32)):
                L, ii, ww = lens_logits(P, X[idx], norm, U), ids_all[idx].cuda(), wt_all[idx].cuda()
                ls.append(loss_rows(L, ii, ww))
                a, b = recall_at10(L, ii)
                rc.append(a); ht.append(b)
        return t.cat(ls).mean(0), t.cat(rc).mean(0), t.cat(ht).mean(0)
    best, rc, ht = val(None)
    keep = {k: v.detach().clone() for k, v in P.items()}
    epoch_of = t.zeros(V, dtype=t.long)
    log = [{"epoch": 0, "val": best.tolist(), "recall10": rc.tolist(), "hit10": ht.tolist()}]
    print(f"{len(tr)} train rows, {len(va)} held out. epoch 0 (logit lens): val {best.mean():.3f} recall@10 at 44 {rc[44]:.3f}", flush=True)
    for epoch in range(1, cfg["epochs"] + 1):
        total = 0.0
        for idx in tr[t.randperm(len(tr))].split(cfg["batch"]):
            loss = loss_rows(lens_logits(P, X[idx], norm, U), ids_all[idx].cuda(), wt_all[idx].cuda()).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        vl, rc, ht = val(P)
        better = vl < best
        for k in P: keep[k][better] = P[k].detach()[better]
        epoch_of[better.cpu()] = epoch
        best = t.where(better, vl, best)
        log.append({"epoch": epoch, "train": total / len(tr), "val": vl.tolist(), "recall10": rc.tolist(), "hit10": ht.tolist()})
        print(f"epoch {epoch}: train {total / len(tr):.3f} val {vl.mean():.3f} recall@10 at 24/36/44/46: {rc[24]:.3f} {rc[36]:.3f} {rc[44]:.3f} {rc[46]:.3f}, visits improved {int(better.sum())}", flush=True)
    return keep, log, epoch_of.tolist()

def load_unembed():
    """(norm, U): the model's final norm and unembedding, from the checkpoint file (no model needed), as box_sup.py loads them."""
    with safe_open(hf_hub_download("thinkingmachines/Inkling-2-Mini", "model-00001-of-00001.safetensors"), "pt", device="cuda") as f:
        U = f.get_tensor("model.llm.unembed.weight")[:VOCAB].to(t.bfloat16)
        norm = Inkling2LoopRMSNorm(U.shape[1]).cuda().requires_grad_(False)
        norm.weight.data = f.get_tensor("model.llm.norm.weight").to(t.bfloat16)
    return norm, U

def variant_targets(pos, cont, win):
    conts = json.load(open(f"{OUT}/conts.json"))
    table = target_table(conts, PROMPTS)
    T = pad([row_targets(table, q, pos, cont, win) for q in PROMPTS])
    return T

if STAGE == "gen":
    from box_utils import load_model
    model, llm, _ = load_model()
    jobs = []  # (id, kind, ids)
    for q in PROMPTS:
        ids = enc(q["model_input"])
        jobs.append((q["id"], "nat", ids))
        if q["chat"]: jobs.append((q["id"], "ans", ids + [TEXT]))
    order = sorted(range(len(jobs)), key=lambda k: len(jobs[k][2]))  # batches of similar length, left-padded (same-length batches averaged 72 rows and took 95 s each)
    parts = [[]]
    for k in order:  # at most BATCH rows and about 24,000 prompt-plus-new tokens per batch
        if parts[-1] and (len(parts[-1]) == BATCH or (len(parts[-1]) + 1) * (len(jobs[k][2]) + NEW) > 24000): parts.append([])
        parts[-1].append(k)
    PAD = tok.convert_tokens_to_ids("<|endoftext|>")
    conts = defaultdict(dict)
    for ks in pbar(parts, desc="continuations"):
        w = max(len(jobs[k][2]) for k in ks)
        ids = t.tensor([[PAD] * (w - len(jobs[k][2])) + jobs[k][2] for k in ks], device="cuda")
        mask = t.tensor([[0] * (w - len(jobs[k][2])) + [1] * len(jobs[k][2]) for k in ks], device="cuda")
        with t.no_grad():
            g = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=NEW, do_sample=False, pad_token_id=PAD)
        for j, k in enumerate(ks): conts[jobs[k][0]][jobs[k][1]] = [x for x in g[j, w:].tolist() if x != PAD]
    json.dump(conts, open(f"{OUT}/conts.json", "w"))
    some = random.Random(0).sample(range(len(jobs)), 16)
    same = []
    for k in some:
        with t.no_grad():
            g = model.generate(input_ids=t.tensor([jobs[k][2]], device="cuda"), max_new_tokens=NEW, do_sample=False)
        same.append(g[0, len(jobs[k][2]):].tolist()[:16] == conts[jobs[k][0]][jobs[k][1]][:16])
    print(f"{cyan}{len(jobs)} continuations; batch 1 against batched on 16, same first 16 tokens: {np.mean(same):.0%}{endc}", flush=True)
    for q in PROMPTS[:3] + [q for q in PROMPTS if q["chat"]][:3]:
        for c, ids in conts[q["id"]].items(): print(f"{q['id']} {c}: {tok.decode(ids)!r}", flush=True)
    print("E97_GEN_DONE", flush=True)

if STAGE == "states":
    from box_utils import load_model
    model, llm, _ = load_model()
    def entering_states(ids, pos):
        got, rows = [], t.arange(len(ids))[:, None]
        hooks = [layer.register_forward_pre_hook(lambda m, a, kw: got.append((a[0] if a else kw["hidden_states"])[rows, pos].clone()), with_kwargs=True) for layer in llm.layers]
        with t.no_grad():
            llm(input_ids=ids.cuda(), use_cache=False)
        for h in hooks: h.remove()
        assert len(got) == 48, len(got)
        return t.stack(got, 1)
    for name, rows in (("eval", EVAL), ("train", PROMPTS)):
        runs = [positions(q["model_input"]) for q in rows]
        by_len = defaultdict(list)
        for k, (ids, _) in enumerate(runs): by_len[len(ids)].append(k)
        batches = [ks[i:i + 32] for ks in by_len.values() for i in range(0, len(ks), 32)]
        S = t.zeros(len(rows), 48, 2, llm.config.hidden_size, dtype=t.bfloat16)
        for ks in pbar(batches, desc=f"{name} states"):
            S[ks] = entering_states(t.tensor([runs[k][0] for k in ks]), t.tensor([runs[k][1] for k in ks])).cpu()
        ks = random.Random(0).sample(range(len(rows)), 24)
        alone = t.cat([entering_states(t.tensor([runs[k][0]]), t.tensor([runs[k][1]])).cpu() for k in ks])
        cos = t.cosine_similarity(alone.float(), S[ks].float(), dim=-1)
        print(f"{cyan}{name}: batched against batch 1, cosine over 24 prompts: median {cos.median():.4f}, lowest visit mean {cos.mean((0, 2)).min():.4f}{endc}", flush=True)
        save_file({"states": S}, f"{OUT}/{name}_states.safetensors", metadata={"ids": json.dumps([q["id"] for q in rows])})
    print("E97_STATES_DONE", flush=True)

if STAGE == "train":
    pos, cont, win = sys.argv[2:5]
    cfg = dict(rank=256, lr=3e-4, wd=0.0, epochs=6, batch=64, seed=0)
    cfg.update({k: type(cfg[k])(v) for k, v in (a.split("=") for a in sys.argv[5:])})
    t.manual_seed(cfg["seed"])
    norm, U = load_unembed()
    X = load_file(f"{OUT}/train_states.safetensors")["states"]
    chat = t.tensor([q["chat"] for q in PROMPTS])
    X = t.where(chat[:, None, None] & (pos == "mm"), X[:, :, 1], X[:, :, 0]).cuda()
    T = variant_targets(pos, cont, win)
    is_held = t.tensor([q["split"] == "held" for q in PROMPTS])
    print(f"{pos}-{cont}-{win}: mean targets per row {(T[0] >= 0).sum(1).float().mean():.2f}, rows with none {(T[0][:, 0] < 0).float().mean():.1%}", flush=True)
    P, log, epochs = train(X, T, is_held, norm, U, cfg)
    save_file({k: v.contiguous() for k, v in P.items()}, f"{OUT}/lens_{pos}-{cont}-{win}.safetensors", metadata={"cfg": json.dumps(cfg), "epochs": json.dumps(epochs)})
    json.dump({"cfg": cfg, "log": log, "epochs": epochs}, open(f"{OUT}/lens_{pos}-{cont}-{win}.json", "w"))
    print("E97_TRAIN_DONE", flush=True)

def other_lenses():
    """{name: (P, visits)} for the general lens (sup-logit-tr21522-r256oa) and E58's reader (runs/e58/new.safetensors, copied to the box)."""
    out = {}
    f = load_file(hf_hub_download("eekay/looplens-sup", "sup-logit-tr21522-r256oa/all_visits.safetensors"))
    out["gen"] = ({k: f[k].cuda().float() for k in ("A", "B", "b", "alpha")}, list(range(48)))
    with safe_open("runs/e97/e58_new.safetensors", "pt", device="cuda") as f:
        out["e58"] = ({k: f.get_tensor(k).float() for k in ("A", "B", "b", "alpha")}, json.loads(f.metadata()["visits"]))
    return out

if STAGE == "read":
    norm, U = load_unembed()
    lenses = {"logit": (None, list(range(48)))} | other_lenses()
    for path in sorted(glob.glob(f"{OUT}/lens_*.safetensors")):
        f = load_file(path)
        lenses[path.split("lens_")[1].removesuffix(".safetensors")] = ({k: v.cuda().float() for k, v in f.items()}, list(range(48)))
    print(f"lenses: {list(lenses)}", flush=True)
    S = load_file(f"{OUT}/eval_states.safetensors")["states"]
    tops = {}
    for name, (P, vis) in lenses.items():
        top = t.full((len(S), 48, 2, 10), -1, dtype=t.int32)
        with t.no_grad():
            for p in (0, 1):
                for idx in t.arange(len(S)).split(64):
                    top[idx[:, None], t.tensor(vis)[None], p] = lens_logits(P, S[idx][:, vis, p].cuda(), norm, U).float().topk(10).indices.int().cpu()
        tops[name] = top
        print(f"read {name}", flush=True)
    save_file(tops, f"{OUT}/tops.safetensors", metadata={"ids": json.dumps([q["id"] for q in EVAL])})
    del S
    # held-out recall of future content tokens: every lens, on every variant's targets at that variant's position
    X = load_file(f"{OUT}/train_states.safetensors")["states"]
    chat = t.tensor([q["chat"] for q in PROMPTS])
    held = t.tensor([q["split"] == "held" for q in PROMPTS]).nonzero()[:, 0]
    rec = {}
    for pos in ("app", "mm"):
        Xp = t.where(chat[:, None, None] & (pos == "mm"), X[:, :, 1], X[:, :, 0])[held]
        for cont in ("ans", "nat", "uni"):
            for win in ("64", "16"):
                if pos == "mm" and cont != "nat": continue
                ids, _ = variant_targets(pos, cont, win)
                ids = ids[held]
                ok = (ids[:, 0] >= 0)
                for name, (P, vis) in lenses.items():
                    rc, ht = [], []
                    with t.no_grad():
                        for idx in ok.nonzero()[:, 0].split(32):
                            a, b = recall_at10(lens_logits(P, Xp[idx][:, vis].cuda(), norm, U), ids[idx].cuda())
                            rc.append(a.cpu()); ht.append(b.cpu())
                    rc, ht = t.cat(rc), t.cat(ht)
                    is_chat = chat[held][ok]
                    rec[f"{pos}-{cont}-{win}|{name}"] = {"visits": vis, "recall": rc.mean(0).tolist(), "hit": ht.mean(0).tolist(), "recall_chat": rc[is_chat].mean(0).tolist(), "recall_plain": rc[~is_chat].mean(0).tolist(), "n": int(ok.sum()), "n_chat": int(is_chat.sum())}
                print(f"recall on {pos}-{cont}-{win} targets ({int(ok.sum())} held rows): " + ", ".join(f"{n} {max(v['recall']):.3f}" for k, v in rec.items() if k.startswith(f"{pos}-{cont}-{win}|") for n in [k.split('|')[1]]), flush=True)
    json.dump(rec, open(f"{OUT}/recall.json", "w"))
    print("E97_READ_DONE", flush=True)

if STAGE == "selftest":  # on Tav, no model: random states and replies
    R = random.Random(0)
    conts = {q["id"]: {"nat": [R.randrange(VOCAB) for _ in range(NEW)]} | ({"ans": enc(" Paris is the capital, and 1945 matters")} if q["chat"] else {}) for q in PROMPTS}
    table = target_table(conts, PROMPTS)
    q = [q for q in PROMPTS if q["chat"]][0]
    print(q["id"], [(TEXTS[j], k) for j, k in table["ans"][q["id"]]], row_targets(table, q, "app", "uni", "disc")[:5])
    d = 64
    U = t.randn(VOCAB, d, device="cuda").bfloat16() / 8
    norm = lambda h: h * h.float().pow(2).mean(-1, keepdim=True).rsqrt().to(h.dtype)
    n = 300
    X = t.randn(n, 48, d, device="cuda").bfloat16()
    T = pad([row_targets(table, q, "app", "nat", "64") for q in PROMPTS[:n]])
    is_held = t.arange(n) % 10 == 0
    P, log, ep = train(X, T, is_held, norm, U, dict(rank=8, lr=1e-3, wd=0.0, epochs=2, batch=4, vbatch=4))
    print("selftest ok", ep[:5])
