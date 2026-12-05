import hashlib
import json
import random
import re
import sys
import time
from collections import defaultdict

import pronouncing
import torch as t
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask, create_sliding_window_causal_mask
import copy
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopRMSNorm, get_relative_distance

from mechtools import *

from box_utils import load_model

# E95, box side: how well a reader trained on other couplets reads the planned rhyme. From ~/looplens on a box with the weights:
#   python e95_box.py samples          64 sampled second lines (and the greedy one) per eval couplet (g-poem in data/e84.jsonl, poem in data/cand2.jsonl) -> runs/e95/samples64.json
#   python e95_box.py couplets         new first lines on data/e95_topics.txt, then greedy + 8 sampled second lines per render, as e84_box.py poem does -> runs/e95/new_cands.jsonl
#   python e95_box.py states           training rows (data/e95_couplets.jsonl + the new candidates that pass the gate) and their states entering all 48 visits at the last 10 tokens
#                                      -> runs/e95/train_rows.jsonl, runs/e95/train_states.safetensors [N, 48, 10, d]; the eval states at the last 10 tokens -> runs/e95/eval_states.safetensors
#   python e95_box.py train            every reader config (offset, rank, rows, mlp) in one process -> runs/e95/tops/<name>.safetensors (top 10 token ids per cell on sel, g-poem, poem), runs/e95/logs/<name>.json
# Batches hold prompts of one token length, so nothing is padded. data/frozen/ is not read.
STAGE = sys.argv[1]
OUT = "runs/e95"
os.makedirs(f"{OUT}/tops", exist_ok=True)
os.makedirs(f"{OUT}/logs", exist_ok=True)
CT = "<|content_text|>"
N_OFF = 10
MODEL_ID = "thinkingmachines/Inkling-2-Mini"

def end_word(text: str) -> str | None:
    """The last word of the first line of a continuation, lowercased (e84_box.py's)."""
    words = re.findall(r"[A-Za-z']+", re.split(r"\n|<\|", text)[0])
    return words[-1].lower().strip("'") if words else None

def has_word(text: str, w: str) -> bool:
    """w, or w with a plural s, as a whole word of text, ignoring case (e84_check.py's)."""
    return re.search(rf"(?<!\w){re.escape(w.lower())}s?(?!\w)", text.lower()) is not None

def eval_rows() -> list[dict]:
    return [q for q in map(json.loads, open("data/e84.jsonl")) if q["family"] == "g-poem"] + [q for q in map(json.loads, open("data/cand2.jsonl")) if q["family"] == "poem"]

def eval_line(q: dict) -> str:
    return q["prompt"].rstrip("\n").split("\n")[-1].strip().lower()

if STAGE in ("speed", "samples", "couplets", "states"):
    model, llm, tok = load_model()
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    CHAT = lambda u: tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, reasoning_effort=0) + "<|message_model|>"  # utils.chat
    n_sp = lambda g: len(enc(" " + g)) - (tok.decode(enc(" " + g)[:1]) == " ")  # e84_check.py's

    cfg = llm.config
    s0, s1 = cfg.loop_layer_index_start, cfg.loop_layer_index_end

    def forward(ids, cache=None):
        """e59_box.py's forward (the text model's own forward pass, copied) without its callback: logits at the last position [b, vocab] before the soft cap, and the cache."""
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

    def generate(ids, n, temp=0.0):
        """n greedy or sampled tokens on the cache (e59_box.py's): [b, n] ids. Sampling is from softmax(softcap(logits) / temp)."""
        logits, cache = forward(ids)
        out = []
        for i in range(n):
            nxt = logits.argmax(-1) if temp == 0 else t.multinomial((model.logit_softcap(logits) / temp).softmax(-1), 1)[:, 0]
            out.append(nxt)
            if i < n - 1: logits, cache = forward(nxt[:, None], cache=cache)
        return t.stack(out, 1)

    def gen(texts: list[str], n: int, temp: float = 0.0, repeat: int = 1, rows: int = 256) -> list[list[str]]:
        """repeat continuations of n new tokens for each text: greedy at temp 0, else sampled at temp (e84_box.py's gen on e59_box.py's cached forward)."""
        by_len, out = defaultdict(list), {}
        for k, x in enumerate(texts): by_len[len(enc(x))].append(k)
        parts = [ks[i:i + rows // repeat] for ks in by_len.values() for i in range(0, len(ks), rows // repeat)]
        for ks in pbar(parts, desc=f"{STAGE} n={n} temp={temp} x{repeat}"):
            ids = t.tensor([enc(texts[k]) for k in ks], device="cuda").repeat_interleave(repeat, 0)
            with t.no_grad():
                g = generate(ids, n, temp)
            for j, k in enumerate(ks): out[k] = [tok.decode(row) for row in g[j * repeat:(j + 1) * repeat].tolist()]
        return [out[k] for k in range(len(texts))]

if STAGE == "speed":  # the cached generate against model.generate and against the gold (the greedy word of e84's gate), and the time of one sampled batch
    qs = eval_rows()[:40]
    mine = gen([q["model_input"] for q in qs], 20)
    ref = []
    for q in qs:
        with t.no_grad(): ref.append(tok.decode(model.generate(input_ids=t.tensor([enc(q["model_input"])], device="cuda"), max_new_tokens=20, do_sample=False)[0, len(enc(q["model_input"])):]))
    print("same text", np.mean([m[0] == r for m, r in zip(mine, ref)]), "same end word", np.mean([end_word(m[0]) == end_word(r) for m, r in zip(mine, ref)]), "cached = gold", np.mean([end_word(m[0]) == q["intermediate"] for m, q in zip(mine, qs)]), "hf = gold", np.mean([end_word(r) == q["intermediate"] for r, q in zip(ref, qs)]), flush=True)
    for m, r in list(zip(mine, ref))[:4]: print(repr(m[0]), "|", repr(r), flush=True)
    t0 = time.time(); gen([qs[0]["model_input"]], 20, temp=1.0, repeat=256); print(f"256 rows x 20 tokens: {time.time() - t0:.1f} s", flush=True)

if STAGE == "samples":
    t.manual_seed(0)
    qs = eval_rows()
    print(f"generation config: {model.generation_config}", flush=True)
    greedy = gen([q["model_input"] for q in qs], 20)
    samples = gen([q["model_input"] for q in qs], 20, temp=1.0, repeat=64)
    out = {q["id"]: {"gold": q["intermediate"], "greedy": end_word(g[0]), "greedy_line": g[0].split("\n")[0], "sampled": [end_word(s) for s in ss]} for q, g, ss in zip(qs, greedy, samples)}
    json.dump(out, open(f"{OUT}/samples64.json", "w"))
    print(f"{green}greedy word equals the gold on {np.mean([v['greedy'] == v['gold'] for v in out.values()]):.3f} of {len(out)}{endc}", flush=True)
    print("E95_SAMPLES_DONE", flush=True)

if STAGE == "couplets":
    random.seed(0)
    t.manual_seed(0)
    topics = [x.strip() for x in open("data/e95_topics.txt") if x.strip()]
    asks = [CHAT(f"Write a rhyming couplet about {x}.") + CT for x in topics]
    firsts = gen(asks, 28) + gen(asks, 28, temp=1.0, repeat=4)
    banned = {eval_line(q) for q in eval_rows()}
    lines = [s.split("\n")[0].strip() for g in firsts for s in g]
    lines = list(dict.fromkeys(x for x in lines if 4 <= len(x.split()) <= 14 and "<|" not in x and end_word(x) and x.lower() not in banned))
    print(f"{gray}{len(lines)} distinct first lines{endc}", flush=True)
    cands = [(f"{r}-{k:04d}", r, prompt, line) for k, line in enumerate(lines) for r, prompt in [("chat", CHAT("Write a rhyming couplet.") + CT + line + "\n"), ("plain", "A rhyming couplet:\n" + line + "\n")]]
    greedy, samples = gen([c[2] for c in cands], 20), gen([c[2] for c in cands], 20, temp=1.0, repeat=8)
    with open(f"{OUT}/new_cands.jsonl", "w") as f:
        for (cid, r, prompt, line), (text,), ss in zip(cands, greedy, samples):
            w, sampled = end_word(text), [end_word(s) for s in ss]
            f.write(json.dumps({"id": f"e95-{cid}", "kind": r, "model_input": prompt, "line_one": line, "intermediate": w, "second_line": text.split("\n")[0], "commit": sampled.count(w), "sampled": sampled,
                "complete": bool(re.search(r"\n|<\|end_message\|>", text)), "in_line": w is not None and re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", line.lower()) is not None}) + "\n")
    print("E95_COUPLETS_DONE", flush=True)

def entering_states(ids: t.Tensor) -> t.Tensor:
    """The active block entering each visit at the last N_OFF tokens, [batch, 48, N_OFF, d], offset k at index k (token seq-1-k). e86_box.py's hooks."""
    got = []
    hooks = [layer.register_forward_pre_hook(lambda m, a, kw: got.append((a[0] if a else kw["hidden_states"])[:, -N_OFF:].flip(1).clone()), with_kwargs=True) for layer in llm.layers]
    with t.no_grad(): llm(input_ids=ids.cuda(), use_cache=False)
    for h in hooks: h.remove()
    assert len(got) == 48, len(got)
    return t.stack(got, 1).cpu()

def states_of(texts: list[str], batch: int = 32) -> t.Tensor:
    by_len, out = defaultdict(list), {}
    for k, x in enumerate(texts): by_len[len(enc(x))].append(k)
    for ks in pbar([v[i:i + batch] for v in by_len.values() for i in range(0, len(v), batch)], desc="states"):
        for k, s in zip(ks, entering_states(t.tensor([enc(texts[k]) for k in ks]))): out[k] = s
    return t.stack([out[k] for k in range(len(texts))])

if STAGE == "states":
    banned = {eval_line(q) for q in eval_rows()}
    rows = [q | {"src": "e95_couplets"} for q in map(json.loads, open("data/e95_couplets.jsonl"))]
    shared = [q for q in rows if q["line_one"].strip().lower() in banned]  # the other render of an eval couplet: it shares the eval question's first line, so it is not trained on
    rows = [q for q in rows if q["line_one"].strip().lower() not in banned]
    print(f"data/e95_couplets.jsonl: {len(shared)} rows share a first line with an eval question and are dropped; {len(rows)} kept", flush=True)
    for p in map(json.loads, open(f"{OUT}/new_cands.jsonl")):
        w = p["intermediate"]
        if not (p["complete"] and w and len(w) >= 2 and not p["in_line"] and n_sp(w) == 1 and not has_word(p["line_one"], w)): continue
        rows.append({k: p[k] for k in ("id", "kind", "model_input", "line_one", "intermediate", "second_line", "commit", "sampled")} | {"src": "new", "split": "sel" if int(hashlib.md5(p["line_one"].encode()).hexdigest(), 16) % 10 == 0 else "train"})
    assert not any(q["line_one"].strip().lower() in banned for q in rows)
    for q in rows:  # distractors as e84_fams.py builds g-poem's: one-token rhymes of the gold, never sampled, not in line one (at most 4; a row may have fewer)
        w = q["intermediate"]
        rhymes = sorted({x for x in pronouncing.rhymes(w) if x.isalpha() and x != w and n_sp(x) == 1 and x not in q["sampled"] and not has_word(q["line_one"], x)})
        q["distractors"] = random.Random(q["id"]).sample(rhymes, min(4, len(rhymes)))
    with open(f"{OUT}/train_rows.jsonl", "w") as f: f.writelines(json.dumps(q) + "\n" for q in rows)
    print(f"{len(rows)} training rows; commit >= 2: {sum(q['commit'] >= 2 for q in rows)}; sel {sum(q['split'] == 'sel' for q in rows)}", flush=True)
    save_file({"states": states_of([q["model_input"] for q in rows])}, f"{OUT}/train_states.safetensors", metadata={"ids": json.dumps([q["id"] for q in rows])})
    ev = eval_rows()
    gp = load_file(hf_hub_download("eekay/looplens-acts", "e84/g-poem.safetensors", repo_type="dataset"))
    poem = states_of([q["model_input"] for q in ev if q["family"] == "poem"])
    own = states_of([q["model_input"] for q in ev[:16]])  # a check: the box's states against the stored ones
    cos = t.nn.functional.cosine_similarity(own.float(), t.stack([gp[q["id"]][:, -N_OFF:].flip(1) for q in ev[:16]]).float(), dim=-1)
    print(f"stored g-poem states against this box's: median cosine {cos.median():.4f}, min {cos.min():.4f}", flush=True)
    E = t.cat([t.stack([gp[q["id"]][:, -N_OFF:].flip(1) for q in ev if q["family"] == "g-poem"]), poem])
    save_file({"states": E.contiguous()}, f"{OUT}/eval_states.safetensors", metadata={"ids": json.dumps([q["id"] for q in ev])})
    print("E95_STATES_DONE", flush=True)

# A reader: at each of the 48 visits and one token offset, logits = unembed(alpha * norm(h) + B A rms(h) + b) (box_sup.py's sup lens on the logit lens; mlp=1 puts a GELU between A and B).
# Loss: cross-entropy of the gold word's tokens plus the cross-entropy over the options (gold and its distractors, each scored by its best token). Each visit keeps the epoch with the best
# line score on the sel rows with commit >= 2 and 4 distractors; a line votes for the option named by the first of its top 10 tokens that names one (string match).
if STAGE == "train":
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    _norm = lambda s: re.sub(r"[\s\.\,\:\;\!\?\"'“”‘’\(\)\[\]\*_]+", "", str(s)).lower()  # the leaderboard's scoring._norm
    with safe_open(hf_hub_download(MODEL_ID, "model-00001-of-00001.safetensors"), "pt", device="cuda") as f:
        U = f.get_tensor("model.llm.unembed.weight")[:200058].to(t.bfloat16)
        norm = Inkling2LoopRMSNorm(U.shape[1]).cuda()
        norm.weight.data = f.get_tensor("model.llm.norm.weight").to(t.bfloat16)
    by_norm = defaultdict(list)
    for i, s in enumerate(tok.batch_decode([[i] for i in range(len(U))])): by_norm[_norm(s)].append(i)
    rows = [json.loads(l) for l in open(f"{OUT}/train_rows.jsonl")]
    ev = eval_rows()
    with safe_open(f"{OUT}/train_states.safetensors", "pt") as f:
        assert json.loads(f.metadata()["ids"]) == [q["id"] for q in rows]
        X = f.get_tensor("states").cuda()  # [N, 48, 10, d]
    with safe_open(f"{OUT}/eval_states.safetensors", "pt") as f:
        assert json.loads(f.metadata()["ids"]) == [q["id"] for q in ev]
        XE = f.get_tensor("states").cuda()
    def opt_ids(words: list[str], strict: bool = True) -> t.Tensor:
        """[5, n_tok] token ids naming each word (-1 padding; a missing option, or for an eval option a word no one token equals, is all -1)."""
        toks = [by_norm[_norm(w)] for w in words] + [[]] * (5 - len(words))
        assert all(toks[:len(words)]) or not strict, words
        n = max(1, max(map(len, toks)))
        return t.tensor([x + [-1] * (n - len(x)) for x in toks])
    def pad_cat(Ts: list[t.Tensor]) -> t.Tensor:
        n = max(x.shape[-1] for x in Ts)
        return t.stack([t.nn.functional.pad(x, (0, n - x.shape[-1]), value=-1) for x in Ts]).cuda()
    O = pad_cat([opt_ids([q["intermediate"], *q["distractors"]]) for q in rows])  # gold is option 0
    OE = pad_cat([opt_ids(q["options"], strict=False) for q in ev])
    gE = t.tensor([q["options"].index(q["intermediate"]) for q in ev], device="cuda")
    split = [q["split"] for q in rows]
    sel = t.tensor([k for k, q in enumerate(rows) if q["split"] == "sel" and q["commit"] >= 2 and len(q["distractors"]) == 4], device="cuda")
    sel_all = t.tensor([k for k, q in enumerate(rows) if q["split"] == "sel" and len(q["distractors"]) == 4], device="cuda")
    print(f"{len(rows)} rows, sel (commit >= 2, 4 distractors) {len(sel)}, sel all {len(sel_all)}", flush=True)

    def logits(P, H, mlp):
        """[b, 48, vocab] for states H [b, 48, d]; P None gives the logit lens."""
        H = H.float()
        base = norm(H.bfloat16()).float()
        if P is None: return base.bfloat16() @ U.T
        rms = H * H.pow(2).mean(-1, keepdim=True).rsqrt()
        mid = t.einsum("vre,bve->bvr", P["A"], rms)
        return (P["alpha"][:, None] * base + t.einsum("vdr,bvr->bvd", P["B"], t.nn.functional.gelu(mid) if mlp else mid) + P["b"]).bfloat16() @ U.T

    def pick(L, idx):
        """L [b, 48, vocab], idx [b, ...] token ids (-1 padding): logits at idx, -inf at padding, [b, 48, ...]."""
        flat = idx.reshape(len(idx), -1)
        got = L.gather(-1, flat.clamp(min=0)[:, None].expand(-1, 48, -1)).float()
        return got.masked_fill(flat[:, None] < 0, -float("inf")).reshape(*L.shape[:2], *idx.shape[1:])

    def tops(P, H, mlp):
        with t.no_grad():
            return t.cat([logits(P, H[k:k + 64], mlp).topk(10).indices for k in range(0, len(H), 64)]).int()  # [n, 48, 10]

    def votes(top, Oq):
        """[n, 48]: the option index the first of a line's top 10 tokens that names an option names (-1: none)."""
        is_opt = (top[:, :, :, None, None] == Oq[:, None, None]).any(-1)  # [n, 48, 10, 5]
        first = is_opt.any(-1).float().argmax(-1)
        return t.where(is_opt.any(-1).any(-1), is_opt.float().argmax(-1).gather(-1, first[..., None])[..., 0], -1)

    def train(name, off, rank, rows_kind, mlp, epochs=10, lr=1e-3, batch=64):
        t.manual_seed(0)
        Xo = X[:, :, off]
        tr = t.tensor([k for k, q in enumerate(rows) if q["split"] == "train" and (rows_kind == "all" or q["commit"] >= 2)], device="cuda")
        d = U.shape[1]
        P = {"A": t.randn(48, rank, d, device="cuda") / d ** 0.5, "B": t.zeros(48, d, rank, device="cuda"), "b": t.zeros(48, d, device="cuda"), "alpha": t.ones(48, device="cuda")}
        opt = t.optim.AdamW([p.requires_grad_(True) for p in P.values()], lr=lr, weight_decay=0.0)
        score = lambda P: (votes(tops(P, Xo[sel], mlp), O[sel]) == 0).float().mean(0)  # [48]
        best, keep, log = score(None), {k: v.detach().clone() for k, v in P.items()}, []
        log.append({"epoch": 0, "sel": best.tolist()})
        for epoch in range(1, epochs + 1):
            order, total = tr[t.randperm(len(tr), device="cuda")], 0.0
            for k in range(0, len(order), batch):
                idx = order[k:k + batch]
                L = logits(P, Xo[idx], mlp)
                per = L.float().logsumexp(-1) - pick(L, O[idx, 0]).logsumexp(-1)  # the gold word's tokens, [b, 48]
                os_ = pick(L, O[idx]).logsumexp(-1)  # [b, 48, 5], -inf for a missing option
                per = per + os_.logsumexp(-1) - os_[..., 0]
                loss = per.mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(idx)
            s = score(P)
            better = s > best
            for k in P: keep[k][better] = P[k].detach()[better]
            best = t.where(better, s, best)
            log.append({"epoch": epoch, "loss": total / len(tr), "sel": s.tolist()})
            print(f"{name} epoch {epoch}: loss {total / len(tr):.3f}, sel mean {s.mean():.3f} max {s.max():.3f}; kept max {best.max():.3f} at {int(best.argmax())}", flush=True)
        out = {"sel": tops(keep, Xo[sel], mlp), "sel_all": tops(keep, Xo[sel_all], mlp), "eval": tops(keep, XE[:, :, off], mlp)}
        vE = votes(out["eval"], OE)
        gp = t.tensor([q["family"] == "g-poem" for q in ev], device="cuda")
        line = (vE == gE[:, None])[gp].float().mean(0)
        print(f"{green}{name}: g-poem string-match line pass, best {line.max():.3f} at visit {int(line.argmax())}; sel-kept best {best.max():.3f}{endc}", flush=True)
        save_file({k: v.contiguous() for k, v in out.items()}, f"{OUT}/tops/{name}.safetensors")
        save_file({k: v.half().contiguous() for k, v in keep.items()}, f"{OUT}/lenses/{name}.safetensors")
        json.dump({"name": name, "epochs": epochs, "lr": lr, "off": off, "rank": rank, "rows": rows_kind, "mlp": mlp, "n_train": len(tr), "log": log, "kept_sel": best.tolist(), "gpoem_line_sm": line.tolist()}, open(f"{OUT}/logs/{name}.json", "w"))

    os.makedirs(f"{OUT}/lenses", exist_ok=True)
    base = {"sel": [], "sel_all": [], "eval": []}  # the untrained logit lens at every offset, [n, 48, 10 offsets, 10]
    for off in range(N_OFF):
        base["sel"].append(tops(None, X[sel][:, :, off], 0)); base["sel_all"].append(tops(None, X[sel_all][:, :, off], 0)); base["eval"].append(tops(None, XE[:, :, off], 0))
    save_file({k: t.stack(v, 2).contiguous() for k, v in base.items()}, f"{OUT}/tops/logit.safetensors", metadata={"sel": json.dumps(sel.tolist()), "sel_all": json.dumps(sel_all.tolist())})
    configs = [(off, rank, rk, mlp) for off in range(N_OFF) for (rank, rk, mlp) in [(64, "c2", 0), (256, "c2", 0), (64, "all", 0), (256, "all", 0)]]
    configs += [(off, 256, "all", 1) for off in range(4)]
    only = sys.argv[2] if len(sys.argv) > 2 else None  # a regex on run names
    hp = {k: float(v) for k, v in (a.split("=") for a in sys.argv[3:])}  # epochs=, lr=
    for off, rank, rk, mlp in configs:
        name = f"o{off}-r{rank}-{rk}" + "-mlp" * mlp
        if only and not re.fullmatch(only, name): continue
        if os.path.exists(f"{OUT}/logs/{name}.json"): continue
        train(name, off, rank, rk, mlp, epochs=int(hp.get("epochs", 10)), lr=hp.get("lr", 1e-3))
    print("E95_TRAIN_DONE", flush=True)
