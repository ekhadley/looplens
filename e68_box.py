import copy
import random
import sys

import torch as t
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask, create_sliding_window_causal_mask
from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance

from mechtools import *

from box_utils import load_model

# E68, box side: the patchscope. From the repo root on a box with the weights:
#   python e68_box.py check            identity checks of the patch code
#   python e68_box.py run <family> ... per question: its own next token, the logit lens and the J-lens at VISITS, rs-gen's lines 37-40, and the patchscope (the question's whole state at
#                                      the read position entering visit v put at the last position of each carrier at visit v; the carrier's next-token top 10); per family the mean state
#                                      patched in and each carrier unpatched -> runs/e68/<family><E68_SUFFIX>.json. E68_N caps the questions per family (seed 0, as E59 samples them).
# forward() is e59_box.py's copy of the text model's forward pass, with a callback at the entry of every visit that sees the whole state the pass carries (KEYS).

STAGE = sys.argv[1]
OUT = "runs/e68"
os.makedirs(OUT, exist_ok=True)
CT = "<|content_text|>"
VISITS = [24, 36, 40, 42, 44]
RS = [37, 38, 39, 40]
KEYS = ["hs", "bs", "pre_h", "pre_bs", "prev_bs", "prev_h"]
N = int(os.environ.get("E68_N", "200"))
SUFFIX = os.environ.get("E68_SUFFIX", "")
ROWS, TOKENS = 192, 12000  # per forward
model, llm, tok = load_model()
cfg = llm.config
s0, s1 = cfg.loop_layer_index_start, cfg.loop_layer_index_end
CHAT = lambda u: tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, reasoning_effort=0) + "<|message_model|>"  # utils.chat
CARRIERS = {
    "chat_empty": CHAT("") + CT,
    "chat_word": CHAT("Answer in one word.") + CT,
    "answer": "The answer is",
    "called": "It is called",
    "name": "Name:",
    "eq": "x = ",
    "ident": "cat cat\nParis Paris\nseven seven\nx",
    "identc": "cat: cat\nParis: Paris\nseven: seven\nx:",
}
ids_of = lambda s: tok(s, add_special_tokens=False)["input_ids"]

def forward(ids, at=None, cache=None):
    """Logits at the last position [b, vocab] (before the soft cap) for ids [b, seq], continuing cache if given, and the cache. at(u, S) is called at the entry of visit u."""
    emb = llm.embed_tokens(ids.cuda())
    cache = cache if cache is not None else DynamicCache(config=cfg)
    pos = (t.arange(ids.shape[1], device=emb.device) + cache.get_seq_length())[None]
    mk = dict(config=cfg, inputs_embeds=emb, attention_mask=None, cache=cache, position_ids=pos)
    masks = {"full_attention": create_causal_mask(**mk), "sliding_attention": create_sliding_window_causal_mask(**mk), "linear_attention": create_recurrent_attention_mask(**mk)}
    rel = {"full_attention": get_relative_distance(emb, cache, is_sliding=False), "sliding_attention": get_relative_distance(emb, cache, is_sliding=True)}
    if len(cache.layers) == cfg.num_hidden_layers:
        cache.layers += [copy.deepcopy(layer) for layer in cache.layers[s0:s1] * (cfg.loop_num_passes - 1)]
    S = dict(hs=emb, bs=emb.new_zeros(*emb.shape[:-1], 0, emb.shape[-1]), pre_h=None, pre_bs=None, prev_bs=None, prev_h=None)
    def step(u, L, loop_idx=None, offset=None):
        if at: at(u, S)
        kw = dict(attention_mask=masks[L.attention_type], relative_distance=rel[L.attention_type], conv_mask=masks["linear_attention"], cache=cache, position_ids=pos)
        if offset is None:
            new = L(S["hs"], S["bs"], **kw)
        else:
            new = L(S["hs"], S["bs"], llm.message_input(S["prev_bs"], S["prev_h"], loop_idx), cache_offset=offset, **kw)
        if L.is_block_boundary: S["bs"] = t.cat([S["bs"], S["hs"].unsqueeze(-2)], -2)
        S["hs"] = new
    for L in range(s0): step(L, llm.layers[L])
    S["pre_h"], S["pre_bs"] = S["hs"], S["bs"]
    n_pre = S["bs"].shape[-2]
    for L in range(s0, s1): step(L, llm.layers[L])
    for p in range(1, cfg.loop_num_passes):
        S["prev_bs"], S["prev_h"] = S["bs"][..., n_pre + 1:, :], S["hs"]
        S["hs"], S["bs"] = S["pre_h"], S["pre_bs"]
        offset = cfg.num_hidden_layers + (p - 1) * (s1 - s0) - s0
        for k, L in enumerate(range(s0, s1)): step(s0 + 12 * p + k, llm.layers[L], k, offset)
    for L in range(s1, cfg.num_hidden_layers): step(L + 24, llm.layers[L])
    h = llm.final_input(S["bs"][:, -1:], S["hs"][:, -1:])[0]
    return model.lm_head(llm.norm(h).to(emb.dtype))[:, -1].float(), cache

def top10(logits):
    return [[tok.decode([j]) for j in row] for row in logits.float().topk(10).indices.tolist()]

def chunks(rows, n_tok):
    size = max(1, min(ROWS, TOKENS // n_tok))
    return [rows[i:i + size] for i in range(0, len(rows), size)]

def capture(visits, store):
    """Callback that keeps every component at the last position at the given visits: store[u] = {key: [b, ...]} on the CPU."""
    def at(u, S):
        if u in visits: store[u] = {k: S[k][:, -1].clone().cpu() for k in KEYS if S[k] is not None}
    return at

def patch_at(specs):
    """Callback for a batch of one prompt's rows: specs[b] = (visit, {key: tensor}) puts that whole state at the last position of row b at the entry of the visit, or None."""
    def at(u, S):
        rows = [b for b, sp in enumerate(specs) if sp is not None and sp[0] == u]
        if not rows: return
        for k in KEYS:
            if S[k] is None: continue
            S[k] = S[k].clone()
            S[k][rows, -1] = t.stack([specs[b][1][k] for b in rows]).to(S[k].device, S[k].dtype)
    return at

if STAGE == "check":  # identity checks; prints the max abs difference of the logits
    rows = [json.loads(l) for l in open("data/e22_hop.jsonl")]
    by_len = defaultdict(list)
    for q in rows: by_len[len(ids_of(q["model_input"]))].append(q)
    n, group = max(by_len.items(), key=lambda kv: len(kv[1]))
    ids = t.tensor([ids_of(q["model_input"]) for q in group[:8]])
    host, donor = ids[:4], ids[4:8]
    with t.no_grad():
        ref = model(input_ids=ids.cuda(), use_cache=False, logits_to_keep=1).logits[:, -1].float()
        mine, _ = forward(ids)
        print(f"{cyan}copied forward against model(): max |logit diff| {float((model.logit_softcap(mine) - ref).abs().max()):.4f}, top-1 agree {(mine.argmax(-1) == ref.argmax(-1)).float().mean():.2f}{endc}", flush=True)
        caught = {}
        def keep(u, S):
            caught[u] = {k: None if S[k] is None else S[k].clone() for k in KEYS}
        d_logits, _ = forward(donor, keep)
        for v in [0, 24, 36, 40, 42, 44]:
            def swap_all(u, S, v=v):
                if u == v:
                    for k in KEYS:
                        if S[k] is not None: S[k] = caught[v][k].clone()
            s_logits, _ = forward(host, swap_all)
            print(f"{cyan}every component at every position swapped at visit {v}: max |logit diff| to the donor's own {float((s_logits - d_logits).abs().max()):.4f}{endc}", flush=True)
        h_logits, _ = forward(host)
        own = {}
        forward(host, capture(VISITS, own))
        for v in VISITS:
            s_logits, _ = forward(host, patch_at([(v, {k: x[b] for k, x in own[v].items()}) for b in range(4)]))
            print(f"{cyan}patch_at of the host's own last-position state at {v}: max |logit diff| {float((s_logits - h_logits).abs().max()):.4f}{endc}", flush=True)
        # the run's path: a host's state patched into a batch of copies of itself, mixed with rows patched at other visits and unpatched rows
        rep, own7 = host[:1].repeat(len(VISITS) + 2, 1), {}
        u_logits, _ = forward(rep, capture(VISITS, own7))
        specs = [(v, {k: x[b] for k, x in own7[v].items()}) for b, v in enumerate(VISITS)] + [None, (99, {})]
        s_logits, _ = forward(rep, patch_at(specs))
        print(f"{cyan}mixed batch of host 0 patched with itself at {VISITS} and unpatched, against the same batch unpatched: max |logit diff| {float((s_logits - u_logits).abs().max()):.4f}; "
            f"against host 0 in the batch of 4 (other batch shape, bf16 routes may differ): {float((s_logits - h_logits[:1]).abs().max()):.4f}{endc}", flush=True)
        # a donor's last-position state into the host at every visit of the run: the host's next token against the donor's own
        for v in VISITS:
            dst = {k: x[:, -1] for k, x in caught[v].items() if x is not None}
            s_logits, _ = forward(host, patch_at([(v, {k: x[b] for k, x in dst.items()}) for b in range(4)]))
            print(f"{gray}donor's last-position state into the host at {v}: top-1 equals the donor's own on {(s_logits.argmax(-1) == d_logits.argmax(-1)).float().mean():.2f}, the host's own on {(s_logits.argmax(-1) == h_logits.argmax(-1)).float().mean():.2f}{endc}", flush=True)
        for name, c in CARRIERS.items():
            print(f"{gray}carrier {name}: {[tok.decode([i]) for i in ids_of(c)]}; prior top 10 {top10(forward(t.tensor([ids_of(c)]))[0])[0]}{endc}", flush=True)

def load_family(fam):
    """[(row, ids)] of the family, read at the last token (a chat prompt that stops at <|message_model|> gets <|content_text|> appended, as the entries read it)."""
    if fam == "hop": rows = [json.loads(l) for l in open("data/e22_hop.jsonl")]
    if fam == "arith": rows = [q for q in map(json.loads, open("data/arith2.jsonl")) if q["render"] == "eq"]
    if fam == "broad": rows = [json.loads(l) for l in open("data/broad.jsonl")]
    if fam in ("chain", "mmh"): rows = [q for q in map(json.loads, open("data/cand.jsonl")) if q["family"] == fam]
    rows = random.Random(0).sample(rows, min(N, len(rows)))
    return [(q, ids_of(q["model_input"] + CT * q["model_input"].endswith("<|message_model|>"))) for q in rows]

if STAGE == "run":
    R = {k: v.cuda().float() for k, v in load_file(hf_hub_download("eekay/looplens-sup", "e55-rsg/rsg-r16.safetensors", token=os.environ["HF_TOKEN"])).items()}
    assert R["X"].shape[0] == 5, R["X"].shape  # rs-gen's maps for visits 37-41; lines 37-40 are read
    with safe_open(hf_hub_download("eekay/looplens-jlens", "jlens-final-fw160/jlens.safetensors", token=os.environ["HF_TOKEN"]), "pt") as f:
        J = {u: f.get_slice("J_mean")[u].cuda().float() for u in VISITS}  # source u is the state entering visit u for these visits
    def rs_edit(k, h):
        x = h.float()
        s = x.pow(2).mean(-1, keepdim=True).sqrt()
        return (x + s * ((x / s) @ R["X"][k] @ R["Y"][k] + R["z"][k])).to(h.dtype)
    def rs_at(ks):
        """rs-gen: row b's last position edited at the entry of visit RS[ks[b]]."""
        def at(u, S):
            rows = [b for b, k in enumerate(ks) if RS[k] == u]
            if rows:
                S["hs"] = S["hs"].clone()
                S["hs"][rows, -1] = t.stack([rs_edit(ks[b], S["hs"][b, -1]) for b in rows])
        return at
    lens_top = lambda h: top10(model.lm_head(llm.norm(h.cuda())))
    jlens_top = lambda h, u: top10(model.lm_head(llm.norm((h.cuda().float() @ J[u].T).to(h.dtype))))
    cids = {name: ids_of(c) for name, c in CARRIERS.items()}

    for fam in sys.argv[2:]:
        items = load_family(fam)
        print(f"{purple}=== {fam}: {len(items)} prompts ==={endc}", flush=True)
        base, states = {}, {}
        groups = defaultdict(list)
        for q, ids in items: groups[len(ids)].append((q, ids))
        with t.no_grad():
            for n, group in pbar(list(groups.items()), desc=f"{fam} questions"):
                for part in chunks(group, n * 4):
                    ids = t.tensor([x[1] for x in part])
                    st = {}
                    logits, _ = forward(ids, capture(VISITS, st))
                    rs_ks = [k for _ in part for k in range(len(RS))]
                    rs = top10(forward(ids.repeat_interleave(len(RS), 0), rs_at(rs_ks))[0])
                    nxt = top10(logits)
                    for b, (q, _) in enumerate(part):
                        states[q["id"]] = {u: {k: x[b] for k, x in st[u].items()} for u in VISITS}
                        base[q["id"]] = {"next": nxt[b], "logit": {u: lens_top(st[u]["hs"][b:b + 1])[0] for u in VISITS}, "jlens": {u: jlens_top(st[u]["hs"][b:b + 1], u)[0] for u in VISITS},
                            "rs": {RS[k]: rs[len(RS) * b + k] for k in range(len(RS))}}
            mean = {u: {k: t.stack([states[q["id"]][u][k].float() for q, _ in items]).mean(0).to(t.bfloat16) for k in states[items[0][0]["id"]][u]} for u in VISITS}
            ps, ps_mean, prior = defaultdict(dict), {}, {}
            for name, c in pbar(list(cids.items()), desc=f"{fam} carriers"):
                prior[name] = top10(forward(t.tensor([c]))[0])[0]
                rows = [(q["id"], u) for q, _ in items for u in VISITS] + [(None, u) for u in VISITS]
                for part in chunks(rows, len(c)):
                    specs = [(u, mean[u] if i is None else states[i][u]) for i, u in part]
                    out = top10(forward(t.tensor([c] * len(part)), patch_at(specs))[0])
                    for (i, u), o in zip(part, out):
                        if i is None: ps_mean.setdefault(name, {})[u] = o
                        else: ps[i].setdefault(name, {})[u] = o
        meta = {q["id"]: {k: q.get(k) for k in ["family", "intermediate", "answer", "options", "model_input", "task_type", "rules", "groups"]} for q, _ in items}
        json.dump({"items": meta, "carriers": {k: [tok.decode([i]) for i in v] for k, v in cids.items()}, "prior": prior, "base": base, "ps": ps, "ps_mean": ps_mean}, open(f"{OUT}/{fam}{SUFFIX}.json", "w"), ensure_ascii=False)
        print(f"{green}{fam}: saved {OUT}/{fam}{SUFFIX}.json; patchscope top-1 at 44 equals the logit lens's at 44 on " + ", ".join(f"{name} {np.mean([ps[i][name][44][0] == base[i]['logit'][44][0] for i in ps]):.2f}" for name in cids) + endc, flush=True)
