import copy
import random
import re
import sys

import torch as t
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask, create_sliding_window_causal_mask
from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance

from mechtools import *

from box_utils import load_model

# E59, box side: the full-position swap. From the repo root on a box with the weights:
#   python e59_box.py check              identity checks of the swap code (see the stage)
#   python e59_box.py poem               generate couplet first lines and gate them on the model's own second lines -> data/e59_poem.jsonl
#   python e59_box.py run <family> ...   baseline and swapped runs of one family -> runs/e59/<family>.json
# forward() is the text model's own forward pass (Inkling2LoopTextModel.forward, copied) with a callback at the entry of every visit u that sees the whole state the
# forward carries: the active block (hs), the completed blocks (bs), the pre-loop copies that passes 2 and 3 restart from (pre_h, pre_bs) and, on passes 2 and 3, the previous
# pass's block sums that every message of the pass is read from (prev_bs, prev_h). A full swap at visit v replaces all six at the read position with a donor's; an active swap
# replaces hs alone (as E26's swap did; the pre-loop copy is left as the host's, so at 6 and 18 the later passes restart from the host's prelude output).
# Continuations run on the cache of the swapped prompt pass: later tokens see the read position's keys and values from the donor at visits >= v and from the host below v.

STAGE = sys.argv[1]
OUT = "runs/e59"
os.makedirs(OUT, exist_ok=True)
CT = "<|content_text|>"
SWAP_VISITS = [6, 12, 18, 24, 30, 36, 37, 40, 42, 44, 46]
READ = [43, 44, 45, 46, 47]
RS = [37, 38, 39, 40]
KEYS = ["hs", "bs", "pre_h", "pre_bs", "prev_bs", "prev_h"]
N_HOSTS = 200
NEW = {"hop": 12, "arith": 12, "broad": 12, "story": 24, "poem": 20, "poemlo": 20, "poembank": 20}
ROWS, TOKENS = 192, 12000  # per forward
MODES = os.environ.get("E59_MODES", "full,active").split(",")  # full, active, or tail<K>: everything at the last K positions (full at each)
SUFFIX = os.environ.get("E59_SUFFIX", "")  # output runs/e59/<family><suffix>.json; with a suffix the donors are those of runs/e59/<family>.json
model, llm, tok = load_model()
cfg = llm.config
s0, s1 = cfg.loop_layer_index_start, cfg.loop_layer_index_end
CHAT = lambda u: tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, reasoning_effort=0) + "<|message_model|>"  # utils.chat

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

def generate(ids, n, at=None, temp=0.0):
    """The prompt pass (with at) and n - 1 more greedy or sampled tokens on its cache: (first-pass logits [b, vocab], new token ids [b, n])."""
    logits, cache = forward(ids, at)
    first, out = logits, []
    for i in range(n):
        nxt = logits.argmax(-1) if temp == 0 else t.multinomial((model.logit_softcap(logits) / temp).softmax(-1), 1)[:, 0]
        out.append(nxt)
        if i < n - 1: logits, cache = forward(nxt[:, None], cache=cache)
    return first, t.stack(out, 1)

def top10(logits):
    return [[tok.decode([j]) for j in row] for row in logits.float().topk(10).indices.tolist()]

def chunks(rows, n_tok):
    size = max(1, min(ROWS, TOKENS // n_tok))
    return [rows[i:i + size] for i in range(0, len(rows), size)]

def end_word(text):
    """The last word of the first line of a continuation, lowercased, or None if the line has no word."""
    line = re.split(r"\n|<\|", text)[0]
    words = re.findall(r"[A-Za-z']+", line)
    return words[-1].lower().strip("'") if words else None

if STAGE == "check":  # identity checks; prints the max abs difference of the logits and whether the greedy continuations agree
    rows = [json.loads(l) for l in open("data/e22_hop.jsonl")]
    by_len = defaultdict(list)
    for q in rows: by_len[len(tok(q["model_input"], add_special_tokens=False)["input_ids"])].append(q)
    n, group = max(by_len.items(), key=lambda kv: len(kv[1]))
    ids = t.tensor([tok(q["model_input"], add_special_tokens=False)["input_ids"] for q in group[:8]])
    host, donor = ids[:4], ids[4:8]
    with t.no_grad():
        ref = model(input_ids=ids.cuda(), use_cache=False, logits_to_keep=1).logits[:, -1].float()
        mine, _ = forward(ids)
        print(f"{cyan}copied forward against model(): max |logit diff| {float((model.logit_softcap(mine) - ref).abs().max()):.4f}, top-1 agree {(mine.argmax(-1) == ref.argmax(-1)).float().mean():.2f}{endc}", flush=True)
        _, g_ref = generate(ids, 8)
        full = model(input_ids=t.cat([ids, g_ref[:, :-1].cpu()], 1).cuda(), use_cache=False).logits.float().argmax(-1)[:, n - 1:]
        print(f"{cyan}cached greedy continuation against full re-forward argmax: agree {(full.cpu() == g_ref.cpu()).float().mean():.3f}{endc}", flush=True)
        # capture every component at every position at each visit from the donors' own pass
        caught = {}
        def keep(u, S):
            caught[u] = {k: None if S[k] is None else S[k].clone() for k in KEYS}
        forward(donor, keep)
        d_logits, d_gen = generate(donor, 8)
        for v in [0, 6, 18, 24, 40, 44]:
            def swap_all(u, S, v=v):
                if u == v:
                    for k in KEYS:
                        if S[k] is not None: S[k] = caught[v][k].clone()
            s_logits, s_gen = generate(host, 8, swap_all)
            print(f"{cyan}every component at every position swapped at visit {v}: max |logit diff| to the donor's own {float((s_logits - d_logits).abs().max()):.4f}, continuations equal {(s_gen == d_gen).float().mean():.3f}{endc}", flush=True)
        h_logits, h_gen = generate(host, 8)
        own = {}
        def keep_last(u, S):
            own[u] = {k: None if S[k] is None else S[k][:, -1].clone() for k in KEYS}
        forward(host, keep_last)
        for v in [12, 24, 36, 40, 44]:
            for mode in ["full", "active"]:
                def self_swap(u, S, v=v, mode=mode):
                    if u == v:
                        for k in (KEYS if mode == "full" else ["hs"]):
                            if S[k] is not None:
                                S[k] = S[k].clone()
                                S[k][:, -1] = own[v][k]
                s_logits, s_gen = generate(host, 8, self_swap)
                print(f"{cyan}{mode} swap of the host with itself at {v}: max |logit diff| {float((s_logits - h_logits).abs().max()):.4f}, continuations equal {(s_gen == h_gen).float().mean():.3f}{endc}", flush=True)

TOPICS = ("the ocean, a lighthouse, autumn leaves, a winter morning, a city at night, a train journey, a garden, the moon, a thunderstorm, a cat, a dog, an old house, a river, the desert, a mountain, "
    "a library, a birthday, a wedding, a farmer, a soldier, a baker, a fisherman, a clock, a candle, a mirror, a bridge, the stars, a forest, a snowman, a kite, a ship, a horse, an owl, a fox, "
    "bees, a spider, a rose, the rain, the wind, a fire, a teacher, a child's first day of school, friendship, a broken heart, coffee, tea, bread, an apple tree, the harvest, spring, summer, "
    "a beach, a sailor, a pirate, a dragon, a king, a queen, a castle, a knight, a wizard, a robot, a rocket, the sun, a rainbow, a volcano, an island, a whale, a penguin, a lion, an elephant, "
    "a mouse, a frog, a pond, a swan, a crow, a garden gnome, a scarecrow, a bicycle, a car, a city bus, an airport, a hospital, a nurse, a doctor, a painter, a poet, a singer, a piano, a violin, "
    "a drum, a dance, a football match, a race, a marathon, a chess game, a puzzle, a letter, a phone call, a photograph, a museum, a market, a bakery, a kitchen, a soup, a picnic, a feast, "
    "a holiday, Christmas, Halloween, New Year, a storm at sea, a shipwreck, a treasure map, a cave, a mine, a miner, gold, silver, a ring, a crown, a sword, a shield, a battle, peace, war, "
    "time, memory, a dream, sleep, the dawn, the dusk, midnight, a shadow, a ghost, a graveyard, a church bell, a prayer, hope, fear, courage, a hero, a villain, a thief, a detective, a mystery, "
    "a secret, a promise, a lie, the truth, money, a bank, a merchant, a tailor, a shoe, a hat, a coat, a scarf, a blanket, a bed, a pillow, a window, a door, a key, a lock, a garden gate, a fence, "
    "a road, a map, a compass, a journey home, an empty room, a crowded room, a party, a balloon, a cake, ice cream, chocolate, a strawberry, a lemon, a pumpkin, a carrot, a cow, a pig, a goat, "
    "a sheep, a barn, a tractor, a field of wheat, a windmill, a waterfall, a glacier, the arctic, a jungle, a parrot, a monkey, a tiger, a snake, a turtle, a crab, a shell, a pearl, a wave, the tide, "
    "a storm cloud, a fog, a frost, a fireplace, a lantern, a star map, a telescope, an astronaut, a planet, a comet, a meteor shower").split(", ")

if STAGE == "poem":  # couplet first lines in the model's own words (its greedy and one sampled reply to "Write a rhyming couplet about <topic>."), rendered as the bank's poem items are
    # (the couplet as the reply to "Write a rhyming couplet.", and plain "A rhyming couplet:\n"), cut after line one's newline. Gate: the greedy second line ends on a word that
    # is not in line one and that at least 3 of 8 sampled second lines (temperature 1) also end on. The gold is that word.
    random.seed(0)
    t.manual_seed(0)
    asks = [CHAT(f"Write a rhyming couplet about {x}.") + CT for x in TOPICS]
    lines = []
    with t.no_grad():
        for temp in [0.0, 1.0]:
            groups = defaultdict(list)
            for a in asks: groups[len(tok(a, add_special_tokens=False)["input_ids"])].append(a)
            for n, group in pbar(list(groups.items()), desc=f"first lines t={temp}"):
                for part in chunks(group, n):
                    _, g = generate(t.tensor([tok(a, add_special_tokens=False)["input_ids"] for a in part]), 28, temp=temp)
                    for a, row in zip(part, g.tolist()):
                        line = tok.decode(row).split("\n")[0].strip()
                        if 4 <= len(line.split()) <= 14 and "<|" not in line and end_word(line): lines.append((a, line))
    lines = list(dict((line, (a, line)) for a, line in lines).values())
    print(f"{gray}{len(lines)} distinct first lines{endc}", flush=True)
    cands = [(f"{r}-{k:03d}", r, prompt, line) for k, (a, line) in enumerate(lines) for r, prompt in [("chat", CHAT("Write a rhyming couplet.") + CT + line + "\n"), ("plain", "A rhyming couplet:\n" + line + "\n")]]
    kept, allc = [], []
    with t.no_grad():
        groups = defaultdict(list)
        for c in cands: groups[len(tok(c[2], add_special_tokens=False)["input_ids"])].append(c)
        for n, group in pbar(list(groups.items()), desc="gate"):
            for part in chunks(group, n * 9):
                ids = t.tensor([tok(c[2], add_special_tokens=False)["input_ids"] for c in part])
                _, greedy = generate(ids, 20)
                _, samples = generate(ids.repeat_interleave(8, 0), 20, temp=1.0)
                for j, (cid, r, prompt, line) in enumerate(part):
                    text = tok.decode(greedy[j].tolist())
                    w = end_word(text)
                    sampled = [end_word(tok.decode(s)) for s in samples[8 * j:8 * j + 8].tolist()]
                    complete = bool(re.search(r"\n|<\|end_message\|>", text))
                    in_line = w is not None and re.search(rf"(?<![a-z]){w}(?![a-z])", line.lower()) is not None
                    row = {"id": f"e59poem-{cid}", "family": "poem", "kind": r, "model_input": prompt, "line_one": line, "intermediate": w, "answer": w, "second_line": text.split("\n")[0], "commit": sampled.count(w), "sampled": sampled, "complete": complete, "in_line": in_line}
                    allc.append(row)
                    if complete and w and len(w) >= 2 and not in_line and sampled.count(w) >= 3: kept.append(row)
    with open("data/e59_poem.jsonl", "w") as f:
        for q in kept: f.write(json.dumps(q) + "\n")
    with open("data/e59_poem_cands.jsonl", "w") as f:
        for q in allc: f.write(json.dumps(q) + "\n")
    print(f"{green}data/e59_poem.jsonl: {len(kept)} of {len(cands)} kept {dict(Counter(q['kind'] for q in kept))}{endc}", flush=True)

def load_family(fam):
    """[(row, ids)] of the family, read at the last token (a chat prompt that stops at <|message_model|> gets <|content_text|> appended, as v5 reads it)."""
    if fam == "hop": rows = [json.loads(l) for l in open("data/e22_hop.jsonl")]
    if fam == "arith": rows = [q for q in map(json.loads, open("data/arith2.jsonl")) if q["render"] == "eq"]
    if fam == "broad": rows = [json.loads(l) for l in open("data/broad.jsonl")]
    if fam == "story": rows = [q for s in ["cand", "cand2"] for q in map(json.loads, open(f"data/{s}.jsonl")) if q["family"] in ("assoc", "rba")]
    if fam == "poem": rows = [json.loads(l) for l in open("data/e59_poem.jsonl")]
    if fam == "poemlo": rows = [json.loads(l) for l in open("data/e59_poem_lo.jsonl")]  # generated couplets whose greedy rhyme 2 of 8 samples share (written on Tav from data/e59_poem_cands.jsonl)
    if fam == "poembank": rows = [q for q in map(json.loads, open("data/cand2.jsonl")) if q["family"] == "poem"]
    rows = random.Random(0).sample(rows, min(N_HOSTS, len(rows)))
    return [(q, tok(q["model_input"] + CT * q["model_input"].endswith("<|message_model|>"), add_special_tokens=False)["input_ids"]) for q in rows]

if STAGE == "run":
    W = load_file(hf_hub_download("eekay/looplens-sup", "v2-routed/lens.safetensors", token=os.environ["HF_TOKEN"]), device="cuda")
    R = {k: v.cuda().float() for k, v in load_file(hf_hub_download("eekay/looplens-sup", "e55-rsg/rsg-r16.safetensors", token=os.environ["HF_TOKEN"])).items()}
    assert R["X"].shape[0] == 5, R["X"].shape  # rs-gen's maps for visits 37-41; lines 37-40 are read
    def gen_lens(h, v):
        """The v2 general lens (gen2-L-a1, fp16 in the entry's file): unembed(alpha norm(h) + B A rms(h) + b), as box_restart.py."""
        A, B, b, alpha = (W[f"gen.v{v}.{k}"].float() for k in ("A", "B", "b", "alpha"))
        x = h.float()
        rms = x * x.pow(2).mean(-1, keepdim=True).rsqrt()
        return model.lm_head((alpha * llm.norm(h).float() + rms @ A.T @ B.T + b).to(h.dtype)).float()
    def rs_edit(k, h):
        x = h.float()
        s = x.pow(2).mean(-1, keepdim=True).sqrt()
        return (x + s * ((x / s) @ R["X"][k] @ R["Y"][k] + R["z"][k])).to(h.dtype)

    def make_at(p, specs, states=None, lens=None):
        """The callback for a batch whose rows all read position p. specs[b] = (visit, mode, donor state {visit: {key: [.., d]}}) or None, and an optional rs-gen edit
        (rs visit k index) as specs[b][3]. Swap first, then the edit, then keep the states the lenses read and (states) the donor states at SWAP_VISITS."""
        def at(u, S):
            for b, sp in enumerate(specs):
                if sp is None: continue
                v, mode, D = sp[:3]
                if v == u:
                    K = int(mode[4:]) if mode.startswith("tail") else 1
                    for k in (["hs"] if mode == "active" else KEYS):
                        if S[k] is None: continue
                        assert S[k][b, p - K + 1:p + 1].shape == D[v][k][-K:].shape, (k, u, S[k].shape, D[v][k].shape)
                        S[k] = S[k].clone()
                        S[k][b, p - K + 1:p + 1] = D[v][k][-K:].cuda()
                if len(sp) > 3 and RS[sp[3]] == u:
                    S["hs"] = S["hs"].clone()
                    S["hs"][b, p] = rs_edit(sp[3], S["hs"][b, p])
            if lens is not None and u in READ: lens[u] = S["hs"][:, p].clone()
            if states is not None and u in SWAP_VISITS:
                for b in range(S["hs"].shape[0]):
                    states[b][u] = {k: S[k][b, p - 3:p + 1].clone().cpu() for k in KEYS if S[k] is not None}  # the last 4 positions
        return at

    def readouts(ids, p, specs, n_new, keep_states=False):
        """For rows ids [b, seq] with swap specs: next-token top 10, the greedy continuation, and the logit lens and the general lens at READ (top 10 each)."""
        lens, states = {}, ([{} for _ in specs] if keep_states else None)
        first, g = generate(ids, n_new, make_at(p, specs, states, lens))
        out = []
        for b in range(len(specs)):
            out.append({"next": top10(first[b:b + 1])[0], "cont": tok.decode(g[b].tolist()),
                "logit": {v: top10(model.lm_head(llm.norm(lens[v][b:b + 1])).float())[0] for v in READ},
                "gen": {v: top10(gen_lens(lens[v][b:b + 1], v))[0] for v in READ}})
        return out, states

    def rs_readouts(ids, p, specs):
        """rs-gen's lines at RS: one copy of each row per line, swapped (if the spec says so) and then edited. [b] of {rs visit: top 10}."""
        rows = [(b, k) for b in range(len(specs)) for k in range(len(RS))]
        out = [{} for _ in specs]
        for part in chunks(rows, ids.shape[1]):
            sp = [((None, None, None) if specs[b] is None else specs[b][:3]) + (k,) for b, k in part]
            sp = [(10 ** 3, "active", {}, k) if s[0] is None else s for s, (b, k) in zip(sp, part)]  # no swap: a visit that never comes
            logits, _ = forward(ids[[b for b, _ in part]], make_at(p, sp))
            for (b, k), row in zip(part, top10(logits)): out[b][RS[k]] = row
        return out

    for fam in sys.argv[2:]:
        items = load_family(fam)
        qs = {q["id"]: q for q, _ in items}
        n_new = NEW[fam]
        base, states = {}, {}
        print(f"{purple}=== {fam}: {len(items)} prompts ==={endc}", flush=True)
        groups = defaultdict(list)
        for q, ids in items: groups[len(ids)].append((q, ids))
        with t.no_grad():
            for n, group in pbar(list(groups.items()), desc=f"{fam} baseline"):
                for part in chunks(group, n):
                    ids = t.tensor([x[1] for x in part])
                    out, st = readouts(ids, n - 1, [None] * len(part), n_new, keep_states=True)
                    rs = rs_readouts(ids, n - 1, [None] * len(part))
                    for (q, _), o, s, r in zip(part, out, st, rs):
                        base[q["id"]], states[q["id"]] = {**o, "rs": r}, s
            # donors: within the family (assoc with assoc, rba with rba), the next prompt of a shuffled order whose intermediate and answer differ from the host's, and whose
            # own greedy continuation starts with another word (for poems: whose own second line ends on another word); the continuation condition is dropped if no prompt meets it
            nm = lambda x: str(x).strip().lower()
            key = (lambda i: end_word(base[i]["cont"])) if fam.startswith("poem") else (lambda i: (re.findall(r"\w+", base[i]["cont"].lower()) or [""])[0])
            order = list(qs)
            random.Random(1).shuffle(order)
            donor = {}
            if SUFFIX: donor = json.load(open(f"{OUT}/{fam}.json"))["donor"]
            for a, i in enumerate([] if SUFFIX else order):
                ok = [j for j in order[a + 1:] + order[:a] if qs[j]["family"] == qs[i]["family"] and nm(qs[j]["intermediate"]) != nm(qs[i]["intermediate"]) and (qs[i]["answer"] is None or nm(qs[j]["answer"]) != nm(qs[i]["answer"]))]
                donor[i] = next((j for j in ok if key(j) != key(i)), ok[0])
            swapped = {}
            configs = [(v, m) for v in SWAP_VISITS for m in MODES]
            for n, group in pbar(list(groups.items()), desc=f"{fam} swaps"):
                rows = [(q["id"], ids, v, m) for q, ids in group for v, m in configs]
                for part in chunks(rows, n):
                    ids = t.tensor([r[1] for r in part])
                    specs = [(v, m, states[donor[i]]) for i, _, v, m in part]
                    out, _ = readouts(ids, n - 1, specs, n_new)
                    early = [k for k, r in enumerate(part) if r[2] <= RS[0]]
                    rs = rs_readouts(ids[early], n - 1, [specs[k] for k in early]) if early else []
                    rs = dict(zip(early, rs))
                    for k, ((i, _, v, m), o) in enumerate(zip(part, out)):
                        swapped.setdefault(i, {}).setdefault(m, {})[v] = {**o, "rs": rs.get(k)}
        meta = {i: {k: q.get(k) for k in ["family", "intermediate", "answer", "kind", "groups", "gold_token", "commit", "options"]} for i, q in qs.items()}
        json.dump({"items": meta, "donor": donor, "base": base, "swap": swapped}, open(f"{OUT}/{fam}{SUFFIX}.json", "w"), ensure_ascii=False)
        follow = np.mean([end_word(swapped[i][MODES[0]][42]["cont"]) == end_word(base[donor[i]]["cont"]) for i in qs]) if fam.startswith("poem") else np.mean([swapped[i][MODES[0]][42]["next"][0] == base[donor[i]]["next"][0] for i in qs])
        print(f"{green}{fam}: saved {OUT}/{fam}{SUFFIX}.json; {MODES[0]} swap at 42, the model follows the donor's own {'line-two end word' if fam.startswith('poem') else 'top token'} on {follow:.2f}{endc}", flush=True)
