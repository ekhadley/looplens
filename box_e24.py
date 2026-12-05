import sys

import torch as t
from safetensors.torch import save_file

from mechtools import *

from box_utils import load_model, fineweb_ids, run_visits, SEQ_LEN

# E24, the box side: states at read sites that acts/local and box_sup.py never read. From the repo root on a box with the weights:
#   python box_e24.py <set>[:all] ... [anchor]   for each data/<set>.jsonl, the states at the v2 entry's read position (a chat prompt's appended <|content_text|>, else the last token),
#                                                and for anchor the same sources at box_sup.py anchor's 3,000 FineWeb positions
# Sources are box_utils.run_visits's: 0 the embedding, 1+v the active block leaving visit v, 49+v the attention input at visit v, 97+v the MoE input at visit v.
# Each run writes runs/e24/<set>_sites.safetensors, key "cstates" [n, sources, d] ("states" for the anchor, as box_sup.py names them), with the run_visits indices in metadata "srcs": the 15 SITES, or with ":all" all 145.
# It also writes runs/e24/train/runs/sup/<set>_states.safetensors in box_sup.py's format, key "cstates" [n, 48, d], with the 15 SITES in slots 0-14 and the active block
# entering visit u in slot u for u >= 15. box_sup.py train, run from runs/e24/train (data/ there links to the repo's), then trains a sup lens whose slots 0-14 read the new
# sites and whose slots 15-47 repeat the entering-state lens. The visits are trained independently, so slots 15-47 are a control for the run.

SITES = [("leave", 17), ("leave", 29), ("leave", 41)] + [(kind, v) for kind in ("attn", "moe") for v in (12, 13, 24, 25, 36, 37)]
SRC = {"leave": 1, "attn": 49, "moe": 97}
SITE_SRCS = [SRC[kind] + v for kind, v in SITES]
SLOT_SRCS = SITE_SRCS + [6 if u in (18, 30) else u for u in range(15, 48)]  # run_visits source u is the state entering visit u, except 18 and 30, which enter with the prelude output
OUT, TRAIN = "runs/e24", "runs/e24/train/runs/sup"
BATCH = 32
os.makedirs(TRAIN, exist_ok=True)
if not os.path.exists("runs/e24/train/data"): os.symlink(os.path.abspath("data"), "runs/e24/train/data")
model, llm, tok = load_model()
checked = False

def states(ids, pos, srcs):
    """For ids [b, seq] at each row's position pos [b, p]: run_visits's sources srcs at those positions [b, p, len(srcs), d], and the 48 slots [b, p, 48, d]. The first call checks
    that run_visits's sources are the states entering each visit, read by a pre-hook as box_sup.py does, and says whether the state leaving 41 is the one entering 42."""
    global checked
    rows, entering = t.arange(len(ids))[:, None], []
    hooks = [layer.register_forward_pre_hook(lambda m, a, kw: entering.append((a[0] if a else kw["hidden_states"])[rows, pos]), with_kwargs=True) for layer in llm.layers]
    with t.no_grad():
        srcs_all, _ = run_visits(llm, ids.cuda())
    for h in hooks: h.remove()
    at = t.stack([s[rows, pos].to(t.bfloat16) for s in srcs_all], 2)  # [b, p, 145, d]; the attention and MoE inputs come in fp32
    if not checked:
        gap = [float((entering[u] - at[:, :, 6 if u in (18, 30) else u]).abs().max()) for u in range(48)]
        assert max(gap) == 0, f"run_visits's sources are not the entering states: {gap}"
        print(f"{cyan}check: run_visits's sources match the entering states at all 48 visits. Leaving 41 against entering 42: {float((at[:, :, 42] - entering[42]).abs().max()):.3g}{endc}", flush=True)
        checked = True
    return at[:, :, srcs].cpu(), at[:, :, SLOT_SRCS].cpu()

def save(name, ids, sites, srcs, slots, key="cstates"):
    """key is the name box_sup.py train reads: cstates for a question set (pos=content), states for the anchor."""
    meta = {"ids": json.dumps(ids), "srcs": json.dumps(srcs), "slots": json.dumps(SLOT_SRCS)}
    save_file({key: sites.contiguous()}, f"{OUT}/{name}_sites.safetensors", metadata=meta)
    save_file({key: slots.contiguous()}, f"{TRAIN}/{name}_states.safetensors", metadata=meta)
    print(f"{green}{name}: sites {tuple(sites.shape)}, slots {tuple(slots.shape)} saved{endc}", flush=True)

for name in sys.argv[1:]:
    if name == "anchor":  # box_sup.py anchor's positions: 5 random positions (past the first 16) of each of 600 FineWeb documents, from document 200 on
        g = t.Generator().manual_seed(0)
        got = [states(ids[None], t.randperm(SEQ_LEN - 16, generator=g)[None, :5] + 16, SITE_SRCS) for ids in pbar(fineweb_ids(tok, 200, 600), desc="anchor states")]
        save("anchor", [], t.cat([a[0] for a, _ in got]), SITE_SRCS, t.cat([b[0] for _, b in got]), key="states")
        continue
    name, srcs = (name[:-4], list(range(145))) if name.endswith(":all") else (name, SITE_SRCS)
    rows = [json.loads(l) for l in open(f"data/{name}.jsonl")]
    is_chat = [q["model_input"].endswith("<|message_model|>") for q in rows]
    enc = [tok(q["model_input"] + "<|content_text|>" * c, add_special_tokens=False)["input_ids"] for q, c in zip(rows, is_chat)]
    by_len = defaultdict(list)
    for k, ids in enumerate(enc): by_len[len(ids)].append(k)
    batches = [ks[i:i + BATCH] for ks in by_len.values() for i in range(0, len(ks), BATCH)]  # prompts of one length, so nothing is padded, as in box_sup.py states
    sites, slots = t.zeros(len(rows), len(srcs), 2304, dtype=t.bfloat16), t.zeros(len(rows), 48, 2304, dtype=t.bfloat16)
    for ks in pbar(batches, desc=f"states {name}"):
        ids = t.tensor([enc[k] for k in ks])
        a, b = states(ids, t.full((len(ks), 1), ids.shape[1] - 1), srcs)
        sites[ks], slots[ks] = a[:, 0], b[:, 0]
    save(name, [q["id"] for q in rows], sites, srcs, slots)
