#%% E49: top 10 ids of the lenses that need no weights, for the lineup tests of E45's two changes and the contrast line.
#   python e49_tops.py box <set>       clean, broad: from the box states (runs/sup/<set>_states.safetensors), the states v5's local readouts of these sets were made from:
#                                      a chat prompt at the appended <|content_text|> (cstates), plain text at the last token (states). Lenses logit, jmean, gen at all 48 visits.
#   python e49_tops.py local           clean's plain text from acts/local (NDIF) at the last token and where the last word starts (word_start), same lenses.
#   python e49_tops.py contrast <set>  chat prompts: the contrast line at visits 40-47, among gen's top 50 the 10 with the largest log p(gen) - log p(logit).
#                                      cand, cand2 from acts/e45 (its last position is the appended token); clean, broad from the box cstates.
# Output runs/e49/<what>_<set>.pt: {question id: {name: [48 or 8, 10] int tensor}}.
import sys

from safetensors import safe_open

from mechtools import *

from utils import tok, local, logit_lens, fitted_jlens, data
from lineups import sup_lens, VOCAB

CONTRAST_VISITS = list(range(40, 48))
os.makedirs("runs/e49", exist_ok=True)

def is_chat(q):
    return q["model_input"].endswith("<|message_model|>")

def word_start(ids):
    """The index of the token where the prompt's last word starts, or None when the last token starts a word itself (leading space) or is not a letter or digit piece.
    Walks back while a token has no leading space and the token before it ends in a letter or digit."""
    j = len(ids) - 1
    if not VOCAB[ids[j]][:1].isalnum(): return None
    while j > 0 and not VOCAB[ids[j]][:1].isspace() and VOCAB[ids[j - 1]][-1:].isalnum(): j -= 1
    return j

def lenses():
    return {"logit": logit_lens, "jmean": fitted_jlens(range(48)), "gen": sup_lens("gen2-L-a1")[0]}

def top10(L, h):
    """{lens: [48, 10]} for h [48, d]."""
    return {k: f(local, h.cuda()).float().topk(10).indices.int().cpu() for k, f in L.items()}

def contrast(L, h):
    """[8, 10]: at CONTRAST_VISITS, among gen's top 50 tokens the 10 with the largest log p(gen) - log p(logit)."""
    h = h.cuda()
    g = L["gen"](local, h).float()[CONTRAST_VISITS].log_softmax(-1)  # the sup lens takes all 48 visits at once
    l = logit_lens(local, h[CONTRAST_VISITS]).float().log_softmax(-1)
    cand = g.topk(50).indices
    diff = g.gather(1, cand) - l.gather(1, cand)
    return cand.gather(1, diff.topk(10).indices).int().cpu()

def box_states(s):
    f = safe_open(f"runs/sup/{s}_states.safetensors", "pt")
    ids = json.loads(f.metadata()["ids"])
    return f, {i: k for k, i in enumerate(ids)}

if __name__ == "__main__" and sys.argv[1] == "box":
    s = sys.argv[2]
    qs, (f, row), L = data.read_questions(f"data/{s}.jsonl"), box_states(sys.argv[2]), lenses()
    C, S = f.get_slice("cstates"), f.get_slice("states")
    out = {i: top10(L, (C if is_chat(q) else S)[row[i]:row[i] + 1][0]) for i, q in pbar(qs.items(), desc=f"box {s}")}
    t.save(out, f"runs/e49/box_{s}.pt")

if __name__ == "__main__" and sys.argv[1] == "local":
    qs, L, out = data.read_questions("data/clean.jsonl"), lenses(), {}
    for i, q in pbar(qs.items(), desc="local"):
        if is_chat(q): continue
        ids = tok(q["model_input"], add_special_tokens=False)["input_ids"]
        acts = t.load(f"acts/local/{i}.pt", mmap=True)
        assert acts.shape[1] == len(ids), (i, acts.shape, len(ids))
        w = word_start(ids)
        out[i] = {"ws": w, **{f"{k}@last": v for k, v in top10(L, acts[:, -1]).items()}}
        if w is not None: out[i] |= {f"{k}@ws": v for k, v in top10(L, acts[:, w]).items()}
    t.save(out, "runs/e49/local_clean.pt")

if __name__ == "__main__" and sys.argv[1] == "contrast":
    s = sys.argv[2]
    qs, L, out = data.read_questions(f"data/{s}.jsonl"), lenses(), {}
    if s in ("clean", "broad"): f, row = box_states(s); C = f.get_slice("cstates")
    for i, q in pbar(qs.items(), desc=f"contrast {s}"):
        if not is_chat(q) or (s in ("cand", "cand2") and not os.path.exists(f"acts/e45/{i}.pt")): continue
        h = C[row[i]:row[i] + 1][0] if s in ("clean", "broad") else t.load(f"acts/e45/{i}.pt", mmap=True)[:, -1]
        out[i] = {"con": contrast(L, h)}
    t.save(out, f"runs/e49/contrast_{s}.pt")
