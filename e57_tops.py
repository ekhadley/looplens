#%% E57: top 10 token ids of three lenses (logit, jlens-final-fw160.mean, gen2-L-a1) at all 48 visits, at the entry's read position and, for a chat prompt, also at its last token.
#   python e57_tops.py <set> ...      -> runs/e57/tops/<set>_<lens>.pt = {id: int32 [48, 2, 10]}: position 0 is the read position (the appended <|content_text|> for a chat prompt, else the last token),
#                                        position 1 the prompt's last token (<|message_model|> for chat; the same as 0 for plain text)
# Sources: box states (runs/sup/<set>_states.safetensors: states = last token, cstates = appended) for clean, broad, arith2, arith2b; runs/e45/tops (all tokens, chat harvested with the
# appended token) for cand and cand2; NDIF acts for arith2x (acts/arith2x) and shift (acts/e57_shift, chat with the appended token).
import sys

from safetensors import safe_open

from mechtools import *

from utils import local, logit_lens, fitted_jlens, data
from lineups import sup_lens

LENSES = {"logit": lambda: logit_lens, "jmean": lambda: fitted_jlens(range(48)), "gen": lambda: sup_lens("gen2-L-a1")[0]}
E45 = {"logit": "logit", "jmean": "jmean", "gen": "gen"}
BOX = ("clean", "broad", "arith2", "arith2b")
ACTS = {"arith2x": "acts/arith2x", "shift": "acts/e57_shift"}
os.makedirs("runs/e57/tops", exist_ok=True)

def is_chat(q):
    return q["model_input"].endswith("<|message_model|>")

def questions(s):
    return {i: q for i, q in data.read_questions(f"data/{s}.jsonl").items() if q["family"] != "conj"}

def top10(lens, h):
    with t.no_grad():
        return lens(local, h.cuda()).float().topk(10).indices.int().cpu()  # [48, 10]

def run(s):
    qs = questions(s)
    for name, make in LENSES.items():
        path = f"runs/e57/tops/{s}_{name}.pt"
        if os.path.exists(path): continue
        out = {}
        if s in ("cand", "cand2"):
            for i, q in qs.items():
                top = t.load(f"runs/e45/tops/{E45[name]}/{i}.pt")["top"]  # [48, T, 10]
                out[i] = t.stack([top[:, -1], top[:, -2 if is_chat(q) else -1]], 1)
        else:
            lens = make()
            if s in BOX:
                with safe_open(f"runs/sup/{s}_states.safetensors", "pt") as f:
                    ids = json.loads(f.metadata()["ids"])
                    S, C = f.get_tensor("states"), f.get_tensor("cstates")
                for k, i in enumerate(pbar(ids, desc=f"{s} {name}")):
                    if i not in qs: continue
                    last = top10(lens, S[k])
                    out[i] = t.stack([top10(lens, C[k]) if is_chat(qs[i]) else last, last], 1)
            else:
                for i, q in pbar(qs.items(), desc=f"{s} {name}"):
                    h = t.load(f"{ACTS[s]}/{i}.pt", mmap=True)
                    last = top10(lens, h[:, -1])
                    out[i] = t.stack([last, top10(lens, h[:, -2]) if is_chat(q) else last], 1)
            del lens
            t.cuda.empty_cache()
        assert len(out) == len(qs), (s, name, len(out), len(qs))
        t.save(out, path)

if __name__ == "__main__":
    for s in sys.argv[1:]: run(s)
