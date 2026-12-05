#%% E45: a coverage map of v5's failures on cand and cand2. For every question, every lens that needs no weights reads every visit at every token
# (for a chat prompt also the <|content_text|> token appended after <|message_model|>, v5's read position), and we ask whether some line names the gold.
#   python e45_cover.py tops <set> <acts dir> [families...]   top 10 token ids, [lens, visit, position, 10], into runs/e45/tops/<id>.pt
#   python e45_cover.py harvest                               NDIF states for cand's chat families (with the appended token) and all of cand2, into acts/e45/
# Lenses, in this order: logit, jlens-final-fw160.mean, jlens-final-fw160.last, gen2-L-a1 (sup-logit-tr21522-r256oa, v5's general lens).
# The analysis (e45_map.py) judges the ids with the luna table and a string criterion.
import sys

from mechtools import *

from utils import tok, local, logit_lens, fitted_jlens, harvest_questions, data
from lineups import sup_lens

LENSES = ["logit", "jmean", "jlast", "gen"]
TEXT = "<|content_text|>"

def questions(s):
    return data.read_questions(f"data/{s}.jsonl")

def is_chat(q):
    return q["model_input"].endswith("<|message_model|>")

def make_lens(name):
    return {"logit": lambda: logit_lens, "jmean": lambda: fitted_jlens(range(48)), "jlast": lambda: fitted_jlens(range(48), "J_last"), "gen": lambda: sup_lens("gen2-L-a1")[0]}[name]()

def tops(qs, acts_dir):
    """Top 10 ids of every lens at every visit and token, [visit, position, 10], in runs/e45/tops/<lens>/<id>.pt. One lens on the GPU at a time.
    The acts file decides the positions (an appended harvest has one more)."""
    for name in LENSES:
        os.makedirs(f"runs/e45/tops/{name}", exist_ok=True)
        lens = make_lens(name)
        for i in pbar([i for i in qs if not os.path.exists(f"runs/e45/tops/{name}/{i}.pt")], desc=f"{name} {acts_dir}"):
            acts = t.load(f"{acts_dir}/{i}.pt", mmap=True)
            top = t.stack([lens(local, acts[:, p].cuda()).float().topk(10).indices.int().cpu() for p in range(acts.shape[1])], 1)
            t.save({"top": top, "acts_dir": acts_dir}, f"runs/e45/tops/{name}/{i}.pt")
        del lens
        t.cuda.empty_cache()

if __name__ == "__main__" and sys.argv[1] == "tops":
    qs = questions(sys.argv[2])
    fams = sys.argv[4:]
    tops({i: q for i, q in qs.items() if not fams or q["family"] in fams}, sys.argv[3])

if __name__ == "__main__" and sys.argv[1] == "harvest":
    assert os.path.exists("logs/e44_timing_done"), "NDIF is reserved for E44's timing run"
    rows = [q | {"model_input": q["model_input"] + TEXT * is_chat(q)} for s in ("cand", "cand2") for q in questions(s).values() if (s == "cand2" or is_chat(q)) and q["family"] != "conj"]  # conj: phrase golds no token readout can pass (E47)
    print(f"{len(rows)} questions, {sum(q['model_input'].endswith(TEXT) for q in rows)} with the appended token")
    harvest_questions(rows[::-1] if sys.argv[2:] == ["rev"] else rows, "acts/e45", per_request=int(os.environ.get("E45_PER_REQUEST", 12)))  # "rev": a second process from the other end
