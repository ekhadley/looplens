#%% E63: two lenses on one state. For every question, at the entry's read position (the appended <|content_text|> for a chat prompt, else the last token) and at each visit of
# the lineup its route reads, the first-step lens F (the general lens, or the two-step arithmetic lens on the sum route) and two next-token lenses N (the logit lens, and E58's
# `next` reader where it has the visit, else the logit lens): F's top 30 tokens with their log-probabilities, each N's top 10, and each N's log-probability of F's tokens.
#   python e63_read.py <set> ...   -> runs/e63/read/<set>.pt = {id: {"route", "visits", "F_ids" [L, 30], "F_lp", "logit_ids" [L, 10], "logit_lp", "logit_at_F" [L, 30], "next_ids", ...}}
# States: runs/sup/<set>_states.safetensors (cstates) for clean, broad, cand and arith2; acts/e45 for cand2 and acts/e57_shift for shift (questions not yet harvested are left out).
import sys

from safetensors import safe_open

from mechtools import *

from utils import local, logit_lens, norm, data
from lineups import sup_lens

ROUTES = {"chat": [44, 45, 46, 47], "plain": [12, 24, 36, 43, 44, 45, 46, 47], "sum": [42, 43, 44, 45, 46, 47]}  # v8_plain's lineups (E60)
ACTS = {"cand2": "acts/e45", "shift": "acts/e57_shift"}
os.makedirs("runs/e63/read", exist_ok=True)

def e58_lens(variant):
    """A reader from e58_train.py, as e58_test.py loads it: (lens, visits). lens(model, h) with h [len(visits), d]."""
    with safe_open(f"runs/e58/{variant}.safetensors", "pt", device="cuda") as f:
        P = {k: f.get_tensor(k).float() for k in ("A", "B", "b", "alpha")}
        visits = json.loads(f.metadata()["visits"])
    def lens(model, h):
        h = h.float()
        rms = h * h.pow(2).mean(-1, keepdim=True).rsqrt()
        return model.lm_head((P["alpha"][:, None] * norm(h.bfloat16()).float() + t.einsum("vdr,vre,ve->vd", P["B"], P["A"], rms) + P["b"]).bfloat16())
    return lens, visits

def questions(s):
    return {i: q for i, q in data.read_questions(f"data/{s}.jsonl").items() if q["family"] != "conj" and (s not in ACTS or os.path.exists(f"{ACTS[s]}/{i}.pt"))}

def states(s, qs):
    """{id: [48, d]} at the read position."""
    if s in ACTS: return {i: t.load(f"{ACTS[s]}/{i}.pt", mmap=True)[:, -1].clone() for i in qs}
    with safe_open(f"runs/sup/{s}_states.safetensors", "pt") as f:
        ids, H = json.loads(f.metadata()["ids"]), f.get_tensor("cstates")
    return {i: H[ids.index(i)] for i in qs}

if __name__ == "__main__":
    gen, a2 = sup_lens("gen2-L-a1")[0], sup_lens("a2x-L")[0]
    nxt, nxt_visits = e58_lens("next")
    with safe_open("runs/sup/gate44.safetensors", "pt") as f:
        gate_W, gate_c, gate_names = f.get_tensor("W").cuda().float(), f.get_tensor("c").cuda().float(), json.loads(f.metadata()["groups"])

    for s in sys.argv[1:]:
        qs = questions(s)
        H = states(s, qs)
        out = {}
        for i, q in pbar(qs.items(), desc=s):
            h = H[i].cuda()
            x = h[44].float()
            is_sum = gate_names[int(((x * x.pow(2).mean().rsqrt()) @ gate_W.T + gate_c).argmax())] == "arith2"
            route = "sum" if is_sum else "chat" if q["model_input"].endswith("<|message_model|>") else "plain"
            visits = ROUTES[route]
            with t.no_grad():
                F = (a2 if is_sum else gen)(local, h)[visits].float().log_softmax(-1)
                N_logit = logit_lens(local, h[visits]).float().log_softmax(-1)
                N_next = N_logit.clone()
                has = [v for v in visits if v in nxt_visits]
                N_next[[visits.index(v) for v in has]] = nxt(local, h[nxt_visits])[[nxt_visits.index(v) for v in has]].float().log_softmax(-1)
            F_lp, F_ids = F.topk(30)
            row = {"route": route, "visits": visits, "F_ids": F_ids.int().cpu(), "F_lp": F_lp.cpu()}
            for name, N in (("logit", N_logit), ("next", N_next)):
                lp, ids = N.topk(10)
                row |= {f"{name}_ids": ids.int().cpu(), f"{name}_lp": lp.cpu(), f"{name}_at_F": N.gather(1, F_ids).cpu()}
            out[i] = row
        t.save(out, f"runs/e63/read/{s}.pt")
        print(f"{s}: {len(out)} questions, routes {dict(Counter(r['route'] for r in out.values()))}")
