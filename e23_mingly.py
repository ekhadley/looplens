#%% E23: mingly's public gated translator lens (huggingface.co/mlyang721/inkling2-gated-translator-lens, MIT; lens.safetensors at commit bca1917, the file of their first entry,
# A 0.96 on the leaderboard) on the two-step arithmetic test, from the box's states. Their form, per visit, on the state h entering the visit (our numbering, the same as theirs):
#   x = h / rms(h); k = argmax(x G + g); z = x + (x U_k) V_k + c_k; scores = lm_head(norm(z)), plus a second member's scores where the file has one (U..b: another translator,
#   I..b: the plain logit lens); a kind with no translator at a visit is read with the plain logit lens. Visits 24, 34, 36, 42-47, at the prompt's last token.
# Written from their inference code (huggingface.co/Perfect7613/inkling2-gated-position-lens, submission/lenses.py translated_scores), not imported from it.
#   python -I e23_mingly.py <path to lens.safetensors>
# Run with -I (the weights are downloaded material), so the repo root is put on sys.path by hand.
import sys
sys.path.insert(0, "/home/ek/wgmn/looplens")
import json
from collections import Counter

from safetensors import safe_open
from safetensors.torch import load_file

from mechtools import *

from utils import local, logit_lens, TableJudge
from lineups import QS, VOCAB, lines, score_lineup

VISITS = [24, 34, 36, 42, 43, 44, 45, 46, 47]
KINDS = ["future", "farith", "arith", "hop", "arithc", "arithm"]  # the file's metadata names for kinds 0-5
PATH = sys.argv[1] if __name__ == "__main__" else os.environ["MINGLY_LENS"]  # the downloaded lens.safetensors
W = load_file(PATH, device="cuda")
assert safe_open(PATH, "pt").metadata()["kinds"] == ",".join(KINDS)

def translated(h, visit):
    """[n, vocab] scores and [n] kinds for states h [n, d] (bf16) entering one visit."""
    x = h.float()
    x = x / x.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-8)
    kind = (x @ W[f"G{visit}"].float() + W[f"g{visit}"].float()).argmax(-1)
    project = lambda key, xs: logit_lens(local, (xs + (xs @ W["U" + key].float()) @ W["V" + key].float() + W["c" + key].float()).to(h.dtype)).float()
    scores = t.empty(len(h), len(VOCAB), device="cuda")
    for k in kind.unique().tolist():
        m, key = kind == k, f"{visit}_{k}"
        if "U" + key not in W:
            scores[m] = logit_lens(local, h[m]).float()
            continue
        s = project(key, x[m])
        if "U" + key + "b" in W: s = s + project(key + "b", x[m])
        elif "I" + key + "b" in W: s = s + logit_lens(local, h[m]).float()
        scores[m] = s
    return scores, kind

if __name__ == "__main__":
    SRC = {"states": "mingly-v1", "cstates": "mingly-v1@c"}  # read at the last token (as their entry reads), and for chat prompts also at the appended <|content_text|>
    kinds = {}
    for s in ["arith2", "arith2b"]:
        for key, src in SRC.items():
            with safe_open(f"runs/sup/{s}_states.safetensors", "pt") as f:
                assert json.loads(f.metadata()["ids"]) == list(QS[s])
                H = f.get_tensor(key)[:, VISITS]
            out = {i: {} for i in QS[s]}
            for j, v in enumerate(VISITS):
                for b in range(0, len(H), 64):
                    scores, kind = translated(H[b:b + 64, j].cuda(), v)
                    for i, row, k in zip(list(QS[s])[b:b + 64], scores.topk(10).indices.tolist(), kind.tolist()):
                        out[i][v] = [VOCAB[r] for r in row]
                        kinds[s, key, QS[s][i]["render"], v, KINDS[k]] = kinds.get((s, key, QS[s][i]["render"], v, KINDS[k]), 0) + 1
            json.dump(out, open(f"runs/lineups/{s}_{src}_tokens.json", "w"), ensure_ascii=False)
            subs = [{"id": i, "readouts": [{"layer": v, "tokens": out[i][v]} for v in VISITS]} for i in QS[s]]
            print(f"{s} {src}: luna has never judged {TableJudge().unknown(QS[s], subs):.1%} of these tokens against their options")

    for (s, key, r, v, k), n in sorted(kinds.items()):
        if v in (36, 44): print(f"gate {s} {key} {r} v{v} {k}: {n}")
    json.dump([[*k, n] for k, n in kinds.items()], open("runs/lineups/e23_mingly_gate.json", "w"))

    res = {}
    for s in ["arith2", "arith2b"]:
        for src in SRC.values():
            for judge in ["luna-table", "string-match"]:
                p = score_lineup(lines(src, VISITS), s, f"e23_{s}_{src.replace('@', '-')}_{judge}", judge_model=judge)
                for r in dict.fromkeys(q["render"] for q in QS[s].values()):
                    ids = [i for i, q in QS[s].items() if q["render"] == r]
                    res[f"{s}/{r}/{src}/{judge}"] = sum(p[i] for i in ids)
                    print(f"{s} {r:6s} {src:12s} {judge:12s}: {sum(p[i] for i in ids)}/{len(ids)}")
    json.dump(res, open("runs/lineups/e23_mingly_renders.json", "w"), indent=1)
