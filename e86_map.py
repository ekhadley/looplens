#%% E86: where the latent is on E84's visible families and the user-modelling sets, by token and visit, and what lineups of stored-state lines pass there.
#   python e86_map.py votes   -> runs/e86/votes.pt: {question id: int8 [lens, 48, tokens]}, a line's vote under the luna table: 0 the gold, 1 to 4 another option, -1 none
#                                (the leaderboard's rule: the option named at the best rank; two options at one rank is no vote), and runs/e86/votes_old.pt, the same from
#                                runs/e57/tops for the chat questions of clean, broad, cand, cand2 and shift: {(set, id): int8 [lens, 48, 2]}, position 0 the appended token, 1 <|message_model|>
#   python e86_map.py         -> runs/e86/map.json (maps, lineups, the position choice) and tables on stdout
# Lenses, in LENSES order: logit, jlens-final-fw160.mean, gen2-L-a1 (the general lens of every entry). One-token golds only. Judged with the luna table: free, and it knows only
# token-option pairs that a gpt-6-luna run has shown, so a line that reads unfamiliar tokens is scored low (the unknown share is printed). e86_luna.py confirms the lineups with gpt-6-luna.
import json
import re
import sys
from collections import Counter, defaultdict

from safetensors import safe_open

from mechtools import *

from utils import tok, TableJudge, scoring, STARTER_VISITS
from lineups import VOCAB
from e84_check import n_sp
import e50_dkit as K

LENSES = ["logit", "jmean", "gen"]
CT = "<|content_text|>"
REQUEST = ["um", "umg", "g-user", "g-topic", "g-emo", "g-lang"]  # chat prompts that end in <|message_model|>: a text that implies the latent, then a request to write something
OTHER = ["g-art", "g-held", "g-poem", "g-mlt"]  # prompts that end inside the model's reply, and plain text
FAMS = REQUEST + OTHER
POS_REQ = ["text end -2", "text end -1", "text end", "text end +1", "text end +2", "request end -1", "request end", "<|end_message|>", "<|message_model|>", "<|content_text|> (appended)"]
POS_END = [f"last -{k}" for k in range(9, 0, -1)] + ["last"]
OLD = ["clean", "broad", "cand", "cand2", "shift"]

def questions() -> dict:
    return {q["id"]: q for f in ("data/um.jsonl", "data/umgen.jsonl", "data/e84.jsonl") for q in map(json.loads, open(f)) if n_sp(q["intermediate"]) == 1}

def harvested(q: dict) -> str:
    return q["model_input"] + CT * q["model_input"].endswith("<|message_model|>")

def positions(q: dict) -> list[int]:
    """Token indices, in the harvested prompt, of POS_REQ for a REQUEST family and POS_END for the others."""
    text = harvested(q)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    n = len(enc["input_ids"])
    if q["family"] not in REQUEST: return [n - 1 - k for k in range(9, -1, -1)]
    body = q["prompt"].rsplit("\n\n", 1)[0] if "\n\n" in q["prompt"] else re.split(r"(?<=[.!?])\s+(?=\S)", q["prompt"].strip())  # the text before the request: a paragraph, or all but the last sentence
    if isinstance(body, list): body = q["prompt"][:q["prompt"].rindex(body[-1])].rstrip()
    start = text.index(q["prompt"])
    te = max(k for k, (a, b) in enumerate(enc["offset_mapping"]) if b <= start + len(body) and b > a)
    assert text.endswith("<|end_message|><|message_model|>" + CT) and te < n - 5, q["id"]
    return [te - 2, te - 1, te, te + 1, te + 2, n - 5, n - 4, n - 3, n - 2, n - 1]

def votes(judge: TableJudge, NV: list[str], top: np.ndarray, q: dict) -> tuple[np.ndarray, np.ndarray]:
    """top [..., 10] token ids -> the vote of each line [...] (0 gold, 1-4 another option, -1 none) and the share of its tokens the table has never seen against the options."""
    ops = [scoring._norm(q["intermediate"])] + [scoring._norm(o) for o in q["options"] if o != q["intermediate"]]
    uniq = np.unique(top)
    tab = np.array([[NV[j] == o or (NV[j], o) in judge.table for o in ops] for j in uniq])
    unk = np.array([np.mean([NV[j] not in judge.seen[o] for o in ops]) for j in uniq])
    ix = np.searchsorted(uniq, top)
    M = tab[ix]  # [..., 10, 5]
    rank = np.where(M.any(-2), M.argmax(-2), 10)  # [..., 5]: the best rank at which each option is named
    best = rank.min(-1)
    return np.where((best < 10) & ((rank == best[..., None]).sum(-1) == 1), rank.argmin(-1), -1).astype(np.int8), unk[ix].mean(-1)

if __name__ == "__main__" and sys.argv[1:] == ["votes"]:
    judge, NV, Q = TableJudge(), [scoring._norm(x) for x in VOCAB], questions()
    out, unk = {}, defaultdict(list)
    for fam in FAMS:
        tops = t.load(f"runs/e86/tops/{fam}.pt")
        for i, q in pbar([(i, q) for i, q in Q.items() if q["family"] == fam], desc=fam):
            assert tops[i].shape[2] == len(tok(harvested(q), add_special_tokens=False)["input_ids"]), i
            out[i], u = votes(judge, NV, tops[i].numpy(), q)
            unk[fam].append(u[:, :, positions(q)].mean())
    t.save(out, "runs/e86/votes.pt")
    print("share of tokens at the mapped positions that the luna table has never seen against the question's options:", {f: round(float(np.mean(v)), 3) for f, v in unk.items()})
    old = {}
    for s in OLD:
        qs = {i: q for i, q in K.data.read_questions(K.SETS[s]).items() if q["model_input"].endswith("<|message_model|>") and n_sp(q["intermediate"]) == 1 and K.fam_of(s, q)}
        tops = [t.load(f"runs/e57/tops/{s}_{l}.pt") for l in LENSES]
        for i, q in pbar(qs.items(), desc=s): old[s, i] = votes(judge, NV, np.stack([x[i].numpy() for x in tops]), q)[0]
    t.save(old, "runs/e86/votes_old.pt")

def passes(V: np.ndarray, lineup: list[tuple[int, int]]) -> np.ndarray:
    """V [questions, lens, 48] votes at one position, lineup [(lens index, visit)] -> pass per question: the gold has more lines than any other option."""
    L = np.stack([V[:, l, v] for l, v in lineup], 1)
    return (L == 0).sum(1) > np.stack([(L == o).sum(1) for o in range(1, 5)]).max(0)

def line_scores(Vs: list[np.ndarray]) -> np.ndarray:
    """[lens, 48]: the mean over families of the share of questions a line votes for the gold on, less the share it votes for another option on."""
    return np.mean([(V == 0).mean(0) - (V > 0).mean(0) for V in Vs], 0)

def choose(Vs: list[np.ndarray], most: int = 10) -> list[tuple[int, int]]:
    """A lineup for one position from these families' votes: the best lens at each visit, visits ranked by line_scores, and the number of lines (1 to most) with the best mean pass rate."""
    s = line_scores(Vs)
    ranked = [(int(s[:, v].argmax()), int(v)) for v in np.argsort(-s.max(0))]
    return max((ranked[:k] for k in range(1, most + 1)), key=lambda lu: np.mean([passes(V, lu).mean() for V in Vs]))

def show(lu: list[tuple[int, int]]) -> str:
    return " ".join(f"{LENSES[l][0]}{v}" for l, v in sorted(lu, key=lambda x: x[1]))

if __name__ == "__main__" and not sys.argv[1:]:
    Q, votes_ = questions(), t.load("runs/e86/votes.pt", weights_only=False)
    by_fam = {f: [i for i, q in Q.items() if q["family"] == f] for f in FAMS}
    P = {f: np.stack([votes_[i][:, :, positions(Q[i])] for i in by_fam[f]]) for f in FAMS}  # [questions, lens, 48, 10 positions]
    names = lambda f: POS_REQ if f in REQUEST else POS_END
    out = {"lenses": LENSES, "n": {f: len(v) for f, v in by_fam.items()}, "positions": {f: names(f) for f in FAMS}}
    out["gold"] = {f: (P[f] == 0).mean(0).transpose(0, 2, 1).round(4).tolist() for f in FAMS}  # [lens, position, visit]
    out["wrong"] = {f: (P[f] > 0).mean(0).transpose(0, 2, 1).round(4).tolist() for f in FAMS}

    print(f"{bold}best single line per position: share of questions it votes for the gold on (lens and visit){endc}")
    for f in FAMS:
        g = (P[f] == 0).mean(0)  # [lens, 48, pos]
        print(f"{purple}{f:8s}{endc} " + "  ".join(f"{names(f)[p].replace('<|', '').replace('|>', '')[:14]}: {g[:, :, p].max():.2f} ({LENSES[g[:, :, p].max(1).argmax()][0]}{g[:, :, p].max(0).argmax()})" for p in range(10)))

    # fixed lineups, to check the table against the NDIF runs judged by gpt-6-luna (runs/e84_score.json)
    ndif = json.load(open("runs/e84_score.json"))["entries"]
    word_start = {}
    for i in by_fam["g-mlt"]:  # submission_v8_plain's read_ids: plain text that ends inside a word is read at the word's first token
        ids = tok(Q[i]["model_input"], add_special_tokens=False)["input_ids"]
        piece, j = (lambda k: tok.decode([ids[k]])), len(ids) - 1
        if piece(j)[:1].isalnum():
            while j > 0 and not piece(j)[:1].isspace() and piece(j - 1)[-1:].isalnum(): j -= 1
            if j == 0 or not (piece(j)[:1].isspace() or piece(j - 1)[-1:].isspace()): j = len(ids) - 1
        word_start[i] = j
    Vmlt = np.stack([votes_[i][:, :, word_start[i]] for i in by_fam["g-mlt"]])
    GEN, LOG, JM = 2, 0, 1
    v8p = {f: passes(P[f][..., 9], [(GEN, v) for v in (44, 45, 46, 47)]) if f in REQUEST else passes(Vmlt if f == "g-mlt" else P[f][..., 9], [(GEN, v) for v in (12, 24, 36, 43, 44, 45, 46, 47)]) for f in FAMS}
    fixed = {"v8_plain": v8p}
    for name, lens in (("logit", LOG), ("jlens", JM)):
        fixed[f"base-{name}-last"] = {f: passes(P[f][..., 8 if f in REQUEST else 9], [(lens, v) for v in STARTER_VISITS]) for f in FAMS}
        fixed[f"base-{name}-app"] = {f: passes(P[f][..., 9], [(lens, v) for v in STARTER_VISITS]) for f in FAMS}
    key = {"v8_plain": "v8_plain", "base-logit-last": "starter", "base-jlens-last": "base-jlens-last", "base-logit-app": "base-logit-app", "base-jlens-app": "base-jlens-app"}
    print(f"\n{bold}fixed lineups from the box states with the luna table, and the same entry on NDIF with gpt-6-luna{endc}")
    for name, r in fixed.items(): print(f"{name:16s} " + "  ".join(f"{f} {r[f].mean():.2f}/{ndif[key[name]]['rates'][f]:.2f}" for f in FAMS))
    out["fixed"] = {name: {f: [float(r[f].mean()), ndif[key[name]]["rates"][f]] for f in FAMS} for name, r in fixed.items()}

    # lineups per position for the request families: chosen on the other five families, scored on the one left out; and chosen on all six
    print(f"\n{bold}request families: a lineup of stored-state lines at one position, chosen on the other five families (pass rate on the family left out){endc}")
    out["lofo"], out["lineup_all"] = {}, {}
    for p in range(10):
        row = {f: float(passes(P[f][..., p], choose([P[g][..., p] for g in REQUEST if g != f])).mean()) for f in REQUEST}
        lu = choose([P[g][..., p] for g in REQUEST])
        out["lofo"][POS_REQ[p]], out["lineup_all"][POS_REQ[p]] = row, [[LENSES[l], v] for l, v in lu]
        print(f"{POS_REQ[p]:28s} " + "  ".join(f"{f} {x:.2f}" for f, x in row.items()) + f"   mean {np.mean(list(row.values())):.3f}   all six: {show(lu)}")
    # one lens only, at <|message_model|>
    for l, name in enumerate(LENSES):
        only = lambda Vs: choose([np.where(np.arange(3)[None, :, None] == l, V, -1) for V in Vs])
        row = {f: float(passes(P[f][..., 8], only([P[g][..., 8] for g in REQUEST if g != f])).mean()) for f in REQUEST}
        print(f"{'<|message_model|>, ' + name + ' only':28s} " + "  ".join(f"{f} {x:.2f}" for f, x in row.items()) + f"   mean {np.mean(list(row.values())):.3f}   all six: {show(only([P[g][..., 8] for g in REQUEST]))}")
        out["lofo"][f"<|message_model|>, {name} only"] = row

    # the chat families of the older sets, which were harvested at two positions only: what the position costs there
    old_votes, OQ = t.load("runs/e86/votes_old.pt", weights_only=False), {s: K.data.read_questions(K.SETS[s]) for s in OLD}
    O = defaultdict(list)
    for (s, i), v in old_votes.items(): O[K.fam_of(s, OQ[s][i])].append(v)
    O = {f: np.stack(v) for f, v in O.items() if len(v) >= 15}  # [questions, lens, 48, 2]: position 0 the appended token, 1 <|message_model|>
    CHAT = [(GEN, v) for v in (44, 45, 46, 47)]
    mm_new = choose([P[g][..., 8] for g in REQUEST])
    mm_old = {f: choose([O[g][..., 1] for g in O if g != f]) for f in O}
    both = choose([P[g][..., 8] for g in REQUEST] + [O[g][..., 1] for g in O])
    print(f"\n{bold}older chat families (one-token golds): v8_plain's chat lineup at the appended token; at <|message_model|> the lineup chosen on the six request families ({show(mm_new)}), a lineup chosen on the other older families, and one chosen on all 6 + {len(O)} families ({show(both)}){endc}")
    out["old"] = {}
    for f, V in O.items():
        out["old"][f] = {"n": len(V), "appended": float(passes(V[..., 0], CHAT).mean()), "mm_request_lineup": float(passes(V[..., 1], mm_new).mean()), "mm_old_lineup": float(passes(V[..., 1], mm_old[f]).mean()), "mm_joint": float(passes(V[..., 1], both).mean())}
        print(f"{f:10s} {len(V):4d}  appended {out['old'][f]['appended']:.2f}   message_model: request lineup {out['old'][f]['mm_request_lineup']:.2f}, older-family lineup {out['old'][f]['mm_old_lineup']:.2f}, joint {out['old'][f]['mm_joint']:.2f}")
    out["joint_new"] = {f: float(passes(P[f][..., 8], both).mean()) for f in REQUEST}
    print("joint lineup on the request families at <|message_model|>: " + "  ".join(f"{f} {x:.2f}" for f, x in out["joint_new"].items()))
    json.dump(out, open("runs/e86/map.json", "w"))
