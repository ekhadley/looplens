#%% E81 step 2: v8_plain's and v10's gen lines recomputed from stored states at the read position, without and with the mean subtraction, beside the NDIF readouts.
#   python e81_read.py   -> runs/e81/read_<entry>.json  {set: {id: {"route", "ndif": readouts, "ms": readouts or None}}}, runs/e81/consistency.json
# NDIF readouts: v8_plain's harness runs e60_v8p_<set>; v10's are s4_v9_<set> with the chat-route questions from s4_v9c_chat (as e51_score.py composes v10).
# States: runs/sup/<set>_states.safetensors cstates (cand, broad, clean, arith2), acts/e45 (cand2) and acts/e57_shift (shift) at the last position.
# "ms": every gen line that the subtraction covers (chat route: 44-47; plain route: v8_plain 43-47, v10 44-46) replaced by the top 10 of lp - m among the line's top 50 by lp,
# m = runs/e81/means.safetensors tr.chat or tr.plain at that visit. Every other line (gen 12, 24, 36, restart lines, the sum route) is the NDIF line as it was.
import os
from collections import Counter, defaultdict

from safetensors import safe_open
from transformers import AutoTokenizer

from mechtools import *

from e81_vec import gen_lp, VISITS
from lens_eval import data

SETS = ("cand", "cand2", "broad", "shift", "abc")
RUNS = {"v8p": {s: [f"e60_v8p_{s}"] for s in SETS}, "v10": {s: [f"s4_v9_{s}", "s4_v9c_chat"] for s in SETS}}  # later runs override earlier ones for the ids they have
ROUTES = {"v8p": {"chat": [44, 45, 46, 47], "plain": [12, 24, 36, 43, 44, 45, 46, 47], "sum": [42, 43, 44, 45, 46, 47]},
          "v10": {"chat": [37, 38, 39, 40, 44, 45, 46, 47], "chat9": [44, 45, 46, 47], "plain": [12, 24, 36, 37, 38, 39, 40, 44, 45, 46], "sum": [37, 38, 39, 40, 44]}}
GEN = {"v8p": {"chat": [44, 45, 46, 47], "plain": [12, 24, 36, 43, 44, 45, 46, 47]}, "v10": {"chat": [44, 45, 46, 47], "chat9": [44, 45, 46, 47], "plain": [12, 24, 36, 44, 45, 46]}}  # the gen lines of each route
SUBTRACT = {"chat": [44, 45, 46, 47], "chat9": [44, 45, 46, 47], "plain": [43, 44, 45, 46, 47]}  # the gen lines the subtraction covers, where the route has them
TOK = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
STR = [TOK.decode([j]) or TOK.convert_ids_to_tokens(j) for j in range(200058)]  # as questions.token_strings shows a token to the judge
with safe_open("runs/e81/means.safetensors", "pt", device="cuda") as f:
    MEAN = {c: f.get_tensor(f"tr.{c}") for c in ("chat", "plain")}

REPLY, TEXT, END, USER = TOK.convert_tokens_to_ids(["<|message_model|>", "<|content_text|>", "<|end_message|>", "<|message_user|>"])
OPENERS = set(TOK.convert_tokens_to_ids(["<|message_system|>", "<|message_user|>", "<|message_model|>", "<|message_tool|>"]))
HARVESTS = ("acts/e81_extra", "acts/e45", "acts/e57_shift", "acts/cand", "acts/local")  # NDIF harvests at every token, [48, seq, d]; acts/e81_extra holds prompts with the entry's appended tokens

def read_ids(ids):
    """The entry's read rule, copied from submission_v8_plain/main.py (v10's is the same): the ids run, whose last token is the one position read."""
    if ids[-1] == REPLY: return ids + [TEXT]
    if ids[-2:] == [REPLY, TEXT]: return ids
    if ids[-1] == END and [i for i in ids if i in OPENERS][-1:] == [USER]: return ids + [REPLY, TEXT]
    piece = lambda i: TOK.decode([ids[i]])
    j = len(ids) - 1
    if not piece(j)[:1].isalnum(): return ids
    while j > 0 and not piece(j)[:1].isspace() and piece(j - 1)[-1:].isalnum(): j -= 1
    if j == 0 or not (piece(j)[:1].isspace() or piece(j - 1)[-1:].isspace()): return ids
    return ids[: j + 1]

def box_index():
    idx = {}
    for s in ("clean", "broad", "cand", "arith2"):
        with safe_open(f"runs/sup/{s}_states.safetensors", "pt") as f:
            for k, i in enumerate(json.loads(f.metadata()["ids"])): idx.setdefault(i, (s, k))
    return idx

def readouts_of(runs):
    out = {}
    for run in runs:
        out |= {r["id"]: r["readouts"] for r in map(json.loads, open(f"runs/{run}/out/readouts.jsonl"))}
    return out

if __name__ == "__main__":
    box, cache, cons, where = box_index(), {}, {}, Counter()
    def state(q):
        """[48, d] at the entry's read position, and where it came from: an NDIF harvest of the prompt (or of the prompt with the appended tokens) at that token, else the box's cstates."""
        ids = TOK(q["model_input"], add_special_tokens=False)["input_ids"]
        run = read_ids(ids)
        for d in HARVESTS:
            if os.path.exists(f"{d}/{q['id']}.pt"):
                H = t.load(f"{d}/{q['id']}.pt", mmap=True)
                if run == ids[: len(run)] and H.shape[1] == len(ids): return H[:, len(run) - 1].clone(), d
                if run[: len(ids)] == ids and H.shape[1] == len(run): return H[:, -1].clone(), d
        assert run in (ids, ids + [TEXT]) and q["id"] in box, ("no state at the read position", q["id"], len(ids), len(run))
        src, k = box[q["id"]]
        if src not in cache:
            with safe_open(f"runs/sup/{src}_states.safetensors", "pt") as f: cache[src] = f.get_tensor("cstates")
        return cache[src][k], "box"
    for e in RUNS:
        out, stats = {}, defaultdict(list)
        for s in SETS:
            qs, R = data.read_questions(f"runs/{RUNS[e][s][0]}/rows.jsonl"), readouts_of(RUNS[e][s])
            out[s] = {}
            for i in pbar(qs, desc=f"{e} {s}"):
                lines = [r["layer"] for r in R[i]]
                route = [k for k, v in ROUTES[e].items() if v == lines]
                assert len(route) == 1, (e, i, lines)
                route = route[0]
                row = {"route": route, "ndif": R[i], "ms": None, "loc": None}
                if route != "sum":
                    with t.inference_mode():
                        h, src = state(qs[i])
                        lp = gen_lp(h[VISITS][None])[0]
                    where[e, s, qs[i]["family"], src] += 1
                    row["src"] = src
                    ms, loc = [], {}
                    for r in R[i]:
                        v = r["layer"]
                        if v not in GEN[e][route]:
                            ms.append(r)
                            continue
                        local = loc[v] = [STR[j] for j in lp[VISITS.index(v)].topk(10).indices.tolist()]
                        stats[f"{s}|{qs[i]['family']}|{route}"].append((local == r["tokens"], set(local) == set(r["tokens"]), local[0] == r["tokens"][0], len(set(local) & set(r["tokens"]))))
                        if v in SUBTRACT[route]:
                            top = lp[VISITS.index(v)].topk(50).indices
                            score = lp[VISITS.index(v), top] - MEAN[route.removesuffix("9")][VISITS.index(v), top]
                            ms.append({"layer": v, "tokens": [STR[j] for j in top[score.topk(10).indices].tolist()]})
                        else:
                            ms.append(r)
                    row["ms"], row["loc"] = ms, loc
                out[s][i] = row
        json.dump(out, open(f"runs/e81/read_{e}.json", "w"), ensure_ascii=False)
        cons[e] = {k: {"n": len(v), "list": np.mean([x[0] for x in v]), "set": np.mean([x[1] for x in v]), "top1": np.mean([x[2] for x in v]), "overlap": np.mean([x[3] for x in v])} for k, v in sorted(stats.items())}
        allv = [x for v in stats.values() for x in v]
        print(f"{e}: {len(allv)} gen lines, same top 10 in order {np.mean([x[0] for x in allv]):.3f}, as a set {np.mean([x[1] for x in allv]):.3f}, top-1 {np.mean([x[2] for x in allv]):.3f}, overlap {np.mean([x[3] for x in allv]):.2f}")
        for k, c in cons[e].items(): print(f"  {k:22s} n {c['n']:4d} list {c['list']:.3f} set {c['set']:.3f} top1 {c['top1']:.3f} overlap {c['overlap']:.2f}")
    json.dump(cons, open("runs/e81/consistency.json", "w"), indent=1)
    print("state sources:", dict(where))
