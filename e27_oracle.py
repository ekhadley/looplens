#%% E27: oracle headroom for choosing lines per question. Each oracle knows the gold option and changes which lines the v2 entry (E20) reports for a question, from the
# per-line votes that lineups.py keeps (luna table). If even the oracles gain little, a predictor of line quality cannot help.
#   drop:            the v2 lines, minus every line that votes for a distractor. A question passes if any of its lines votes gold.
#   lens per visit:  at each of the v2 visits, the line of whichever pool lens votes best there (gold, else no vote, else a distractor). "shipped" uses only the lenses
#                    the entry already has (gen, a2 and the untrained logit lens).
#   menu:            the best of a few whole lineups per question; "+ X" is the v2 route or lineup X, whichever passes.
#   reachable:       some pool lens votes gold at one of the v2 visits, or at any visit. The ceiling for anything that only chooses lines.
# Every source is read at one position per question: the appended <|content_text|> token for a chat prompt and the last token for plain text.
from lineups import *

POOL = ["gen2-L-a1", "a2x-L", "a2-logit", "gen-c-a1", "gen-c-L", "hop2-L-a1", "hop2-L", "hop-c", "logit@c", "jlens@c", "e10@c", "ink@c"]
SHIPPED = ["gen2-L-a1", "a2x-L", "logit@c"]
TEST = ["clean", "broad", "cand", "arith2", "arith2b"]
add_sup(*[p for p in POOL if "@" not in p])
MENU = {"gen 43-47": lines("gen2-L-a1", range(43, 48)), "gen 12,24,36,43-47": lines("gen2-L-a1", [12, 24, 36, *range(43, 48)]), "a2 42-47": lines("a2x-L", range(42, 48)),
        "logit 43-46": lines("logit@c", range(43, 47)), "hop2-L-a1 43-47": lines("hop2-L-a1", range(43, 48)), "hop2-L-a1 12,24,36,43-47": lines("hop2-L-a1", [12, 24, 36, *range(43, 48)]),
        "e10 24,36,43-46": lines("e10@c", [24, 36, 43, 44, 45, 46]), "ink 36,43-46": lines("ink@c", [36, 43, 44, 45, 46])}

def wins(cols, gold):
    """[question]: gold has strictly the most votes among the columns of cols [question, lines] (-1 is no vote)."""
    count = (cols[:, :, None] == np.arange(5)).sum(1)
    g = count[np.arange(len(count)), gold]
    count[np.arange(len(count)), gold] = -1
    return g > count.max(1)

def best_per_visit(P, gold):
    """[question]: the lens-per-visit oracle on P [question, visit, lens] (-2 where a lens has no line): at each visit gold if some lens votes it, else no vote if
    some lens gives none, else the distractor that keeps the largest distractor count lowest (greedy)."""
    out = np.zeros(len(P), bool)
    for k, (row, g) in enumerate(zip(P, gold)):
        n_gold, against = 0, np.zeros(5, int)
        for votes_here in row:
            v = votes_here[votes_here > -2]
            if (v == g).any(): n_gold += 1
            elif not (v == -1).any(): against[min(set(v.tolist()), key=lambda o: against[o])] += 1
        out[k] = n_gold > against.max()
    return out

def cached_votes(src, s):
    """votes(src, s) from the per-line judge results lineups.py already wrote, without judging again."""
    toks, qs = readouts(src, s), QS[s]
    visits, ids = sorted(next(iter(toks.values()))), {i: k for k, i in enumerate(qs)}
    V = np.full((len(qs), 48), -2)
    for i in qs: V[ids[i], visits] = -1
    for r in map(json.loads, open(f"runs/lineups/{s}_{src}/results.jsonl")):
        i = r["id"].rsplit("#", 1)[0]
        for v, o in r["layer_votes"].items(): V[ids[i], int(v)] = qs[i]["options"].index(o)
    return V

def oracles(s):
    """{oracle name: [question] passes} on one set."""
    pool = [p for p in POOL if os.path.exists(f"runs/lineups/{s}_{p}_tokens.json")]
    for src in pool:
        if (src, s) not in V: V[src, s] = cached_votes(src, s)
    gold, chat = GOLD[s], is_chat(s)
    route = np.where(gate_groups(s) == "arith2", "arith2", np.where(chat, "chat", "plain"))
    vote = lambda lineup: np.stack([V[src, s][:, v] for src, v in lineup], 1)
    per_route = lambda f: np.select([route == r for r in V2], [f(r) for r in V2])
    out = {"v2 entry": per_route(lambda r: wins(vote(V2[r]), gold))}
    out["drop"] = per_route(lambda r: (vote(V2[r]) == gold[:, None]).any(1))
    for name, lenses in [("lens per visit, shipped", [p for p in SHIPPED if p in pool]), ("lens per visit, pool", pool)]:
        out[name] = per_route(lambda r: best_per_visit(np.stack([np.stack([V[src, s][:, v] for src in lenses], 1) for _, v in V2[r]], 1), gold))
    menu = {k: wins(vote(l), gold) for k, l in MENU.items() if all(src in pool for src, _ in l)}
    out |= {f"menu: v2 + {k}": out["v2 entry"] | p for k, p in menu.items()}
    out["menu: v2 + all"] = out["v2 entry"] | np.any(list(menu.values()), 0)
    every = np.stack([V[src, s] for src in pool], 2)  # [question, 48, lens]
    out["reachable at v2 visits"] = per_route(lambda r: (every[:, [v for _, v in V2[r]]] == gold[:, None, None]).any((1, 2)))
    out["reachable at any visit"] = (every == gold[:, None, None]).any((1, 2))
    return out, pool

#%% the oracles on every test set, by group, with the headline on dev and holdout
if __name__ == "__main__":
    res, cols = {}, []
    split = np.array([q["split"] for q in QS["clean"].values()])
    for s in TEST:
        out, pool = oracles(s)
        print(f"{s}: pool {pool}")
        res[s] = out
        cols += [(s, g) for g in GROUPS[s]]
    head = lambda p, m: 0.29 * p[GROUPS["clean"]["entity"] & m].mean() + 0.21 * p[GROUPS["clean"]["processing"] & m].mean() + 0.5 * p[GROUPS["clean"]["two-hop"] & m].mean()
    print(f"{'oracle':34s} dev   hold  " + " ".join(f"{g[-10:]:>10s}" for _, g in cols))
    rows = {}
    for name in res["clean"]:
        p = res["clean"][name]
        rows[name] = {"dev": head(p, split == "dev"), "holdout": head(p, split == "holdout")} | {f"{s}/{g}": [int(res[s][name][m].sum()), int(m.sum())] for s, g in cols if name in res[s] for m in [GROUPS[s][g]]}
        print(f"{name:34s} {rows[name]['dev']:.3f} {rows[name]['holdout']:.3f} " + " ".join(f"{rows[name][f'{s}/{g}'][0]:>6d}/{rows[name][f'{s}/{g}'][1]:<3d}" if f"{s}/{g}" in rows[name] else f"{'-':>10s}" for s, g in cols))
    json.dump(rows, open("runs/lineups/e27_oracle.json", "w"))

#%% the best fixed subset of each route's lines, chosen on the same questions (no predictor: the same lines dropped on every question), against the drop oracle
if __name__ == "__main__":
    for s in TEST:
        gold, chat = GOLD[s], is_chat(s)
        route = np.where(gate_groups(s) == "arith2", "arith2", np.where(chat, "chat", "plain"))
        for r, lineup in V2.items():
            m = route == r
            if m.sum() < 20: continue
            cols = np.stack([V[src, s][m, v] for src, v in lineup], 1)
            full = wins(cols, gold[m])
            subsets = [[k for k in range(len(lineup)) if b >> k & 1] for b in range(1, 2 ** len(lineup))]
            for g, gm in GROUPS[s].items():
                gm = gm[m]
                if gm.sum() < 20: continue
                best = max(subsets, key=lambda ks: wins(cols[gm][:, ks], gold[m][gm]).sum())
                print(f"{s:8s} {r:6s} {g:14s} n {gm.sum():4d}  v2 {full[gm].sum():4d}  best fixed subset {wins(cols[gm][:, best], gold[m][gm]).sum():4d} {[lineup[k][1] for k in best]}  drop oracle {(cols[gm] == gold[m][gm, None]).any(1).sum():4d}")
