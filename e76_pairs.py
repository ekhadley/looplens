#%% E76: paired differences between cells (gpt-6-luna, 43-46), with bootstrap intervals over questions within family, on the story and cost families. python e76_pairs.py
import sys; sys.argv = ["x", "none"]
import e76_test as T
P = {}
for c in T.CELLS:
    V = T.verdicts(c); P[c] = {i: T.passed(V[i], i, [43, 44, 45, 46]) for i in V}
common = set.intersection(*[set(P[c]) for c in T.CELLS if c != "e58new"])
for a, b in [("Jmap", "Lmap"), ("Jmap-m", "Lmap-m"), ("Lmap-m", "Lmap"), ("Jmap-m", "Jmap"), ("Lmap", "e58new"), ("Jmap-m", "jlens-m"), ("Lmap-m", "logit-m")]:
    ids = common & set(P[b])
    A, B = {i: P[a][i] for i in ids}, {i: P[b][i] for i in ids}
    print(a, "-", b, {g: [round(x, 3) for x in T.boot(A, B, fs)] for g, fs in (("story", T.STORY), ("cost", T.COST))})
