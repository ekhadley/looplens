#%% E86: can the kind of chat prompt be told from one state? A linear probe on the state entering visit 44, at the appended <|content_text|> and at <|message_model|>.
#   python e86_gate.py    -> runs/e86/gate.json (per family, and "routed": the probe's answer per question id)
# Class 0, read at the appended token: the chat questions of clean, broad, cand, cand2 and shift whose reply starts with the answer. Class 1, read at <|message_model|>: um, umg, g-user,
# g-topic, g-emo, g-lang. Each family is scored by a probe trained on all the other families (logistic regression on standardized states). assoc and rba (a story, then "summarize",
# g-topic's shape, where the two positions read about equally) are in no training set; the probe's answer on them is reported.
# A feasibility check only: every class-0 family tells the model to answer in a word or a number, so this does not show the probe on answer-like prompts of other wordings.
import json
import sys
from collections import defaultdict

from safetensors import safe_open
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mechtools import *

import e50_dkit as K

VISIT, MM = 44, "<|message_model|>"
X, fam, qid = {"appended": [], "message_model": []}, [], []
def add(f, i, c, m):
    fam.append(f); qid.append(i); X["appended"].append(c.float()); X["message_model"].append(m.float())
for s in ("clean", "broad"):
    qs = K.data.read_questions(K.SETS[s])
    with safe_open(f"runs/sup/{s}_states.safetensors", "pt") as f:
        ids, C, M = json.loads(f.metadata()["ids"]), f.get_tensor("cstates")[:, VISIT], f.get_tensor("states")[:, VISIT]
    for k, i in enumerate(ids):
        if i in qs and qs[i]["model_input"].endswith(MM) and K.fam_of(s, qs[i]): add(K.fam_of(s, qs[i]), i, C[k], M[k])
for s, d in (("cand", "acts/e45"), ("cand2", "acts/e45"), ("shift", "acts/e57_shift")):
    for i, q in K.data.read_questions(K.SETS[s]).items():
        if q["model_input"].endswith(MM) and K.fam_of(s, q):
            h = t.load(f"{d}/{i}.pt", mmap=True)[VISIT]
            add(q["family"], i, h[-1], h[-2])
REQUEST = ["um", "umg", "g-user", "g-topic", "g-emo", "g-lang"]
for f in REQUEST:
    with safe_open(f"acts/e84/{f}.safetensors", "pt") as g:
        for i in g.keys():
            h = g.get_slice(i)[VISIT]
            add(f, i, h[-1], h[-2])
fam = np.array(fam)
y = np.isin(fam, REQUEST).astype(int)
train = ~np.isin(fam, ["assoc", "rba"])
out, routed = {}, {}
print(f"{bold}{'family':12s} {'n':>4s} {'class':>6s}  share the probe sends to <|message_model|>, trained on the other families: probe at the appended token, probe at <|message_model|>{endc}")
for pos, xs in X.items():
    xs = t.stack(xs).numpy()
    for f in dict.fromkeys(fam):
        fit = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000)).fit(xs[train & (fam != f)], y[train & (fam != f)])
        pred = fit.predict(xs[fam == f])
        out.setdefault(f, {"n": int((fam == f).sum()), "class": int(y[fam == f][0]) if f not in ("assoc", "rba") else None})[pos] = float(pred.mean())
        if pos == "appended": routed |= {i: bool(p) for i, p in zip(np.array(qid)[fam == f], pred)}
for f, o in out.items(): print(f"{f:12s} {o['n']:4d} {str(o['class']):>6s}  {o['appended']:.3f}  {o['message_model']:.3f}")
json.dump(out | {"routed": routed}, open("runs/e86/gate.json", "w"), indent=1)  # routed: {question id: the probe at the appended token sends it to <|message_model|>}
