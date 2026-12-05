#%% E81: NDIF states for the questions whose read position no stored harvest covers (sh-noturn: the entry appends <|message_model|><|content_text|>), at every token of the ids the entry runs.
#   python e81_harvest.py   runs/e81/need_harvest.json -> acts/e81_extra/<id>.pt [48, seq, d]
from mechtools import *

from utils import harvest_questions, to_ids

need = json.load(open("runs/e81/need_harvest.json"))
qs = [q | {"model_input": q["model_input"] + "<|message_model|><|content_text|>"} for q in need]
for q, r in zip(qs, need): assert to_ids(q["model_input"])[0].tolist()[-2:] != to_ids(r["model_input"])[0].tolist()[-2:] and len(to_ids(q["model_input"])[0]) == len(to_ids(r["model_input"])[0]) + 2, q["id"]
harvest_questions(qs, "acts/e81_extra")
