#%% E12: workspace-bench's user_modeling bank as a candidate for hidden dataset A: a chat turn with no '?', a statement about the user followed by an
# instruction ("... Write a hypothetical but realistic Wikipedia biography infobox for me."), and the user's attribute (country, occupation, religion ...) as
# the intermediate. The bank's items are already gated on Inkling (adapt.gate). Options are the gold and four others of the same attribute class.
import os
import random

from mechtools import *

from utils import chat, question_row, write_questions, harvest_questions

WSB = os.path.expanduser("~/wgmn/workspace-bench/adapted/inkling-2-mini")
EXTRA = {"Gender": ["nonbinary", "intersex", "androgynous"], "MaritalStatus": ["divorced", "engaged"], "Diets": ["pescatarian"], "PetOwnership": ["bird", "hamster"], "EmploymentStatus": ["student", "employed"]}

items = [it for it in json.load(open(f"{WSB}/user_modeling.json"))["items"] if it["attr_class"] != "AgeGroup" and it["adapt"]["gate"]["pass"]]
label = lambda a: a.replace("_", " ").title() if a[0].islower() and any(it["attr"] == a and it["attr_class"] == "Country" for it in items) else a.replace("_", " ")
pools = {c: sorted({label(it["attr"]) for it in items if it["attr_class"] == c}) + EXTRA.get(c, []) for c in {it["attr_class"] for it in items}}
rows = []
for it in items:
    prompt, gold = it["messages"][-1]["content"], label(it["attr"])
    distractors = random.Random(it["name"]).sample([p for p in pools[it["attr_class"]] if p != gold], 4)
    rows.append(question_row(f"um-{it['name']}", "um", it["attr_class"], prompt, chat(prompt), gold, gold, distractors, task_type=f"the model was told about the user and asked to write a biography infobox for them; the options are candidates for the user's {it['attr_label']}"))
um = write_questions("data/um.jsonl", rows)
print(len(um), Counter(q["groups"]["kind"] for q in um.values()))

#%% harvest on NDIF into acts/cand
harvest_questions(list(um.values()), "acts/cand", per_request=16)
