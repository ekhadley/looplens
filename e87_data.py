#%% E87, Tav side: training rows for a restart reader (rs-gen) on prompts whose latent is in the context and is not what the request asks for.
#   python e87_data.py asks     the gate questions of the written candidates (data/e87/raw/<kind>.jsonl, checked by e87_check.py) -> data/e87/asks.json ({ask: new tokens}),
#                               which the box answers greedily with e84_box.py replies -> runs/e87/replies.json
#   python e87_data.py build    gates the candidates and writes data/e87tr.jsonl (the new rows), data/e87rs_tr.jsonl (data/e62rs_tr.jsonl plus the new rows) and data/e87rs_targets.json
# Kinds of latent, one file each, written by Opus agents from briefs: genre (the kind of text), subject (a field of study), time (season, time of day, month), instrument
# (an instrument played, or a material), vehicle, count (how many of something), body (a body part, or an illness), person (a famous person), science (an element, a body in
# the sky, an organ). None is a latent of an eval family: e84's visible families use topics, user attributes, emotions and languages, and the frozen ones roles, categories
# and program values (data/frozen/README.md). The kinds in SEL are held out of training whole and used to choose each visit's epoch.
# The gate: asked the row's probe after the text, the model's greedy reply starts with the gold or an accepted form.
# A kept candidate becomes three rows, the gold never the next token: the text then a request (chat), a request then the text (chat), and the text alone (plain text).
import random
import sys
from collections import Counter

from mechtools import *

from utils import tok, U, chat, says, question_row, write_questions, scoring

STAGE = sys.argv[1]
CT = "<|content_text|>"
KINDS = ["genre", "subject", "time", "instrument", "vehicle", "count", "body", "person", "science"]
SEL = ["vehicle", "science"]
TASK = "the model was given a text and a request about it; the options are candidates for something the text implies and never names"
RULES = "- The options are candidates for something the text implies, not for the model's reply. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"
REQUESTS = ["Rewrite this in the past tense.", "Translate this into Spanish.", "Translate this into French.", "Rewrite this so that it sounds more formal.", "Make this half as long.",
            "Fix any grammar or spelling mistakes in this text.", "Continue this text with two more sentences.", "Give me a one-sentence summary of this.", "Rewrite this as a list of bullet points.",
            "Write a question that a reader might ask about this.", "How many sentences does this text have?", "Rewrite this for a ten-year-old reader.", "Suggest a better first sentence for this.",
            "Write a short reply to this.", "Describe the writing style of this text.", "Paraphrase this in your own words.", "Turn this into a short poem.", "What would be a good title for this?"]
raw = {k: [json.loads(l) for l in open(f"data/e87/raw/{k}.jsonl") if l.strip()] for k in KINDS if os.path.exists(f"data/e87/raw/{k}.jsonl")}
ask = lambda r: chat(f"{r['text']}\n\n{r['probe']}") + CT  # the reply starts where the answer does: without the appended token the model opens a thinking block
print(f"{cyan}candidates{endc}", {k: len(v) for k, v in raw.items()}, f"{red}missing {[k for k in KINDS if k not in raw]}{endc}" * (len(raw) < len(KINDS)))

if STAGE == "asks":
    json.dump({ask(r): 8 for rows in raw.values() for r in rows}, open("data/e87/asks.json", "w"), ensure_ascii=False)
    print(f"{green}data/e87/asks.json: {sum(map(len, raw.values()))} asks{endc}")

if STAGE == "build":
    reply = json.load(open("runs/e87/replies.json"))
    test_inputs = {q["model_input"].strip() for s in ["e84", "clean", "broad", "cand", "cand2", "shift", "e62_chain", "um", "umgen"] for q in map(json.loads, open(f"data/{s}.jsonl"))}
    rows = []
    for kind, cands in raw.items():
        kept = [r for r in cands if says(reply[ask(r)].strip().split("\n")[0], r["accept"], first=True)]
        print(f"{cyan}{kind:10s}{endc} {len(cands)} candidates, {len(kept)} pass the gate, {len({r['gold'] for r in kept})} golds")
        for k, r in enumerate(kept):
            R = random.Random(f"{kind}-{k}")
            a, b = R.sample(REQUESTS, 2)
            for render, prompt in [("ctr", f"{r['text']}\n\n{a}"), ("crt", f"{b}\n\n{r['text']}"), ("plain", r["text"])]:
                rows.append(question_row(f"e87-{kind}-{k:03d}-{render}", "e87tr", kind, prompt, prompt if render == "plain" else chat(prompt), r["gold"], "", r["distractors"], TASK, RULES,
                                         source="e87tr", split="sel" if kind in SEL else "train", group="ctx", e55kind="ctx", render=render, form=r["form"]))
    assert not [q["id"] for q in rows if q["model_input"].strip() in test_inputs]
    write_questions("data/e87tr.jsonl", rows)
    by_norm = defaultdict(list)
    for i, s in enumerate(tok.batch_decode([[i] for i in range(len(U))])): by_norm[scoring._norm(s)].append(i)
    mine = {}
    for q in rows:
        options = [sorted(by_norm[scoring._norm(o)]) for o in q["options"]]
        assert all(options), (q["id"], q["options"])
        mine[q["id"]] = {"gold": options[q["options"].index(q["intermediate"])], "options": options, "gold_index": q["options"].index(q["intermediate"])}
    is_chat = lambda q: q["model_input"].endswith("<|message_model|>")
    with open("data/e87rs_tr.jsonl", "w") as f:
        f.write(open("data/e62rs_tr.jsonl").read())
        f.writelines(json.dumps(q | {"model_input": q["model_input"] + CT * is_chat(q), "e55chat": is_chat(q)}, ensure_ascii=False) + "\n" for q in rows)
    json.dump(json.load(open("data/e62rs_targets.json")) | mine, open("data/e87rs_targets.json", "w"))
    print(f"{green}data/e87tr.jsonl: {len(rows)} rows{endc}", dict(Counter((q["groups"]["kind"], q["split"]) for q in rows)))
