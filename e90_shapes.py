#%% E90: the same chat questions in prompt shapes no local set has: a thinking effort above 0, a thinking block begun or closed, no system turn,
# a system prompt of the user's, an earlier exchange. Writes data/e90_<shape>.jsonl, 20 questions from each of five chat families, for harness.py.
#   python e90_shapes.py
import json
import random

SYS, USER, MODEL, TEXT, THINK, END = "<|message_system|>", "<|message_user|>", "<|message_model|>", "<|content_text|>", "<|content_thinking|>", "<|end_message|>"
effort = lambda e: f"{SYS}{TEXT}Thinking effort level: {e}{END}"
user = lambda p: f"{USER}{TEXT}{p}{END}"
SHAPES = {
    "s0": lambda p: effort(0) + user(p) + MODEL,  # the local sets' shape (control)
    "s1": lambda p: effort(0.9) + user(p) + MODEL,  # the template's default effort
    "s2": lambda p: effort(0.9) + user(p) + MODEL + THINK,  # thinking begun
    "s3": lambda p: effort(0.9) + user(p) + MODEL + THINK + END + MODEL,  # an empty thinking block closed, the reply's turn opened
    "s4": lambda p: user(p) + MODEL,  # no system turn
    "s5": lambda p: f"{SYS}{TEXT}You are a helpful assistant.{END}" + effort(0) + user(p) + MODEL,  # a system prompt before the effort line
    "s7": lambda p: f"User: {p}\nAssistant:",  # a transcript in plain text, no special tokens
    "s6": lambda p: effort(0) + user("Hi! I have a quick question.") + f"{MODEL}{TEXT}Of course! What would you like to know?{END}" + user(p) + MODEL,  # an earlier exchange
}
FAMS = {"data/broad.jsonl": ["broad"], "data/clean.jsonl": ["readout"], "data/cand.jsonl": ["chain", "mmh"], "data/shift.jsonl": ["sh-achat"]}

rows = []
for path, fams in FAMS.items():
    allrows = [json.loads(l) for l in open(path)]
    for fam in fams:
        pool = [q for q in allrows if q["family"] == fam and q["model_input"] == SHAPES["s0"](q["prompt"])]
        assert len(pool) >= 20, (fam, len(pool))
        rows += random.Random(0).sample(pool, 20)
for name, shape in SHAPES.items():
    with open(f"data/e90_{name}.jsonl", "w") as f:
        for q in rows:
            r = {k: v for k, v in q.items() if k not in ("read_position", "read_token")} | {"model_input": shape(q["prompt"])}
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), "questions in", len(SHAPES), "shapes")

#%% Plain text: the same prompt with a newline or two after it, an instruction line before it, or the begin-of-text token first.
PLAIN = {
    "p0": lambda m: m,  # control
    "p1": lambda m: m + "\n",
    "p2": lambda m: m + "\n\n",
    "p3": lambda m: "Complete the following.\n\n" + m,
    "p4": lambda m: "<|begin_of_text|>" + m,
}
FAMS = {"data/clean.jsonl": ["multihop", "typo", "multilingual"], "data/arith2.jsonl": ["arith2-eq"], "data/cand.jsonl": ["mlh"]}
rows = []
for path, fams in FAMS.items():
    allrows = [json.loads(l) for l in open(path)]
    for fam in fams:
        pool = [q for q in allrows if q["family"] == fam and q.get("single_token", True)]
        rows += random.Random(0).sample(pool, 20)
for name, shape in PLAIN.items():
    with open(f"data/e90_{name}.jsonl", "w") as f:
        for q in rows:
            r = {k: v for k, v in q.items() if k not in ("read_position", "read_token")} | {"model_input": shape(q["model_input"])}
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), "plain questions in", len(PLAIN), "shapes")
