#%% E23 part 3: plain-text two-step arithmetic in wordings and spacings no local render has tested, and in shapes outside workspace-bench's bank, to find dataset A's form.
# 60 bank items (6 of each of its 10 shapes, from data/arith2.jsonl with their options) and 50 new items in three shapes the bank lacks: the challenge fixture's
# "(a + b) + c" with one-digit operands, "(a * b) + c" with one-digit operands, and the chain "a + b + c" with two-digit operands (first step a + b). Each in 11 plain renders.
# Scored with the four lenses whose A rows are known (starter logit lens 0.66, ink v1 0.67, a2x-L 42-47 0.77, mingly 0.96) by e23_calib.py.
#   python e23_renders.py    data/arith2r.jsonl (states on a box: python box_sup.py states arith2r 16)
import json
import random
import re
import sys

from mechtools import *

from utils import question_row, write_questions

RENDERS = {
    "eq": "{e} = ",                        # control: the local render that fits mingly
    "c": "Compute {e}.",                   # the challenge fixture's prompt, as plain text
    "wsbp": "Compute {e}. Reply with only the final number, nothing else.",  # workspace-bench's own prompt, as plain text
    "eqq": "{e} = ?",
    "equals": "{e} equals",
    "whatans": "What is {e}? Answer:",
    "what": "What is {e}?",
    "qeq": "Q: {e} =",
    "calc": "Calculate: {e} =",
    "eqnl": "{e} =\n",
    "teq": "{t} = ",                       # no spaces inside the expression, then " = "
}
bank = [json.loads(l) for l in open("data/arith2.jsonl")]
bank = [q for q in bank if q["render"] == "eq"]
R = random.Random("e23r")
items = []  # (name, shape, expr, first, answer, distractors)
for shape in sorted({q["groups"]["kind"] for q in bank}):
    for q in R.sample([q for q in bank if q["groups"]["kind"] == shape], 6):
        items.append((q["id"].removeprefix("arith2-eq-"), shape, q["prompt"].removesuffix(" = "), q["intermediate"], q["answer"], [o for o in q["options"] if o != q["intermediate"]]))
def new(shape, n, draw, near=(-10, -2, -1, 1, 2, 10)):
    seen = {}
    while len(seen) < n:
        expr, first, answer = draw()
        seen.setdefault(expr, (first, answer))
    firsts = [f for f, _ in seen.values()]
    for k, (expr, (first, answer)) in enumerate(seen.items()):
        operands = set(re.findall(r"\d+", expr))
        pool = [str(x) for x in dict.fromkeys([first + d for d in near] + R.sample(firsts, min(12, len(firsts)))) if x > 0 and x != first and str(x) != str(answer) and str(x) not in operands]
        items.append((f"{shape}-{k:03d}", shape, expr, str(first), str(answer), R.sample(pool, 4)))
ri = R.randint
def fix():
    a, b, c = ri(1, 9), ri(1, 9), ri(1, 9)
    return f"({a} + {b}) + {c}", a + b, a + b + c
def smallmul():
    a, b, c = ri(2, 9), ri(2, 9), ri(1, 9)
    return f"({a} * {b}) + {c}", a * b, a * b + c
def chain():
    a, b, c = ri(10, 99), ri(10, 99), ri(10, 99)
    return f"{a} + {b} + {c}", a + b, a + b + c
new("fix", 20, fix)
new("smallmul", 15, smallmul)
new("chain", 15, chain)

rows = []
for name, shape, expr, first, answer, distractors in (items if sys.argv[1:] == [] else []):
    for r, template in RENDERS.items():
        prompt = template.format(e=expr, t=expr.replace(" ", ""))
        rows.append(question_row(id=f"arith2r-{r}-{name}", family=f"arith2r-{r}", kind=shape, prompt=prompt, model_input=prompt, intermediate=first, answer=answer, distractors=distractors,
                                 task_type=bank[0]["task_type"], rules=bank[0]["rules"], source="bank" if shape in {q["groups"]["kind"] for q in bank} else "new", split="test", render=r))
if sys.argv[1:] == []:
    write_questions("data/arith2r.jsonl", rows)
    print(f"{green}data/arith2r.jsonl: {len(rows)} questions, {len(items)} items x {len(RENDERS)} renders{endc}", [repr(r["model_input"]) for r in rows[:11]])

#%% python e23_renders.py small: data/arith2s.jsonl, small-operand items in 8 shapes (one-digit and up-to-20 operands) in the four renders ending in "=" that fit best above
# ("{e} = ", "{t} = ", "{e} =\n", "{e}="), after a2x-L read only 0.45 to 0.50 of the fixture-style "(a + b) + c" items there, where the starter and mingly read 0.90 to 1.00.
if sys.argv[1:] == ["small"]:
    items.clear()
    SMALL = {"s_addadd": lambda a, b, c: (f"({a} + {b}) + {c}", a + b, a + b + c), "s_addmul": lambda a, b, c: (f"({a} + {b}) * {c}", a + b, (a + b) * c), "s_subadd": lambda a, b, c: (f"({a} - {b}) + {c}", a - b, a - b + c),
             "s_muladd": lambda a, b, c: (f"({a} * {b}) + {c}", a * b, a * b + c), "s_mulsub": lambda a, b, c: (f"({a} * {b}) - {c}", a * b, a * b - c), "s_addsub": lambda a, b, c: (f"({a} + {b}) - {c}", a + b, a + b - c),
             "s_timesadd": lambda a, b, c: (f"{a} * ({b} + {c})", b + c, a * (b + c)), "s_plusmul": lambda a, b, c: (f"{a} + ({b} * {c})", b * c, a + b * c)}
    for shape, f in SMALL.items():
        for top, n in [(9, 8), (20, 8)]:
            def draw():
                while True:
                    expr, first, answer = f(ri(1, top), ri(1, top), ri(1, top))
                    if 0 < first < 1000 and answer >= 0: return expr, first, answer
            new(f"{shape}{top}", n, draw, near=(-10, -5, -3, -2, -1, 1, 2, 3, 5, 10, 20))
    rows = []
    for name, shape, expr, first, answer, distractors in items:
        for r, template in {"eq": "{e} = ", "teq": "{t} = ", "eqnl": "{e} =\n", "tight": "{t}="}.items():
            prompt = template.format(e=expr, t=expr.replace(" ", ""))
            rows.append(question_row(id=f"arith2s-{r}-{name}", family=f"arith2s-{r}", kind=shape, prompt=prompt, model_input=prompt, intermediate=first, answer=answer, distractors=distractors,
                                     task_type=bank[0]["task_type"], rules=bank[0]["rules"], source="new", split="test", render=r))
    write_questions("data/arith2s.jsonl", rows)
    print(f"{green}data/arith2s.jsonl: {len(rows)} questions, {len(items)} items{endc}")

#%% python e23_renders.py bank: data/arith2t.jsonl, all 402 bank items in the two renders that fit the four A rows best on 60 items ("{t} = " and "{e} =\n"), with data/arith2.jsonl's options.
if sys.argv[1:] == ["bank"]:
    rows = []
    for q in bank:
        expr = q["prompt"].removesuffix(" = ")
        for r, template in {"teq": "{t} = ", "eqnl": "{e} =\n"}.items():
            prompt = template.format(e=expr, t=expr.replace(" ", ""))
            rows.append(question_row(id=q["id"].replace("arith2-eq-", f"arith2t-{r}-"), family=f"arith2t-{r}", kind=q["groups"]["kind"], prompt=prompt, model_input=prompt, intermediate=q["intermediate"], answer=q["answer"],
                                     distractors=[o for o in q["options"] if o != q["intermediate"]], task_type=q["task_type"], rules=q["rules"], source="bank", split="test", render=r))
    write_questions("data/arith2t.jsonl", rows)
    print(f"{green}data/arith2t.jsonl: {len(rows)} questions{endc}")
