#%% E31: a wider training set for the two-step arithmetic reader (a2). E23 part 3 found a2x-L weak on small operands and on shapes trainset2.py lacks ((a - b) + c), which
# dataset A likely holds (the challenge fixture is "(3 + 4) + 1"). New items: 14 shapes in 4 operand ranges (one-digit 1-9, teen 10-19, mixed 1-20, and two-digit 10-99 with
# multipliers 2-12), first steps from 2 to 999, final answers 0 or more, rendered mostly in eight renders ending in "=" or a newline and partly in trainset2.py's renders, plain and chat.
# The new items are gated on the model's greedy chat answers (box reply): it has to give the final answer and, asked alone, the first step.
# The training set data/e31tr.jsonl is these items plus trainset2.py's arith2tr and arith2tr2, all minus every expression of a test set (data/arith2*.jsonl other than the
# training sets, the practice set, and the challenge fixture).
# Held out (split "sel", for choosing epochs): whole shapes (submul, plussub) in every range, and the teen range of addsub, mulsub and plusmul; the old sets keep their
# held-out renders, and the render "{t} =\n\n" is held out for every new item that has it.
#   python e31_trainset.py cands   data/e31_cands.jsonl (one row per expression, with its asks and renders)
#   python e31_trainset.py gate    data/e31tr.jsonl and data/e31_targets.json from runs/sup/e31_replies.json (python e31_box.py reply e31 on a box)
import random
import re
import sys

from mechtools import *

from utils import tok, U, chat, answer_prompt, says, question_row, write_questions, scoring

STAGE = sys.argv[1]
R = random.Random("e31")
ri = R.randint

canon = lambda s: "".join(re.findall(r"abs|floor|//|[0-9+\-*/()]", s))  # an expression with every space and word around it dropped
TEST_FILES = [f for f in sorted(os.listdir("data")) if re.fullmatch(r"arith2.*\.jsonl", f) and not f.startswith("arith2tr")]
TEST = {canon(q["prompt"]) for f in TEST_FILES for q in map(json.loads, open(f"data/{f}"))}
TEST |= {canon(q["prompt"]) for q in map(json.loads, open("looped-lens-challenge/.leaderboard/data/practice/private/questions.jsonl"))} | {canon("(3 + 4) + 1")}
TASK = "the model was computing a two-step arithmetic expression; the options are candidates for the value of its first step"
RULES = "- The options are candidates for a value the model works out on the way to its answer, not for the answer itself. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"

# shape -> (a, b, c) -> (expression, first-step expression, first, answer)
SHAPES = {
    "addadd": lambda a, b, c: (f"({a} + {b}) + {c}", f"{a} + {b}", a + b, a + b + c),
    "addsub": lambda a, b, c: (f"({a} + {b}) - {c}", f"{a} + {b}", a + b, a + b - c),
    "addmul": lambda a, b, c: (f"({a} + {b}) * {c}", f"{a} + {b}", a + b, (a + b) * c),
    "subadd": lambda a, b, c: (f"({a} - {b}) + {c}", f"{a} - {b}", a - b, a - b + c),
    "subsub": lambda a, b, c: (f"({a} - {b}) - {c}", f"{a} - {b}", a - b, a - b - c),
    "submul": lambda a, b, c: (f"({a} - {b}) * {c}", f"{a} - {b}", a - b, (a - b) * c),
    "muladd": lambda a, b, c: (f"({a} * {b}) + {c}", f"{a} * {b}", a * b, a * b + c),
    "mulsub": lambda a, b, c: (f"({a} * {b}) - {c}", f"{a} * {b}", a * b, a * b - c),
    "mulmul": lambda a, b, c: (f"({a} * {b}) * {c}", f"{a} * {b}", a * b, a * b * c),
    "addtimes": lambda a, b, c: (f"{a} * ({b} + {c})", f"{b} + {c}", b + c, a * (b + c)),
    "plusmul": lambda a, b, c: (f"{a} + ({b} * {c})", f"{b} * {c}", b * c, a + b * c),
    "plussub": lambda a, b, c: (f"{a} + ({b} - {c})", f"{b} - {c}", b - c, a + b - c),
    "subsubx": lambda a, b, c: (f"{a} - ({b} - {c})", f"{b} - {c}", b - c, a - (b - c)),
    "chain": lambda a, b, c: (f"{a} + {b} + {c}", f"{a} + {b}", a + b, a + b + c),
}
# which operands multiply: they are drawn from 2-12 in the two-digit range
MULT = {"addmul": "c", "submul": "c", "muladd": "b", "mulsub": "b", "mulmul": "bc", "addtimes": "a", "plusmul": "c"}
RANGES = {"d1": (1, 9), "teen": (10, 19), "mix": (1, 20), "two": (10, 99)}
N = {"d1": 500, "teen": 500, "mix": 500, "two": 600}  # expressions per (shape, range), fewer where the range has fewer valid ones
HELD_SHAPES, HELD_TEEN = {"submul", "plussub"}, {"addsub", "mulsub", "plusmul"}
is_sel = lambda shape, rng: shape in HELD_SHAPES or (rng == "teen" and shape in HELD_TEEN)

NEW_RENDERS = ["{e} = ", "{e} =", "{e}=", "{e} =\n", "{t} = ", "{t} =\n", "{e}\n=", "Q: {e}\nA:"]  # the four "=" renders of E23, the expression with no inner spaces, and three with a newline
WSB = "Compute {e}. Reply with only the final number, nothing else."
OLD_PLAIN = ["{e} = ", "{e} =", "Compute {e} = ", "Compute {e}.", WSB, "Calculate {e} = ", "{e} equals ", "The value of {e} is ", "Q: {e}\nA: ", "Answer: {e} = ", "Result of {e}: ",
             "{t}=", "{t} =", "{t}= ", "{e}= ", "Compute {e} =", "Compute {t}=", "({e}) =", "{e} = ?"]  # trainset2.py's PLAIN and PLAIN2 (arith2, arith2x)
OLD_CHAT = [WSB, "Compute {e}.", "{e} = ", "What is {e}? Answer with just the number.", "Work out {e} and reply with the number alone."]  # trainset2.py's CHAT

def draw(shape, rng):
    lo, hi = RANGES[rng]
    x = {k: ri(2, 12) if rng == "two" and k in MULT.get(shape, "") else ri(lo, hi) for k in "abc"}
    return SHAPES[shape](x["a"], x["b"], x["c"])

#%% python e31_trainset.py cands
if STAGE == "cands":
    cands = []
    for shape in SHAPES:
        for rng in RANGES:
            items = {}
            for _ in range(200000):
                expr, sub, first, answer = draw(shape, rng)
                if 2 <= first < 1000 and answer >= 0 and canon(expr) not in TEST: items[expr] = (sub, first, answer)
                if len(items) == N[rng]: break
            firsts = [f for _, f, _ in items.values()]
            for k, (expr, (sub, first, answer)) in enumerate(items.items()):
                operands = re.findall(r"\d+", expr)
                near = [first + d for d in (-10, -5, -3, -2, -1, 1, 2, 3, 5, 10)] + R.sample(firsts, min(8, len(firsts))) + [first + d for d in range(-20, 21)]  # the last are spares for cells with few distinct firsts
                pool = [str(x) for x in dict.fromkeys(near) if 0 < x < 1000 and x != first and str(x) != str(answer) and str(x) not in operands]
                hard = [x for x in dict.fromkeys([str(answer), *operands]) if x != str(first) and int(x) < 1000] if R.random() < 0.3 else []  # as in the challenge fixture's options
                distractors = R.sample(hard, min(2, len(hard)))
                distractors += R.sample([p for p in pool if p not in distractors], 4 - len(distractors))
                renders = []
                for _ in range(2 if R.random() < 0.4 else 1):
                    if R.random() < 0.7: renders.append(("plain", R.choice(NEW_RENDERS)))
                    else: renders.append(R.choice([("plain", R.choice(OLD_PLAIN))] * 2 + [("chat", R.choice(OLD_CHAT))]))
                cands.append(dict(id=f"e31-{shape}-{rng}-{k:03d}", shape=shape, range=rng, expr=expr, sub=sub, first=first, answer=answer, distractors=distractors, renders=list(dict.fromkeys(renders)),
                                  split="sel" if is_sel(shape, rng) else "train", ask=answer_prompt(WSB.format(e=expr)), hop_ask=answer_prompt(WSB.format(e=sub))))
    with open("data/e31_cands.jsonl", "w") as f:
        f.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in cands)
    asks = {c["ask"] for c in cands} | {c["hop_ask"] for c in cands}
    print(f"{green}data/e31_cands.jsonl: {len(cands)} expressions, {sum(len(c['renders']) for c in cands)} prompts, {len(asks)} distinct asks{endc}")
    print(Counter((c["shape"], c["range"]) for c in cands))

#%% python e31_trainset.py gate
if STAGE == "gate":
    cands, reply_of = [json.loads(l) for l in open("data/e31_cands.jsonl")], json.load(open("runs/sup/e31_replies.json"))
    rows, failed = [], Counter()
    for c in cands:
        if not says(reply_of[c["ask"]], f"{c['answer']}|{c['answer']:,}".replace(",", " "), first=True): failed["answer", c["shape"], c["range"]] += 1; continue  # 1234 or 1,234
        if not says(reply_of[c["hop_ask"]], str(c["first"]), first=True): failed["first", c["shape"], c["range"]] += 1; continue
        extra = random.Random(c["id"]).random()  # double-newline endings, added at this stage: "{e} =\n\n" for training, "{t} =\n\n" as a held-out render
        renders = c["renders"] + ([["plain", "{e} =\n\n"]] if extra < 0.15 else [["plain", "{t} =\n\n"]] if extra < 0.22 else [])
        for kind, template in renders:
            split = "sel" if template == "{t} =\n\n" else c["split"]
            prompt = template.format(e=c["expr"], t=c["expr"].replace(" ", ""))
            rows.append(question_row(id=f"{c['id']}-{len(rows)}", family="arith2", kind=c["shape"], prompt=prompt, model_input=chat(prompt) if kind == "chat" else prompt, intermediate=str(c["first"]), answer=str(c["answer"]),
                                     distractors=c["distractors"], task_type=TASK, rules=RULES, group="arith2", fmt=f"{kind}:{template}", source="e31", split=split, range=c["range"], render=template))
    kept = len({r["id"].rsplit("-", 1)[0] for r in rows})
    print(f"{cyan}gate: {kept} of {len(cands)} expressions kept; failed {sum(failed.values())}{endc}", failed.most_common(20))
    old = [q for s in ["arith2tr", "arith2tr2"] for q in map(json.loads, open(f"data/{s}.jsonl"))]
    clash = [q for q in old if canon(q["prompt"]) in TEST]
    print(f"old sets: {len(old)} prompts, {len(clash)} share an expression with a test set and are dropped", Counter(q["groups"]["kind"] for q in clash).most_common())
    old = [q | {"range": "old", "render": "old"} for q in old if canon(q["prompt"]) not in TEST]
    allrows = old + rows
    assert len({q["id"] for q in allrows}) == len(allrows) and not {canon(q["prompt"]) for q in allrows} & TEST
    write_questions("data/e31tr.jsonl", allrows)
    # targets as trainset2.py builds them for numbers: the tokens equal to the option after the scoring code's normalization
    by_norm = defaultdict(list)
    for i, s in enumerate(tok.batch_decode([[i] for i in range(len(U))])):
        by_norm[scoring._norm(s)].append(i)
    old_targets = json.load(open("data/sup_targets2.json"))
    targets = {}
    for q in allrows:
        if q["source"] != "e31":
            targets[q["id"]] = old_targets[q["id"]]
            continue
        options = [sorted(by_norm[scoring._norm(o)]) for o in q["options"]]
        assert all(options), (q["id"], q["options"])
        targets[q["id"]] = {"gold": options[q["options"].index(q["intermediate"])], "options": options, "gold_index": q["options"].index(q["intermediate"])}
    json.dump(targets, open("data/e31_targets.json", "w"))
    print(f"{green}data/e31tr.jsonl: {len(allrows)} prompts ({len(rows)} new, {len(old)} old); data/e31_targets.json{endc}")
    print("new by shape and range, train/sel:", sorted(Counter((q["groups"]["kind"], q["range"], q["split"]) for q in rows).items()))
    print("new by render:", Counter(q["fmt"] for q in rows).most_common(12))
