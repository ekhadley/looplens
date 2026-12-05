#%% E55, Tav side: the training set of the general restart reader (rs-gen), every kind of prompt with a hidden intermediate or a one-step answer.
#   python e55_data.py wp      data/e55wp_cands.jsonl: two-step word problems from 13 templates (3 held out as sel), in e31_box.py reply's format (ask, hop_ask)
#   python e55_data.py build   gates the word problems on the box's replies (runs/sup/e55wp_replies.json: the final answer, and asked alone the first step), then writes
#                              data/e55tr.jsonl (every kind, train and sel rows, model_input exactly as read: a chat prompt gets <|content_text|> appended), data/e55_targets.json
#                              (id -> gold and option token ids, gold_index) and data/e55_ood.jsonl (E29's out-of-training arithmetic, /tmp/s2_v5ood)
# Kinds (field e55kind): hop (plain two-hop of train, v2a-c, v2h, with and without a trailing space, as rs-plain; and their chat rows), a2 (e29tr, rs-a2's plain rows), a2c (chat rows
# of e31tr), wp (the word problems here), one (one-step questions of v2a-c, target the answer), typo, multi (v2a-c and train.jsonl's typo). Splits are the source sets' own: trainset2.py's
# held-out kinds, E31's held-out shapes and render, and the held-out word-problem templates. No row comes from a test set or a workspace-bench bank.
import re
import shutil
import sys

from mechtools import *

from utils import tok, U, chat, answer_prompt, says, question_row, write_questions, scoring

STAGE = sys.argv[1]
R = random.Random("e55")
NAMES = ["Ana", "Ben", "Chloe", "Dev", "Emma", "Farid", "Grace", "Hugo", "Ines", "Jonas", "Kira", "Liam", "Mei", "Noah", "Olga", "Pablo", "Rosa", "Sami", "Tara", "Victor"]
# template -> (text with {n} {a} {b} {c}, operand ranges, first-step expression, first, answer). None of shift's sh-aword wording (boxes of pencils, gives away) or renders (Q:/A:, The answer is).
T = {
    "bags": ("{n} has {a} bags with {b} marbles in each bag and finds {c} more marbles. How many marbles does {n} have now?", "mul", lambda a, b, c: (f"{a} * {b}", a * b, a * b + c)),
    "baker": ("A baker bakes {a} trays of {b} cookies and sells {c} of them. How many cookies are left?", "mul", lambda a, b, c: (f"{a} * {b}", a * b, a * b - c)),
    "apples": ("{n} buys {a} red apples and {b} green apples. Each apple costs {c} dollars. How many dollars does {n} spend?", "addmul", lambda a, b, c: (f"{a} + {b}", a + b, (a + b) * c)),
    "bus": ("A bus has {a} passengers. At the first stop {b} more get on, and at the second stop {c} get off. How many passengers are on the bus now?", "add", lambda a, b, c: (f"{a} + {b}", a + b, a + b - c)),
    "stickers": ("{n} had {a} stickers and lost {b} of them. Each remaining sticker is worth {c} points. How many points are the remaining stickers worth?", "submul", lambda a, b, c: (f"{a} - {b}", a - b, (a - b) * c)),
    "farm": ("A farm has {a} pens with {b} sheep in each pen, plus {c} sheep in the field. How many sheep are on the farm?", "mul", lambda a, b, c: (f"{a} * {b}", a * b, a * b + c)),
    "shelf": ("A shelf holds {a} rows of {b} books. Then {c} books are taken away. How many books remain on the shelf?", "mul", lambda a, b, c: (f"{a} * {b}", a * b, a * b - c)),
    "walk": ("{n} walks {a} km on Saturday and {b} km on Sunday, then {c} km on Monday. How many km does {n} walk in all?", "add", lambda a, b, c: (f"{a} + {b}", a + b, a + b + c)),
    "tank": ("A tank holds {a} liters of water. {b} liters leak out, and then {c} liters are poured in. How many liters are in the tank?", "sub", lambda a, b, c: (f"{a} - {b}", a - b, a - b + c)),
    "goals": ("A team scores {b} goals in each of {a} games and {c} goals in the final. How many goals does the team score altogether?", "mul", lambda a, b, c: (f"{a} * {b}", a * b, a * b + c)),
    "coins": ("{n} has {a} coins, spends {b} coins on lunch and later earns {c} coins. How many coins does {n} have now?", "sub", lambda a, b, c: (f"{a} - {b}", a - b, a - b + c)),
    "tulips": ("A garden has {a} rows of {b} tulips, and a rabbit eats {c} of them. How many tulips are left?", "mul", lambda a, b, c: (f"{a} * {b}", a * b, a * b - c)),
    "tickets": ("Each ticket costs {c} dollars. {n} buys {a} tickets for adults and {b} tickets for children. How many dollars does {n} pay?", "addmul", lambda a, b, c: (f"{a} + {b}", a + b, (a + b) * c)),
}
HELD = {"shelf", "coins", "tickets"}  # sel: one template each of multiply-subtract, subtract-add, add-multiply
RANGE = {"mul": ((2, 12), (2, 12), (1, 30)), "addmul": ((2, 30), (2, 30), (2, 9)), "add": ((5, 80), (5, 80), (1, 40)), "sub": ((30, 99), (2, 29), (1, 40)), "submul": ((12, 40), (2, 11), (2, 9))}
RENDERS = [("plain", "{x}\nAnswer:"), ("plain", "{x} Answer:"), ("plain", "Problem: {x}\nSolution:"), ("plain", "{x}\n"), ("plain", "{x}"), ("chat", "{x} Reply with the number only.")]
WSB = "Compute {e}. Reply with only the final number, nothing else."
TASK = "the model was solving a two-step word problem; the options are candidates for the value of its first step"
RULES = "- The options are candidates for a value the model works out on the way to its answer, not for the answer itself. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"
CT = "<|content_text|>"

if STAGE == "wp":
    cands = []
    for name, (text, kind, f) in T.items():
        items = {}
        for _ in range(20000):
            a, b, c = (R.randint(*r) for r in RANGE[kind])
            sub, first, answer = f(a, b, c)
            if 2 <= first < 1000 and answer >= 0: items[a, b, c] = (sub, first, answer)
            if len(items) == 220: break
        for k, ((a, b, c), (sub, first, answer)) in enumerate(items.items()):
            x = text.format(n=R.choice(NAMES), a=a, b=b, c=c)
            near = [first + d for d in (-10, -5, -3, -2, -1, 1, 2, 3, 5, 10)]
            pool = [str(v) for v in dict.fromkeys(near) if 0 < v < 1000 and str(v) not in (str(answer), str(a), str(b), str(c))]
            hard = [v for v in dict.fromkeys([str(answer), str(a), str(b), str(c)]) if v != str(first) and int(v) < 1000] if R.random() < 0.3 else []
            distractors = R.sample(hard, min(2, len(hard)))
            distractors += R.sample([p for p in pool if p not in distractors], 4 - len(distractors))
            renders = list(dict.fromkeys(R.sample(RENDERS, 2 if R.random() < 0.4 else 1)))
            cands.append(dict(id=f"e55wp-{name}-{k:03d}", template=name, x=x, sub=sub, first=first, answer=answer, distractors=distractors, renders=renders,
                              split="sel" if name in HELD else "train", ask=answer_prompt(x + " Reply with only the final number."), hop_ask=answer_prompt(WSB.format(e=sub))))
    with open("data/e55wp_cands.jsonl", "w") as fh:
        fh.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in cands)
    print(f"{green}data/e55wp_cands.jsonl: {len(cands)} problems, {sum(len(c['renders']) for c in cands)} prompts{endc}", Counter(c["template"] for c in cands))

if STAGE == "build":
    by_norm = defaultdict(list)
    for i, s in enumerate(tok.batch_decode([[i] for i in range(len(U))])):
        by_norm[scoring._norm(s)].append(i)
    reply_of, rows, failed = json.load(open("runs/sup/e55wp_replies.json")), [], Counter()
    for c in map(json.loads, open("data/e55wp_cands.jsonl")):
        if not says(reply_of[c["ask"]], str(c["answer"]), first=True): failed["answer", c["template"]] += 1; continue
        if not says(reply_of[c["hop_ask"]], str(c["first"]), first=True): failed["first", c["template"]] += 1; continue
        for kind, template in c["renders"]:
            prompt = template.format(x=c["x"])
            rows.append(question_row(id=f"{c['id']}-{len(rows)}", family="e55wp", kind=c["template"], prompt=prompt, model_input=chat(prompt) if kind == "chat" else prompt, intermediate=str(c["first"]),
                                     answer=str(c["answer"]), distractors=c["distractors"], task_type=TASK, rules=RULES, source="e55wp", split=c["split"], render=template))
    print(f"{cyan}word problems: {len({r['id'].rsplit('-', 1)[0] for r in rows})} kept; failed {sum(failed.values())}{endc}", failed.most_common(8))
    wp_targets = {}
    for q in rows:
        options = [sorted(by_norm[scoring._norm(o)]) for o in q["options"]]
        assert all(options), q["id"]
        wp_targets[q["id"]] = {"gold": options[q["options"].index(q["intermediate"])], "options": options, "gold_index": q["options"].index(q["intermediate"])}
    write_questions("data/e55wp.jsonl", rows)

    t2, t31 = json.load(open("data/sup_targets2.json")), json.load(open("data/e31_targets.json"))
    is_chat = lambda q: q["model_input"].endswith("<|message_model|>")
    out, targets = [], {}
    def add(q, kind, tg, ending=""):
        assert tg[q["id"]]["gold"], q["id"]
        i = q["id"] + ("-sp" if ending else "")
        out.append(q | {"id": i, "e55kind": kind, "split": q.get("split", "train"), "model_input": q["model_input"] + ending + CT * is_chat(q), "e55chat": is_chat(q)})
        targets[i] = tg[q["id"]]
    group = lambda q: q.get("group") or {"multihop": "hop", "typo": "typo", "readout": "readout"}[q["family"]]
    for s in ["train", "v2a", "v2b", "v2c", "v2h"]:
        for q in map(json.loads, open(f"data/{s}.jsonl")):
            g = group(q)
            if q["id"] not in t2 or not t2[q["id"]]["gold"] or g == "readout": continue  # train.jsonl's chat readout rows: v2a-c's one-step rows stand for them
            if g == "hop":
                for e in ([""] if is_chat(q) else ["", " "]): add(q, "hop", t2, e)
            elif g in ("know", "proc", "arith"): add(q, "one", t2)
            else: add(q, {"typo": "typo", "multi": "multi"}[g], t2)
    for q in map(json.loads, open("data/e29tr.jsonl")): add(q, "a2", t31)
    chat31 = [q for q in map(json.loads, open("data/e31tr.jsonl")) if is_chat(q) and t31[q["id"]]["gold"]]
    for sp, n in [("train", 3000), ("sel", 300)]:
        for q in R.sample([q for q in chat31 if q.get("split", "train") == sp], n): add(q, "a2c", t31)
    for q in rows: add(q, "wp", wp_targets)
    # one-step chat rows are most of v2a-c: keep 4,000 for training and 400 held out, and every plain one
    one_chat = [k for k, q in enumerate(out) if q["e55kind"] == "one" and q["e55chat"]]
    keep = set(R.sample([k for k in one_chat if out[k]["split"] == "train"], 4000)) | set(R.sample([k for k in one_chat if out[k]["split"] == "sel"], 400))
    out = [q for k, q in enumerate(out) if k not in set(one_chat) - keep]
    # the a2 rows: 8,000 of e29tr's 12,000 training rows, all 1,200 held out
    a2 = [k for k, q in enumerate(out) if q["e55kind"] == "a2" and q["split"] == "train"]
    out = [q for k, q in enumerate(out) if k not in set(a2) - set(R.sample(a2, 8000))]
    targets = {q["id"]: targets[q["id"]] for q in out}
    test = {q["model_input"].strip() for s in ["clean", "broad", "cand", "cand2", "shift", "e22_hop", "e22_hops", "arith2", "arith2b", "arith2t", "arith2s", "arith2r", "arith2h", "arith2x"] for q in map(json.loads, open(f"data/{s}.jsonl"))}
    clash = [q["id"] for q in out if q["model_input"].removesuffix(CT).strip() in test]
    assert not clash, clash[:5]
    assert len({q["id"] for q in out}) == len(out)
    with open("data/e55tr.jsonl", "w") as fh:
        fh.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in out)
    json.dump(targets, open("data/e55_targets.json", "w"))
    write_questions("data/e55sel.jsonl", [q for q in out if q["split"] == "sel"])  # the held-out rows as a question file, for judging on Tav (the box reads them from e55tr)
    shutil.copy("/tmp/s2_v5ood/questions.jsonl", "data/e55_ood.jsonl")
    c = Counter((q["e55kind"], q["e55chat"], q["split"]) for q in out)
    print(f"{green}data/e55tr.jsonl: {len(out)} rows{endc}")
    for k in sorted(c): print(f"  {k}: {c[k]}")
