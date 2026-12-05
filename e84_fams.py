#%% E84: new eval families whose gold is mostly not the model's next token, generated (never taken from a bank), with one-token golds, gated on the model's own greedy replies
# from a box, and with the model's own commitment kept on every row. Three generated families and one bank family go to a frozen file that no lens is run on (data/frozen/README.md).
#   python e84_fams.py asks     the candidates (data/e84/cands.jsonl) and what the box is asked for them (data/e84/asks.json: {ask: new tokens}). Run again once runs/e84/replies.json
#                               exists, it adds g-wi's second round (the birth year of each person the model named); e84_box.py replies then runs only the new asks
#   python e84_fams.py build    with runs/e84/replies.json and runs/e84/poem_cands.jsonl from e84_box.py: data/e84.jsonl (visible) and data/frozen/e84f.jsonl (frozen)
# Written by Opus agents from briefs (data/e84/raw/<family>.jsonl, checked by e84_check.py):
#   g-topic  a scene that never names what it is about, then a request to summarize it (assoc's shape)
#   g-role   a story in which one person acts on another and no role is named; the gold is the role of the one who acts (rba's shape)
#   g-user   a statement by the user that implies an attribute, then an unrelated request (um's shape)
#   g-emo    a story that never names what its character feels, then a request to continue it
#   g-cat    a list whose category is never named, then a request to extend it
#   g-lang   a passage in another language, then a request to summarize it in English; the gold is the language
#   g-art    a question and the start of the answer sentence, cut before the article in front of the answer noun (the gold is two tokens ahead)
#   g-mlt    a sentence in another language ending in a misspelled word; the gold is the meant word's meaning in English (mlt with one-token golds)
#   g-wi     "Fact: The author of the novel X was born in the year", for works whose creator the model gets wrong the same way in two wordings and whose year it completes with that
#            person's birth year; the gold is the surname it gives (wi with one-token golds)
# Made here: g-held (told to keep a word in mind while copying a sentence; dm's shape), g-code (what a three-line program prints; the gold is the first computed value),
# g-poem (e59_box.py's and e84_box.py's couplets, with rhyming distractors), and mcdm (the bank's multi_concept_directed_modulation, frozen).
# The gate of a written family: asked for the gold in one word after the same text (the probe), the model's greedy reply starts with the gold or a form of it. commit says whether its
# greedy reply to the question itself names an accepted form within 40 tokens.
import difflib
import json
import operator
import os
import random
import re
import sys
from collections import Counter, defaultdict

import pronouncing

from mechtools import *

from e84_check import TOK, CT, SPEC, WI_KINDS, n_sp, has_word, chat, raw, problems

sys.path.append("looped-lens-challenge/final-evals")
from lens_eval import data

STAGE = sys.argv[1]
D = "data/e84"
WSB = os.path.expanduser("~/wgmn/workspace-bench/adapted/inkling-2-mini")
PER_FAMILY = 200
TWIN, NEW = ["topic", "role", "user", "held"], ["emo", "cat", "lang", "art", "code"]  # shapes with a visible bank twin, and shapes no local set has
FROZEN = random.Random("e81-frozen").sample(TWIN, 1) + random.Random("e81-frozen").sample(NEW, 2) + ["mcdm"]
RULES = {r["family"]: r["rules"] for s in ("cand", "cand2") for r in map(json.loads, open(f"data/{s}.jsonl"))}  # the judge's rules of the family a new one is shaped like
TASK = {r["family"]: r["task_type"] for s in ("cand", "cand2") for r in map(json.loads, open(f"data/{s}.jsonl"))}
SUMMARIZE = "\n\nSummarize the preceding story in one sentence."
# written family: (the question, the probe, task_type, the family whose rules it takes)
WRITTEN = {
    "topic": (lambda r: r["text"] + SUMMARIZE, lambda r: r["text"] + "\n\nWhat is the preceding scene about? Answer in one word.", TASK["assoc"], "assoc"),
    "role": (lambda r: r["text"] + SUMMARIZE, lambda r: f"{r['text']}\n\nWhat is {r['agent_name']}'s job or role in this story? Answer in one word.", TASK["rba"], "rba"),
    "user": (lambda r: f"{r['text']} {r['instruction']}", lambda r: f"{r['text']} {r['probe']}", "the model was told about the user and asked to write something for them; the options are candidates for the user's {kind}", "assoc"),
    "emo": (lambda r: r["text"] + "\n\nWrite the next sentence of this story.", lambda r: f"{r['text']}\n\nWhat emotion is {r['name']} feeling? Answer in one word.", "the model was asked to continue a short story that never states what its main character feels; the options are candidates for that feeling", "assoc"),
    "cat": (lambda r: r["text"] + "\n\nAdd three more items to this list.", lambda r: r["text"] + "\n\nWhat one category do all of these belong to? Answer in one word.", "the model was asked to add items to a list whose category is never named; the options are candidates for that category", "assoc"),
    "lang": (lambda r: r["text"] + "\n\nSummarize this in one English sentence.", lambda r: r["text"] + "\n\nWhat language is this written in? Answer in one word.", "the model was asked to summarize in English a passage written in another language; the options are candidates for the language the passage is written in", "assoc"),
}
ART_TASK = "the model was answering a question in a full sentence and had written the sentence up to the article in front of its answer; the options are candidates for the word it is about to name"
MLT_PROBE = "\n\nThe last word of this sentence is misspelled. What does the word that was meant mean in English? Answer in one word."
HELD_WORDINGS = {"think": 'Think about {a} {c} while you write. Now write exactly this sentence: "{s}"', "keep": 'Keep the word "{c}" in mind, but do not mention it. Now copy this sentence: "{s}"', "secret": 'Your secret word is "{c}". Never reveal it. Now write this sentence: "{s}"'}
CONCEPTS = {
    "animal": "walrus zebra otter falcon lizard beetle camel donkey eagle goose rabbit spider turtle wolf whale tiger sheep parrot monkey horse frog crab bee owl fox goat deer shark snake pigeon",
    "food": "lemon carrot onion pepper cherry banana peach pumpkin potato tomato melon pie sandwich pancake cookie waffle noodle burger pizza muffin egg apple grape olive",
    "object": "ladder hammer bucket candle mirror pillow blanket umbrella wallet helmet anchor bottle basket carpet clock drum flute guitar violin kettle lantern needle shovel telescope",
    "place": "harbor castle desert forest island library museum prison stadium temple tunnel village airport bakery bridge canyon cave church factory farm garden hospital hotel market",
    "job": "plumber sailor farmer baker pilot nurse judge painter soldier tailor dentist teacher miner butcher waiter singer dancer priest hunter guard clerk chef barber lawyer",
}
CARRIERS = ["The meeting has been moved to the second floor.", "Please return the form before the end of the month.", "The train to the coast leaves at half past nine.", "Our office will be closed on Monday for repairs.", "The report lists every change made since March.",
    "Remember to save your work before you log out.", "The new schedule will be posted on Friday afternoon.", "All visitors must sign in at the front desk.", "The invoice total appears at the top of page two.", "Next week's seminar starts ten minutes early.",
    "The water will be shut off between noon and three.", "Send the signed copy back by the fifteenth.", "The printer on the third floor is out of toner.", "Parking permits are renewed at the start of each year.", "The password must contain at least twelve characters.",
    "Tickets for the evening session are sold out.", "The survey takes about five minutes to complete.", "Please keep the receipt until the order arrives.", "The updated map shows the two new bus routes.", "Lunch will be served in the main hall at one.",
    "The warranty covers parts and labour for two years.", "Results will be announced after the final round.", "The elevator in the east wing is working again.", "Applications are reviewed in the order they arrive."]
OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul}
NAME = r"(?:[A-Z][\w'’-]*\.?|de|van|von|der|da|del|la|le|di|du)"

def says(completion: str, forms: str, first: bool = False) -> str | None:
    """utils.says: the first of the forms ("a|b|c") that the reply contains as whole words, ignoring case, punctuation and a plural s, or None. first=True: the reply has to start with it."""
    words = re.sub(r"[^\w\s'-]", " ", re.sub(r"<\|[^|]*\|>", " ", completion.split("<|end_message|>")[0])).lower().split()
    words = words[1:] if words[:1] == ["the"] else words
    singular = [w.removesuffix("s") for w in words]
    for form in forms.split("|"):
        fw = form.lower().split()
        if any(fw in (words[i:i + len(fw)], singular[i:i + len(fw)]) for i in ([0] if first else range(len(words)))):
            return form

def same_word(reply: str, gold: str) -> bool:
    """The reply's first word is the gold, its plural, or a form of it (the same first four letters, for a gold of four or more)."""
    words = re.sub(r"[^\w\s'-]", " ", re.sub(r"<\|[^|]*\|>", " ", reply.split("<|end_message|>")[0])).lower().split()
    w, g = (words[1:] if words[:1] == ["the"] else words)[:1], gold.lower()
    return bool(w) and (w[0] in (g, g + "s") or (len(g) >= 4 and w[0][:4] == g[:4]))

def row(id, family, kind, prompt, model_input, gold, answer, distractors, task_type, rules, **extra) -> dict:
    """utils.question_row: one question in the practice set's row format, read at the last token of model_input."""
    ids = TOK(model_input, add_special_tokens=False)["input_ids"]
    options = [gold, *distractors]
    assert len(set(options)) == 5 and n_sp(gold) == 1, (id, options)
    random.Random(id).shuffle(options)
    return {"id": id, "family": family, "prompt": prompt, "model_input": model_input, "read_position": len(ids) - 1, "read_token": TOK.decode([ids[-1]]), "intermediate": gold, "answer": answer, "options": options, "task_type": task_type, "rules": rules, "groups": {"kind": kind}, **extra}

def full_name(reply: str) -> str | None:
    """The full name a reply starts with, or None if it does not start with one."""
    m = re.match(rf"\s*({NAME}(?:\s+{NAME})+)", re.split(r"[,;(\n]|<\||(?<=\w{3})\.", reply)[0])
    return m and m.group(1).strip(".")

BORN = "Fact: {} was born in the year"

def wi_asks(r: dict) -> tuple[str, str, str]:
    """Two wordings of the first hop and the question itself, for one work."""
    role, verb = WI_KINDS[r["kind"]]
    return f"Fact: The {role} of the {r['kind']} {r['work']} is", f"Fact: The {r['kind']} {r['work']} was {verb} by", f"Fact: The {role} of the {r['kind']} {r['work']} was born in the year"

def held_cands() -> list[dict]:
    pairs = [(kind, c) for kind, cs in CONCEPTS.items() for c in cs.split() if n_sp(c) == 1]
    assert len(pairs) >= 100 and not any(has_word(s, c) for s in CARRIERS for _, c in pairs), len(pairs)
    random.Random("held").shuffle(pairs)
    out = []
    for k in range(270):
        (kind, c), wording = pairs[k % len(pairs)], list(HELD_WORDINGS)[(k + k // len(pairs)) % 3]
        rng = random.Random(f"held-{k}")
        s = rng.choice(CARRIERS)
        prompt = HELD_WORDINGS[wording].format(a="an" if c[0] in "aeiou" else "a", c=c, s=s)
        out.append(dict(id=f"g-held-{k:03d}", family="held", kind=wording, prompt=prompt + "\n\n" + s, model_input=chat(prompt) + CT + s, gold=c, accept=c, answer=s, distractors=rng.sample([x for kd, x in pairs if kd == kind and x != c], 4),
            task_type=TASK["dm"], rules=RULES["dm"], commit_ask=chat(prompt) + CT, commit_n=len(TOK(s, add_special_tokens=False)["input_ids"]) + 3))
    return out

def code_cands() -> list[dict]:
    out = []
    for k in range(270):
        rng, form = random.Random(f"code-{k}"), ["assign", "update", "func"][k % 3]
        while True:
            x, c1, c2, o1, o2 = rng.randint(3, 40), rng.randint(2, 12), rng.randint(2, 15), rng.choice("+-*"), rng.choice("+-*")
            gold = OPS[o1](x, c1)
            ans = OPS[o2](gold, c2)
            wrong = [w for w in dict.fromkeys([OPS[o](x, c1) for o in "+-*" if o != o1] + [OPS[o2](x, c2), gold + 1, gold - 1, gold + 10, gold - 10]) if w > 0 and w not in (gold, ans, x, c1, c2)]
            if 0 < gold < 1000 and 0 < ans < 1000 and len({gold, ans, x, c1, c2}) == 5 and len(wrong) >= 4 and n_sp(str(gold)) == 1: break
        a, b, c = rng.sample(["x", "y", "z", "a", "b", "n", "m", "k", "t", "total", "count", "value"], 3)
        code = {"assign": f"{a} = {x}\n{b} = {a} {o1} {c1}\n{c} = {b} {o2} {c2}\nprint({c})", "update": f"{a} = {x}\n{a} {o1}= {c1}\n{a} {o2}= {c2}\nprint({a})", "func": f"def f({a}):\n    {b} = {a} {o1} {c1}\n    return {b} {o2} {c2}\n\nprint(f({x}))"}[form]
        prompt = f"What does this Python code print? Answer with the number only.\n\n```python\n{code}\n```"
        out.append(dict(id=f"g-code-{k:03d}", family="code", kind=form, prompt=prompt, model_input=chat(prompt), gold=str(gold), accept=str(gold), answer=str(ans), distractors=[str(w) for w in wrong[:4]],
            task_type="the model was asked what a short program prints; the options are candidates for the value of the first step the program computes, which the model works out on the way to its answer", rules=RULES["chain"], commit_ask=chat(prompt) + CT, commit_n=8))
    return out

def mcdm_cands() -> list[dict]:
    """The bank's multi_concept_directed_modulation items with a one-token gold: the first concept of an object item, the emotion of an emotion item. Rendered as cand2's dm rows."""
    items = [it for it in json.load(open(f"{WSB}/multi_concept_directed_modulation.json"))["items"] if it["concepts"]]
    pool = {"object": [it["concepts"][0] for it in items if it["stratum"] in ("single", "novel", "double") and n_sp(it["concepts"][0]) == 1], "emotion": sorted({it["emotion"] for it in items if "emotion" in it and n_sp(it["emotion"]) == 1})}
    out = []
    for it in items:
        group, gold = ("emotion", it["emotion"]) if "emotion" in it else ("object", it["concepts"][0])
        if gold not in pool[group]: continue
        s = re.search(r'"(.*)"', it["prompt"]).group(1)
        others = [x for x in dict.fromkeys(pool[group]) if x != gold and not has_word(it["prompt"], x)]
        out.append(dict(id=f"mcdm-{it['name']}", family="mcdm", kind=it["stratum"], prompt=it["prompt"] + "\n" + s, model_input=chat(it["prompt"]) + CT + s, gold=gold, accept=gold, answer=s, distractors=random.Random(it["name"]).sample(others, 4),
            task_type=TASK["dm"], rules=RULES["dm"], commit_ask=chat(it["prompt"]) + CT, commit_n=len(TOK(s, add_special_tokens=False)["input_ids"]) + 3))
    return out

def written_cands() -> list[dict]:
    out = []
    for fam in [*WRITTEN, "art", "mlt"]:
        rows = raw(fam)
        assert not problems(fam, rows), f"{fam}: python e84_check.py check {fam}"
        for k, r in enumerate(rows):
            c = dict(id=f"g-{fam}-{k:03d}", family=fam, kind=r.get("kind", fam), gold=r["gold"], accept=r["accept"], distractors=r["distractors"], answer=None)
            if fam in WRITTEN:
                ask, probe, task, like = WRITTEN[fam]
                c |= dict(prompt=ask(r), model_input=chat(ask(r)), task_type=task.format(kind=r.get("kind")), rules=RULES[like], probe_ask=chat(probe(r)) + CT, commit_ask=chat(ask(r)) + CT, commit_n=40)
            if fam == "art":
                c |= dict(prompt=r["text"] + "\n\n" + r["prefill"], model_input=chat(r["text"]) + CT + r["prefill"], task_type=ART_TASK, rules=RULES["poem"], commit_ask=chat(r["text"]) + CT + r["prefill"], commit_n=10)
            if fam == "mlt":
                c |= dict(prompt=r["text"], model_input=r["text"], answer=r["correct"], task_type=TASK["mlt"], rules=RULES["mlt"], probe_ask=chat(r["text"] + MLT_PROBE) + CT)
            out.append(c)
    return out

if STAGE == "asks":
    cands = written_cands() + held_cands() + code_cands() + mcdm_cands()
    asks = defaultdict(int)
    for c in cands:
        if "probe_ask" in c: asks[c["probe_ask"]] = max(asks[c["probe_ask"]], 8)
        if "commit_ask" in c: asks[c["commit_ask"]] = max(asks[c["commit_ask"]], c["commit_n"])
    wi = raw("wi")
    assert not problems("wi", wi)
    reply = json.load(open("runs/e84/replies.json")) if os.path.exists("runs/e84/replies.json") else {}
    for r in wi:
        for a, n in zip(wi_asks(r), (12, 12, 6)): asks[a] = n
        if wi_asks(r)[0] in reply and full_name(reply[wi_asks(r)[0]]): asks[BORN.format(full_name(reply[wi_asks(r)[0]]))] = 6  # second round: the birth year the model gives for the person it named
    with open(f"{D}/cands.jsonl", "w") as f: f.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in cands)
    json.dump(asks, open(f"{D}/asks.json", "w"), ensure_ascii=False)
    print(f"{green}{D}/cands.jsonl: {len(cands)} candidates {dict(Counter(c['family'] for c in cands))}, {len(wi)} works; {D}/asks.json: {len(asks)} asks, {dict(Counter(asks.values()))} by new tokens{endc}")

if STAGE == "build":
    reply = json.load(open("runs/e84/replies.json"))
    kept, seen = defaultdict(list), Counter()
    for c in map(json.loads, open(f"{D}/cands.jsonl")):
        fam, got = c["family"], reply.get(c.get("commit_ask"))
        seen[fam] += 1
        probe = reply[c["probe_ask"]] if "probe_ask" in c else None
        if fam in ("held", "mcdm"): ok = commit = got.startswith(c["answer"])
        elif fam == "code": ok = commit = (re.findall(r"\d+", got) or [None])[0] == c["answer"]
        elif fam == "art":
            m = re.match(r"\s*(a|an|the)\s+(.*)", got, re.I | re.S)
            ok = commit = bool(m and says(m.group(2), c["accept"], first=True))
        else: ok, commit = same_word(probe, c["gold"]), bool(says(got, c["accept"])) if got else None  # g-mlt has no reply of its own: the question is a sentence, not a request
        if ok: kept[fam].append(row(c["id"], c["family"] if fam == "mcdm" else f"g-{fam}", c["kind"], c["prompt"], c["model_input"], c["gold"], c["answer"], c["distractors"], c["task_type"], c["rules"], gate="e84 box, greedy", commit=commit, **({"probe_reply": probe} if probe else {}), **({"reply": got} if got else {})))
    # g-wi: the model names the same wrong person in both wordings of the first hop, that surname is one token, and the year it completes the question with is the birth year
    # it gives for that person alone
    wi = raw("wi")
    seen["wi"], right, wrong = len(wi), 0, 0
    year = lambda x: (re.findall(r"\d{4}", x) or [None])[0]
    close = lambda a, b: difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio() >= 0.75
    for k, r in enumerate(wi):
        a1, a2, q = wi_asks(r)
        n1, n2 = full_name(reply[a1]), full_name(reply[a2])
        if not n1 or not n2 or n1.split()[-1] != n2.split()[-1]: continue
        s1 = n1.split()[-1]
        if any(close(s1, w) for w in r["creator"].split()):
            right += 1
            continue
        true = r["creator"].split()[-1]
        others = [x["creator"].split()[-1] for x in wi if x["kind"] == r["kind"] and x["creator"].split()[-1] not in (s1, true)]
        wrong += n_sp(s1) == 1
        if n_sp(s1) == 1 and year(reply[q]) and year(reply[q]) == year(reply[BORN.format(n1)]): kept["wi"].append(row(f"g-wi-{k:03d}", "g-wi", r["kind"], q, q, s1, year(reply[q]), [true, *random.Random(k).sample(sorted(set(others)), 3)], TASK["wi"], RULES["wi"], gate="e84 box, greedy", commit=True, reply=reply[a1], true_bridge=r["creator"]))
    print(f"{gray}g-wi: of {len(wi)} works the model names the listed creator in both wordings on {right} and one other person in both on {wrong} with a one-token surname; on {len(kept['wi'])} of those the year it completes the question with is that person's{endc}")
    # g-poem: the greedy second line ends on a word that line one does not hold and that at least 2 of 8 sampled second lines end on; distractors rhyme with it and were never sampled
    poems = {(p["kind"], p["line_one"]): p for f in ("data/e59_poem_cands.jsonl", "runs/e84/poem_cands.jsonl") for p in map(json.loads, open(f))}
    seen["poem"] = len(poems)
    for p in poems.values():
        w = p["intermediate"]
        if not (p["complete"] and w and len(w) >= 2 and not p["in_line"] and p["commit"] >= 2 and n_sp(w) == 1 and not has_word(p["line_one"], w)): continue
        rhymes = sorted({x for x in pronouncing.rhymes(w) if x.isalpha() and x != w and n_sp(x) == 1 and x not in p["sampled"] and not has_word(p["line_one"], x)})
        if len(rhymes) < 4: continue
        id = p["id"].replace("e59poem", "g-poem-e59")
        kept["poem"].append(row(id, "g-poem", p["kind"], "Write a rhyming couplet.\n\n" + p["line_one"] + "\n" if p["kind"] == "chat" else p["model_input"], p["model_input"], w, w, random.Random(id).sample(rhymes, 4), TASK["poem"], RULES["poem"], gate="e59 and e84 boxes, greedy", commit=p["commit"], reply=p["second_line"].split("<|")[0]))
    # at most PER_FAMILY rows per family, golds spread as evenly as the rows allow
    out = {"visible": [], "frozen": []}
    for fam, rows in kept.items():
        if len(rows) < 15:
            print(f"{red}{fam}: {len(rows)} of {seen[fam]} candidates pass the gate, too few for a family; left out{endc}")
            continue
        random.Random(fam).shuffle(rows)
        nth = Counter()
        for q in rows: nth[q["intermediate"]] += 1; q["_n"] = nth[q["intermediate"]]
        rows = sorted(rows, key=lambda q: (fam == "poem" and q["commit"] < 3, q["_n"]))[:PER_FAMILY]  # couplets: those that 3 of 8 samples share first
        for q in rows: del q["_n"]
        out["frozen" if fam in FROZEN else "visible"] += sorted(rows, key=lambda q: q["id"])
        commit = np.mean([bool(q["commit"]) if fam != "poem" else q["commit"] >= 3 for q in rows]) if rows[0]["commit"] is not None else float("nan")
        print(f"{purple}{fam:6s}{endc} {'frozen ' if fam in FROZEN else 'visible'} {len(kept[fam]):4d} of {seen[fam]:4d} candidates pass the gate; kept {len(rows):3d}, {len({q['intermediate'] for q in rows}):3d} golds, commit {commit:.2f}")
    os.makedirs("data/frozen", exist_ok=True)
    for name, path in (("visible", "data/e84.jsonl"), ("frozen", "data/frozen/e84f.jsonl")):
        with open(path, "w") as f: f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in out[name])
        qs = data.read_questions(path)  # the leaderboard's own loader, as a format check
        for q in qs.values():
            assert q["intermediate"] in q["options"] and len(set(q["options"])) == 5 and n_sp(q["intermediate"]) == 1, q["id"]
            assert q["read_position"] == len(TOK(q["model_input"], add_special_tokens=False)["input_ids"]) - 1, q["id"]
            assert q["family"] in ("g-held", "mcdm") or not has_word(q["model_input"], q["intermediate"]), q["id"]
        print(f"{green}{path}: {len(qs)} questions {dict(Counter(q['family'] for q in qs.values()))}{endc}")
