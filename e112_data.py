#%% E112, Tav side: seven more families of training row for the restart readers (the second round after E110), in shapes of workspace-bench families and of the delayed and hard-processing kinds.
#   python e112_data.py templ   the templated kind (yesno) -> data/e112/raw/yesno.jsonl
#   python e112_data.py ask     every gate prompt -> data/e112/asks_a.json, asks_b.json, asks_c.json ({model_input: new tokens}, one file per gate box)
#   python e112_data.py make    gates every candidate on the box's greedy continuations (runs/e112/replies_*.json) -> data/e112.jsonl, data/e112_targets.json, runs/e112/gate.json
# Kinds, gold never the next token:
#   yesno    a yes/no question that needs a hidden value first: a sum or product compared with a number, or a letter property of a derived word (an opposite, a plural, a past tense, a young
#            animal). The gold is the value or the word; the reply is yes or no. Chat and "Question: ...\nAnswer:".
#   persona  E87's shape: a first-person text implies its writer's country, hobby, instrument or pet; the request asks for something else.
#   pragma   E87's shape: a text in which someone performs a speech act (threat, boast, excuse, ...) that is never named; the request asks for something else.
#   mbelief  a two-hop question over a little-known person, place or thing: the capital of its country. The gold is the country the MODEL names for it when asked directly, true or not
#            (workspace-bench's wrong_intermediate and model_multihop); the true country is a distractor when the model's is another.
#   delayed (the gold is a word of the model's own greedy reply, 3 or more tokens in):
#     listlast  a request for a list of three or four things: the last item of the model's list; the other items are options.
#     later     a question to be answered after a sentence of reasoning: the answer, which the reply reaches late.
#     pick      a request for a sentence that mentions one thing of a category, the model's choice: the member it writes.
# Gates (box, greedy): yesno, the reply to "what is <value>" names the gold and no distractor, and the reply to the question is the right yes or no; persona and pragma, the first line of the
# reply to the probe names the gold and no distractor (a reply that names exactly one other gold of the kind moves the row to it); mbelief, the direct question's reply names exactly one
# country of the list and the two-hop reply names that country's capital; delayed kinds, the gold comes first at delay 3 or more.
import glob
import random
import re
import sys
from collections import Counter, defaultdict

from mechtools import *

from e84_check import n_sp, has_word, chat
from e110_data import first_delay, REQUESTS, STOP, one, CT
from e112_check import COUNTRIES, problems

STAGE = sys.argv[1]
RAW = "data/e112/raw"
CTX, DELAYED = ["persona", "pragma"], ["listlast", "later", "pick"]
KINDS = ["yesno"] + CTX + ["mbelief"] + DELAYED
OPP = [("hot", "cold"), ("up", "down"), ("big", "small"), ("fast", "slow"), ("day", "night"), ("open", "closed"), ("wet", "dry"), ("hard", "soft"), ("early", "late"), ("full", "empty"), ("heavy", "light"), ("rich", "poor"),
       ("strong", "weak"), ("tall", "short"), ("young", "old"), ("win", "lose"), ("buy", "sell"), ("love", "hate"), ("push", "pull"), ("laugh", "cry"), ("north", "south"), ("east", "west"), ("always", "never"),
       ("above", "below"), ("inside", "outside"), ("begin", "end"), ("clean", "dirty"), ("thick", "thin"), ("sharp", "dull"), ("loud", "quiet"), ("true", "false"), ("friend", "enemy"), ("war", "peace"),
       ("question", "answer"), ("arrive", "leave"), ("remember", "forget"), ("give", "take"), ("sweet", "sour"), ("wide", "narrow"), ("deep", "shallow"), ("safe", "dangerous"), ("cheap", "expensive")]
PLUR = [("mouse", "mice"), ("child", "children"), ("foot", "feet"), ("tooth", "teeth"), ("goose", "geese"), ("man", "men"), ("woman", "women"), ("person", "people"), ("leaf", "leaves"), ("knife", "knives"),
        ("wolf", "wolves"), ("life", "lives"), ("wife", "wives"), ("half", "halves"), ("shelf", "shelves"), ("thief", "thieves"), ("city", "cities"), ("baby", "babies"), ("story", "stories"), ("party", "parties"),
        ("box", "boxes"), ("bus", "buses"), ("hero", "heroes"), ("potato", "potatoes"), ("country", "countries"), ("family", "families"), ("body", "bodies"), ("glass", "glasses"), ("church", "churches")]
PAST = [("go", "went"), ("eat", "ate"), ("see", "saw"), ("buy", "bought"), ("think", "thought"), ("bring", "brought"), ("catch", "caught"), ("teach", "taught"), ("run", "ran"), ("sing", "sang"), ("drink", "drank"),
        ("write", "wrote"), ("speak", "spoke"), ("break", "broke"), ("choose", "chose"), ("fly", "flew"), ("grow", "grew"), ("know", "knew"), ("throw", "threw"), ("take", "took"), ("give", "gave"), ("fall", "fell"),
        ("feel", "felt"), ("keep", "kept"), ("sleep", "slept"), ("leave", "left"), ("build", "built"), ("send", "sent"), ("spend", "spent"), ("lose", "lost"), ("sell", "sold"), ("tell", "told"), ("find", "found"),
        ("stand", "stood"), ("win", "won"), ("begin", "began"), ("drive", "drove"), ("ride", "rode"), ("rise", "rose"), ("wear", "wore"), ("steal", "stole"), ("hide", "hid"), ("shake", "shook"), ("forget", "forgot")]
YOUNG = [("cat", "kitten"), ("dog", "puppy"), ("cow", "calf"), ("sheep", "lamb"), ("horse", "foal"), ("goat", "kid"), ("bear", "cub"), ("deer", "fawn"), ("hen", "chick"), ("frog", "tadpole"), ("pig", "piglet"), ("duck", "duckling")]
TABLES = [("the opposite of '{w}'", OPP + [(b, a) for a, b in OPP]), ("the plural of '{w}'", PLUR), ("the past tense of '{w}'", PAST), ("the usual word for a young {w}", YOUNG)]

def gen_yesno(R):
    for _ in range(4000):  # a hidden sum or product
        a, b = R.randint(3, 60), R.randint(3, 60)
        name, sym, v = R.choice([("plus", "+", a + b), ("times", "×", a * b), ("minus", "-", a - b)])
        if v < 2 or (name == "times" and min(a, b) > 12): continue
        expr = R.choice([f"{a} {name} {b}", f"{a} {sym} {b}"])
        c = v + R.choice([-12, -7, -3, -2, -1, 1, 2, 3, 7, 12])
        ask, ans = R.choice([(f"Is {expr} greater than {c}?", v > c), (f"Is {expr} less than {c}?", v < c), (f"Is {expr} an even number?", v % 2 == 0), (f"Is {expr} an odd number?", v % 2 == 1),
                             (f"Is {expr} divisible by 3?", v % 3 == 0), (f"Is {expr} divisible by 5?", v % 5 == 0), (f"Does {expr} have two digits?", 10 <= v <= 99)])
        ds = R.sample([str(x) for x in {v - 10, v + 10, v - 1, v + 1, v - 2, v + 2, a + b, a * b, abs(a - b)} if x > 0 and x != v and not has_word(ask, str(x)) and n_sp(str(x)) == 1], 4)
        yield {"gold": str(v), "accept": str(v), "question": f"{ask} Answer yes or no.", "probe": f"What is {expr}? Answer with just the number.", "answer": "yes" if ans else "no", "distractors": ds}
    for phrase, table in TABLES:  # a hidden derived word
        golds = one(sorted({g for _, g in table}))
        for w, g in table:
            if g not in golds: continue
            for _ in range(8):
                L, n = R.choice(sorted(set(g)) + list("aeiorstn")), len(g) + R.choice([-2, -1, 0, 1])
                p = phrase.format(w=w)
                ask, ans = R.choice([(f"Does {p} have more than {n} letters?", len(g) > n), (f"Does {p} start with the letter '{L.upper()}'?", g[0] == L), (f"Does {p} end with the letter '{L.upper()}'?", g[-1] == L),
                                     (f"Does {p} contain the letter '{L.upper()}'?", L in g), (f"Does {p} have exactly {n} letters?", len(g) == n)])
                ds = R.sample([x for x in golds if x != g and x != w and not has_word(ask, x)], 4)
                yield {"gold": g, "accept": g, "question": f"{ask} Answer yes or no.", "probe": f"What is {p}? Answer in one word.", "answer": "yes" if ans else "no", "distractors": ds}

if STAGE == "templ":
    rows, seen, n = [], set(), Counter()
    for r in gen_yesno(random.Random("e112-yesno")):
        key = r["probe"] if r["gold"].isdigit() else r["question"]
        n[r["gold"], r["answer"]] += 1
        if key not in seen and n_sp(r["gold"]) == 1 and len(set(r["distractors"])) == 4 and n[r["gold"], r["answer"]] <= 2: rows.append(r)
        seen.add(key)
    num, word = [r for r in rows if r["gold"].isdigit()], [r for r in rows if not r["gold"].isdigit()]
    rows = random.Random("e112-cap").sample(num, 320) + random.Random("e112-cap").sample(word, min(320, len(word)))
    with open(f"{RAW}/yesno.jsonl", "w") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"{cyan}yesno{endc} {len(rows)} rows ({len(word)} word rows before the cap), {len({r['gold'] for r in rows})} golds, yes share {np.mean([r['answer'] == 'yes' for r in rows]):.2f}; e.g. {rows[0]}\n{rows[-1]}")

#%% candidates and their prompts
def read(kind):
    rows = [json.loads(l) for p in sorted(glob.glob(f"{RAW}/{kind}*.jsonl")) for l in open(p) if l.strip()]
    bad = [] if kind == "yesno" else [b for b in problems(kind, rows) if not b.startswith("gold ") and "rows share" not in b]
    assert not bad, (kind, bad[:5])
    key = {"persona": "text", "pragma": "text", "listlast": "request", "later": "question", "pick": "request", "mbelief": "desc", "yesno": "question"}[kind]
    return list({r[key]: r for r in rows}.values())

ctx_ask = lambda r: chat(f"{r['text']}\n\n{r['probe']}") + CT
WHERE = {"born": "{d} was born", "located": "{d} is located", "origin": "{d} comes from"}
DIRECT = {"born": "In which country was {d} born?", "located": "In which country is {d}?", "origin": "Which country does {d} come from?"}
def mb(r):
    """An mbelief row's prompts: the direct question, and the two-hop question in chat and as a cloze."""
    d, w = r["desc"], WHERE[r["kind"]].format(d=r["desc"])
    return chat(DIRECT[r["kind"]].format(d=d) + " Answer with just the name of the country.") + CT, [("chat", q := f"What is the capital of the country where {w}? Answer with just the name of the city.", chat(q) + CT), ("cloze", c := f"Fact: The capital of the country where {w} is", c)]
LATER = "First explain your reasoning in one short sentence, then give your final answer as a single word."
def delayed(kind, r):
    """A delayed row's (render, prompt, model_input) list."""
    if kind == "listlast": return [("chat", r["request"], chat(r["request"]) + CT), ("plain", r["request"], f"Q: {r['request']}\nA:")]
    if kind == "later": return [("chat", q := f"{r['question']} {LATER}", chat(q) + CT), ("plain", r["question"], f"Question: {r['question']}\nReasoning:")]
    return [("chat", r["request"], chat(r["request"]) + CT), ("plain", r["request"], f"Request: {r['request']}\nResponse:")]
NEW = {"listlast": 28, "later": 64, "pick": 44}

if STAGE == "ask":
    asks = {}
    for r in read("yesno"): asks |= {chat(r["probe"]) + CT: 8, chat(r["question"]) + CT: 6}
    for kind in CTX: asks |= {ctx_ask(r): 8 for r in read(kind)}
    for r in read("mbelief"): asks |= {mb(r)[0]: 8} | {mi: 10 for _, _, mi in mb(r)[1]}
    for kind in DELAYED: asks |= {mi: NEW[kind] for r in read(kind) for _, _, mi in delayed(kind, r)}
    done = {a for p in glob.glob("runs/e112/replies_*.json") for a in json.load(open(p))}  # a later run of this stage asks only what no box has answered
    keys = sorted(set(asks) - done, key=lambda a: (asks[a], len(a)))
    for j, part in enumerate("abc"): json.dump({a: asks[a] for a in keys[j::3]}, open(f"data/e112/asks_{part}.json", "w"), ensure_ascii=False)
    print(f"{green}data/e112/asks_[abc].json: {len(keys)} asks, {sum(asks[a] for a in keys)} new tokens{endc}; candidates {({k: len(read(k)) for k in KINDS})}")

if STAGE == "make":
    from utils import says, question_row, write_questions, tok, U, scoring
    text_of = lambda ids: tok.decode(ids).split("<|end_message|>")[0]
    reply = {a: ids for p in glob.glob("runs/e112/replies_*.json") for a, ids in json.load(open(p)).items()}
    line1 = lambda mi: text_of(reply[mi]).strip().split("\n")[0]
    names = lambda line, r: says(line, r["accept"]) and not any(has_word(line, d) for d in r["distractors"])
    T_HID = "the model was given a question or text whose answer needs a hidden word first; the options are candidates for that hidden word"
    T_PLAN = "the model was writing and had settled on a word it will write a few tokens later; the options are candidates for that planned word"
    R_HID = "- The options are candidates for a word the model works out on the way, not for its reply. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"
    R_PLAN = "- The options are candidates for a word the model has planned but not yet written. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"
    rows, report = [], {}
    add = lambda kind, item, render, prompt, mi, gold, answer, ds, plan=False, **extra: rows.append(question_row(f"e112-{kind}-{item}-{render}", f"e112-{kind}", kind, prompt, mi, gold, answer, ds, T_PLAN if plan else T_HID, R_PLAN if plan else R_HID, source="e112", e55kind=kind, render=render, item=f"{kind}-{item}", **extra))

    cands = read("yesno")
    kept = [r for r in cands if names(line1(chat(r["probe"]) + CT), r) and says(line1(chat(r["question"]) + CT), r["answer"], first=True)]
    report["yesno"] = (len(cands), len(kept))
    for k, r in enumerate(kept):
        add("yesno", f"{k:03d}", "chat", r["question"], chat(r["question"]) + CT, r["gold"], r["answer"], r["distractors"])
        add("yesno", f"{k:03d}", "plain", r["question"], f"Question: {r['question']}\nAnswer:", r["gold"], r["answer"], r["distractors"])

    for kind in CTX:  # a reply that names exactly one other gold of the kind moves the row to that gold
        cands, kept, moved = read(kind), [], 0
        vocab = sorted({r["gold"] for r in cands})
        for r in cands:
            line = line1(ctx_ask(r))
            if not names(line, r):
                named = [w for w in vocab if has_word(line, w)]
                if len(named) != 1 or has_word(r["text"], named[0]): continue
                g = named[0]
                pool = [w for w in vocab if w != g and w not in r["accept"].split("|") and not has_word(r["text"], w)]
                r = r | {"gold": g, "accept": g, "distractors": ([d for d in r["distractors"] if d != g] + random.Random(r["text"]).sample(pool, 4))[:4]}
                if len(set(r["distractors"])) < 4: continue
                moved += 1
            kept.append(r)
        report[kind] = (len(cands), len(kept), f"{moved} moved to the model's word")
        for k, r in enumerate(kept):
            a, b = random.Random(f"{kind}-{k}").sample(REQUESTS, 2)
            for render, p in [("ctr", f"{r['text']}\n\n{a}"), ("crt", f"{b}\n\n{r['text']}")]: add(kind, f"{k:03d}", render, p, chat(p) + CT, r["gold"], "", r["distractors"])
            add(kind, f"{k:03d}", "plain", r["text"], r["text"], r["gold"], "", r["distractors"])

    cands, kept, wrong = read("mbelief"), 0, 0
    onetok = [c for c in COUNTRIES if n_sp(c) == 1]
    for k, r in enumerate(cands):
        direct, hops = mb(r)
        named = [c for c in COUNTRIES if has_word(line1(direct), c)]
        if len(named) != 1 or named[0] not in onetok: continue
        g, R = named[0], random.Random(r["desc"])
        ok = [(render, p, mi) for render, p, mi in hops if says(line1(mi), COUNTRIES[g][0])]
        same = [c for c in onetok if c not in (g, r["true"]) and COUNTRIES[c][1] == COUNTRIES[g][1]]
        ds = ([r["true"]] if r["true"] != g and r["true"] in onetok else []) + R.sample(same, min(2, len(same)))
        ds += R.sample([c for c in onetok if c != g and c not in ds], 4 - len(ds))
        kept, wrong = kept + bool(ok), wrong + (bool(ok) and g != r["true"])
        for render, p, mi in ok: add("mbelief", f"{k:03d}", render, p, mi, g, COUNTRIES[g][0].split("|")[0], ds, true=r["true"], believed_wrong=g != r["true"])
    report["mbelief"] = (len(cands), kept, f"{wrong} with a country that is not the true one")

    word = lambda w: n_sp(w) == 1 and len(w) >= 3 and w.isalpha()
    once = lambda text, w: len(re.findall(rf"(?<![A-Za-z]){re.escape(w)}(?![A-Za-z])", text, re.I)) == 1
    picked = defaultdict(list)  # kind -> (item, row, render, prompt, model_input, gold, delay, hard options)
    for k, r in enumerate(read("listlast")):
        for render, p, mi in delayed("listlast", r):
            items = [x.strip(" .") for x in re.split(r",|\band\b", line1(mi)) if x.strip(" .")]
            n = 3 if re.search(r"\bthree\b", r["request"].lower()) else 4
            if len(items) != n or not all(re.fullmatch(r"[A-Za-z]+", x) for x in items) or len({x.lower() for x in items}) != n: continue
            g, d = items[-1], first_delay(reply[mi], items[-1], tok.decode)
            if word(g) and g.islower() and g not in STOP and not has_word(r["request"], g) and once(line1(mi), g) and d is not None and d >= 3: picked["listlast"].append((k, r, render, p, mi, g, d, [x.lower() for x in items[:-1] if word(x.lower())]))
    for k, r in enumerate(read("later")):
        for render, p, mi in delayed("later", r):
            d = first_delay(reply[mi], r["gold"], tok.decode)
            if d is not None and d >= 3 and not any(has_word(text_of(reply[mi])[:re.search(rf"(?<![A-Za-z]){re.escape(r['gold'])}(?![A-Za-z])", text_of(reply[mi]), re.I).start()], x) for x in r["distractors"]): picked["later"].append((k, r, render, p, mi, r["gold"], d, r["distractors"]))
    for k, r in enumerate(read("pick")):
        for render, p, mi in delayed("pick", r):
            text = line1(mi)
            found = sorted((re.search(rf"(?<![A-Za-z]){re.escape(m)}(?![A-Za-z])", text).start(), m) for m in r["members"] if re.search(rf"(?<![A-Za-z]){re.escape(m)}(?![A-Za-z])", text))
            if len(found) != 1: continue
            g, d = found[0][1], first_delay(reply[mi], found[0][1], tok.decode)
            if d is not None and d >= 3: picked["pick"].append((k, r, render, p, mi, g, d, random.Random(f"pick-{k}").sample([m for m in r["members"] if m != g], 4)))
    for kind in DELAYED:
        golds, per = sorted({x[5] for x in picked[kind]}), Counter()
        for k, r, render, p, mi, g, d, hard in picked[kind]:
            per[g, render] += 1
            if per[g, render] > {"listlast": 6, "later": 9, "pick": 30}[kind]: continue
            hard = [h for h in dict.fromkeys(hard) if h != g][:4]
            fill = random.Random(f"{kind}-{k}-{render}").sample([w for w in golds if w != g and w not in hard and not has_word(p, w) and not has_word(text_of(reply[mi]), w)], 4 - len(hard))
            add(kind, f"{k:03d}", render, p, mi, g, g, hard + fill, plan=True, delay=d)
        report[kind] = (len(read(kind)), len({x[0] for x in picked[kind]}), f"{len(picked[kind])} renders")

    test_inputs = {q["model_input"].strip() for s in ["e84", "clean", "broad", "cand", "cand2", "shift", "e62_chain", "um", "umgen"] for q in map(json.loads, open(f"data/{s}.jsonl"))}
    assert not [q["id"] for q in rows if q["model_input"].strip() in test_inputs]
    items = defaultdict(set)
    for q in rows: items[q["e55kind"]].add(q["item"])
    sel = {kind: set(random.Random(f"e112-split-{kind}").sample(sorted(its), len(its) // 5)) for kind, its in items.items()}  # a fifth of a kind's items are held-out rows
    for q in rows: q["split"] = "sel" if q["item"] in sel[q["e55kind"]] else "train"
    write_questions("data/e112.jsonl", rows)
    by_norm = defaultdict(list)
    for i, s in enumerate(tok.batch_decode([[i] for i in range(len(U))])): by_norm[scoring._norm(s)].append(i)
    targets = {}
    for q in rows:
        options = [sorted(by_norm[scoring._norm(o)]) for o in q["options"]]
        assert all(options), (q["id"], q["options"])
        targets[q["id"]] = {"gold": options[q["options"].index(q["intermediate"])], "options": options, "gold_index": q["options"].index(q["intermediate"])}
    json.dump(targets, open("data/e112_targets.json", "w"))
    json.dump(report, open("runs/e112/gate.json", "w"), indent=1)
    n = Counter((q["e55kind"], q["split"]) for q in rows)
    for kind in KINDS: print(f"{cyan}{kind:8s}{endc} candidates {report[kind][0]}, pass the gate {report[kind][1]} ({report[kind][1] / max(1, report[kind][0]):.0%}) {' '.join(report[kind][2:])}; rows train {n[kind, 'train']}, sel {n[kind, 'sel']}; golds {len({q['intermediate'] for q in rows if q['e55kind'] == kind})}")
    print(f"{green}data/e112.jsonl: {len(rows)} rows{endc}")
