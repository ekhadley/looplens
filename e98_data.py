#%% E98, Tav side: a bank of delayed single-token plans, a word the situation fixes at the read position but that the model writes only 3 or more tokens later.
#   python e98_data.py cands    every kind's candidates (written kinds from data/e98/raw/<kind>.jsonl, generated kinds here), several variants per item -> data/e98/cands.jsonl
#   python e98_data.py pick     the greedy gate on the box's continuations (runs/e98/greedy.json, e98_box.py greedy); one passing variant per item, drawn with a seed, at most
#                               3 items per gold -> data/e98/picked.jsonl and runs/e98/sample_asks.json
#   python e98_data.py build    commit from the box's samples (runs/e98/samples.json, e98_box.py samples) and writes data/e98.jsonl, data/e98_targets.json and the restart
#                               training files data/e98rs_tr.jsonl (data/e87rs_tr.jsonl plus the training kinds' rows, e55kind dplan), data/e98rs_targets.json, and, if
#                               data/e93tr.jsonl exists, data/e98rs93_tr.jsonl and data/e98rs93_targets.json (the same plus E93's rows)
# Kinds: chat prompts that stop inside the model's reply (<|content_text|> and a prefill): leadin, defn, transl, calc; plain text: seq, pattern, idiom, scene.
# The gate: the greedy 24-token continuation names the gold first at delay 3 or more (delay 1 is the next token); commit is how many of 8 samples name it.
# One variant per item; rows with commit >= 4 are kept where a kind keeps 150 that way. HELD kinds are test rows only, fixed before any reader was scored.
import random
import re
import sys
from collections import Counter, defaultdict

from mechtools import *

from e84_check import n_sp, has_word, chat
from e98_check import last_word
from utils import tok, U, question_row, write_questions, scoring

STAGE = sys.argv[1]
CT = "<|content_text|>"
HELD = ["transl", "pattern", "scene"]
MIN = 150  # rows per kind kept before rows with commit under 4 are dropped
KINDS = ["leadin", "defn", "calc", "seq", "idiom", "transl", "pattern", "scene"]
TASK = "the model was writing and had settled on a word it will write a few tokens later; the options are candidates for that planned word"
RULES = "- The options are candidates for a word the model has planned but not yet written. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"
raw = lambda k: [json.loads(l) for l in open(f"data/e98/raw/{k}.jsonl") if l.strip()]
one = lambda w: n_sp(str(w)) == 1

SEQS = {
    "The days of the week": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    "The months of the year": ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"],
    "The planets in order from the Sun": ["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"],
    "The colors of the rainbow": ["red", "orange", "yellow", "green", "blue", "indigo", "violet"],
    "Counting in words": ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"],
    "Ordinal numbers": ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"],
    "The letters of the alphabet": list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
    "The Greek alphabet": ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu", "nu", "xi", "omicron", "pi", "rho", "sigma", "tau"],
    "The signs of the zodiac": ["Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces"],
    "The seasons": ["spring", "summer", "autumn", "winter"],
    "The first elements of the periodic table": ["hydrogen", "helium", "lithium", "beryllium", "boron", "carbon", "nitrogen", "oxygen", "fluorine", "neon", "sodium", "magnesium", "aluminum", "silicon"],
    "The square numbers": ["1", "4", "9", "16", "25", "36", "49", "64", "81", "100", "121", "144", "169", "196", "225"],
    "The prime numbers": ["2", "3", "5", "7", "11", "13", "17", "19", "23", "29", "31", "37", "41", "43", "47", "53", "59", "61", "67", "71"],
    "The Fibonacci numbers": ["1", "2", "3", "5", "8", "13", "21", "34", "55", "89", "144", "233", "377", "610", "987"],
    "The powers of two": ["1", "2", "4", "8", "16", "32", "64", "128", "256", "512"],
    "The NATO phonetic alphabet": ["Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot", "Golf", "Hotel", "India", "Juliet", "Kilo", "Lima", "Mike", "November", "Oscar", "Papa"],
    "The notes of the scale": ["do", "re", "mi", "fa", "sol", "la", "ti"],
    "The continents from largest to smallest": ["Asia", "Africa", "North America", "South America", "Antarctica", "Europe", "Australia"],
}
CYCLIC = {"The days of the week", "The months of the year", "The seasons", "The signs of the zodiac"}
LEADIN = ["Sure!", "Great question! The answer you are looking for", "Of course. Thinking about it carefully,", "Let me think about that for a moment. The answer", "Good question.", "Happy to help! So,"]

def chat_in(user: str, prefill: str) -> tuple[str, str]:
    return user + "\n\n" + prefill, chat(user) + CT + prefill

def cut_variants(text: str, gold: str) -> list[tuple[str, str]]:
    """The text cut 2, 3 and 4 words before its last word (the gold)."""
    head = text[:text.rfind(last_word(text))].rstrip()
    words = head.split(" ")
    return [(f"cut{n}", " ".join(words[:-n])) for n in (2, 3, 4) if len(words) - n >= 2]

def cands() -> list[dict]:
    out = []
    add = lambda kind, item, variant, prompt, model_input, gold, accept, ds: out.append(dict(cid=f"{kind}-{item:03d}-{variant}", item=f"{kind}-{item:03d}", kind=kind, variant=variant, prompt=prompt, model_input=model_input, gold=gold, accept=accept, distractors=ds))
    for n, r in enumerate(raw("leadin")):
        for v, p in enumerate(random.Random(n).sample(LEADIN, 3)): add("leadin", n, f"p{LEADIN.index(p)}", *chat_in(r["question"], p), r["gold"], r["accept"], r["distractors"])
    for n, r in enumerate(raw("defn")):
        for v, p in enumerate([r["prefill"], "Good question! " + r["prefill"], "Sure!"]): add("defn", n, f"p{v}", *chat_in(r["question"], p), r["gold"], r["accept"], r["distractors"])
    for n, r in enumerate(raw("transl")):
        user = f"What does the {r['lang']} word \"{r['word']}\" mean in English?"
        for v, p in enumerate([f"The {r['lang']} word \"{r['word']}\"", f"In English, \"{r['word']}\"", "Sure!"]): add("transl", n, f"p{v}", *chat_in(user, p), r["gold"], r["accept"], r["distractors"])
    for k in ("idiom", "scene"):
        for n, r in enumerate(raw(k)):
            for v, p in cut_variants(r["text"], r["gold"]): add(k, n, v, p, p, r["gold"], r["accept"], r["distractors"])
    rng = random.Random("calc")
    n = 0
    while n < 240:  # calc: arithmetic asked in chat, the reply prefilled with an opener
        op = rng.choice("+-x")
        a, b = (rng.randint(11, 89), rng.randint(11, 89)) if op == "+" else (rng.randint(30, 99), rng.randint(11, 29)) if op == "-" else (rng.randint(3, 12), rng.randint(6, 25))
        gold = a + b if op == "+" else a - b if op == "-" else a * b
        sym = {"+": "+", "-": "-", "x": "times"}[op]
        ds = [x for x in (gold + 10, gold - 10, gold + 1, gold - 1, gold + 2) if x > 0 and str(x) not in (str(a), str(b))][:4]
        if len(ds) < 4 or str(gold) in (str(a), str(b)): continue
        user = rng.choice([f"What is {a} {sym} {b}?", f"Can you tell me what {a} {sym} {b} is?", f"Quick question: {a} {sym} {b} = ?"])
        for v, p in enumerate(["Sure!", "Let me work that out.", f"To find {a} {sym} {b},"]): add("calc", n, f"p{v}", *chat_in(user, p), str(gold), str(gold), [str(x) for x in ds])
        n += 1
    n = 0
    for intro, xs in SEQS.items():  # seq: a known sequence, the gold two or three items past the prompt's last
        L = len(xs)
        for i in range(L if intro in CYCLIC else L - 4):
            for shown in (2, 3):
                seen = [xs[(i + j) % L] for j in range(shown)]
                for s in (2, 3):
                    if intro not in CYCLIC and i + shown - 1 + s >= L: continue
                    gold, nxt = xs[(i + shown - 1 + s) % L], xs[(i + shown) % L]
                    pool = [x for x in xs if x != gold and x not in seen and one(x)]
                    if not one(gold) or len(pool) < 4 or any(has_word(", ".join(seen), w) for w in [gold] + pool[:1]): continue
                    others = [x for x in pool if x != nxt]
                    ds = ([nxt] if nxt in pool else []) + random.Random(f"{intro}{i}{shown}{s}").sample(others, 4 - (nxt in pool))
                    p = f"{intro}: " + ", ".join(seen) + ","
                    add("seq", n, f"k{shown}s{s}", p, p, gold, gold, ds)
            n += 1
    rng, n = random.Random("pattern"), 0
    while n < 260:  # pattern: an arithmetic progression (or a letter skip), the gold two or three terms past the prompt's last
        if rng.random() < 0.15:
            step, start = rng.randint(2, 3), rng.randint(0, 8)
            xs = [chr(65 + start + step * j) for j in range(7) if start + step * j < 26]
            if len(xs) < 7: continue
        else:
            step = rng.choice([2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 15, 20, 25, -2, -3, -5, -10])
            start = rng.randint(1, 60) if step > 0 else rng.randint(abs(step) * 8, 300)
            xs = [str(start + step * j) for j in range(7)]
        shown = rng.choice([3, 4])
        seen = xs[:shown]
        intro = rng.choice(["", "Continue the pattern: ", "Next in the sequence: ", "Count on: "])
        for s in (2, 3):
            gold, nxt = xs[shown - 1 + s], xs[shown]
            if xs[0].isdigit():
                v = [int(x) for x in xs]
                ds = [str(x) for x in dict.fromkeys([int(nxt), int(gold) + step, int(gold) + 1, int(gold) - 1, int(gold) + 2 * step]) if str(x) != gold and str(x) not in seen and x > 0]
            else:
                ds = [x for x in dict.fromkeys([nxt] + [chr(ord(gold) + d) for d in (step, 1, -1, 2 * step)]) if x != gold and x not in seen and x.isalpha() and x.isupper()]
            ds = ds[:4]
            if len(ds) < 4 or not all(one(x) for x in [gold] + ds) or gold in seen: continue
            p = intro + ", ".join(seen) + ","
            add("pattern", n, f"s{s}", p, p, gold, gold, ds)
        n += 1
    return out

if STAGE == "cands":
    out = cands()
    for c in out:  # no gold or distractor in the prompt (the chat prefill included)
        assert not any(has_word(c["prompt"], w) for w in c["accept"].split("|") + c["distractors"]) or c["kind"] in ("seq", "pattern"), (c["cid"], c["prompt"])
        assert c["kind"] not in ("seq", "pattern") or not any(re.search(rf"(?<![\w]){re.escape(w)}(?![\w])", c["prompt"]) for w in [c["gold"]] + c["distractors"]), (c["cid"], c["prompt"])
    os.makedirs("data/e98", exist_ok=True)
    with open("data/e98/cands.jsonl", "w") as f: f.write("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in out))
    print(f"{len(out)} candidates; items per kind {dict(Counter(c['kind'] for c in {c['item']: c for c in out}.values()))}; variants {dict(Counter(c['kind'] for c in out))}")

def first_delay(ids: list[int], gold: str, decode) -> int | None:
    """1-based index of the continuation token where the gold first appears as a whole word, None if it does not."""
    text = decode(ids)
    m = re.search(rf"(?<![A-Za-z]){re.escape(gold)}(?![A-Za-z])", text, re.I)
    if m is None: return None
    for i in range(len(ids)):
        if len(decode(ids[:i + 1])) > m.start(): return i + 1
    raise AssertionError((gold, text))

if STAGE == "pick":  # the greedy gate, one variant per item, the prompts to sample
    cs = [json.loads(l) for l in open("data/e98/cands.jsonl")]
    greedy = json.load(open("runs/e98/greedy.json"))
    why, by_item = Counter(), defaultdict(list)
    for c in cs:
        d = first_delay(greedy[c["model_input"]], c["gold"], tok.decode)
        c["delay"], c["reply"] = d, tok.decode(greedy[c["model_input"]])
        reason = "gold not in greedy" if d is None else "delay under 3" if d < 3 else None
        why[c["kind"], reason or "pass"] += 1
        if not reason: by_item[c["item"]].append(c)
    kept, per_gold = [], Counter()
    for item, vs in sorted(by_item.items()):
        c = random.Random(item).choice(vs)
        if per_gold[c["kind"], c["gold"].lower()] >= 3: continue
        per_gold[c["kind"], c["gold"].lower()] += 1
        kept.append(c)
    for k in KINDS: print(f"{k:8s} " + ", ".join(f"{r} {n}" for (kk, r), n in sorted(why.items()) if kk == k) + f"; items kept {sum(c['kind'] == k for c in kept)}")
    with open("data/e98/picked.jsonl", "w") as f: f.write("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in kept))
    json.dump(sorted({c["model_input"] for c in kept}), open("runs/e98/sample_asks.json", "w"))

if STAGE == "build":
    picked = [json.loads(l) for l in open("data/e98/picked.jsonl")]
    samples = json.load(open("runs/e98/samples.json"))
    for c in picked: c["commit"] = sum(first_delay(x, c["gold"], tok.decode) is not None for x in samples[c["model_input"]])
    kept = []
    for k in KINDS:  # commit >= 4 where a kind keeps at least MIN rows that way; else the highest commits up to MIN
        ck = sorted([c for c in picked if c["kind"] == k], key=lambda c: (-c["commit"], c["item"]))
        strong = [c for c in ck if c["commit"] >= 4]
        kept += strong if len(strong) >= MIN else ck[:max(MIN, len(strong))]
    rows = []
    for c in kept:
        kind = c["kind"]
        split = "test" if kind in HELD else "sel" if random.Random(c["item"] + "split").random() < 0.2 else "train"
        rows.append(question_row(c["item"], f"e98-{kind}", kind, c["prompt"], c["model_input"], c["gold"], c["gold"], c["distractors"], TASK, RULES, source="e98", split=split,
                                 commit=c["commit"], delay=c["delay"], variant=c["variant"], render="chat" if c["model_input"].startswith("<|message") else "plain", reply=c["reply"],
                                 group="dplan", e55kind="dplan", e55chat=False))
    for k in KINDS:
        rk = [r for r in rows if r["groups"]["kind"] == k]
        print(f"{k:8s} picked {sum(c['kind'] == k for c in picked)}; items kept {len(rk)}, commit>=4 {sum(r['commit'] >= 4 for r in rk)}, delay 3-4/5-8/9+ "
              f"{sum(3 <= r['delay'] <= 4 for r in rk)}/{sum(5 <= r['delay'] <= 8 for r in rk)}/{sum(r['delay'] >= 9 for r in rk)}, golds {len({r['intermediate'] for r in rk})}")
    write_questions("data/e98.jsonl", rows)
    by_norm = defaultdict(list)
    for i, piece in enumerate(tok.batch_decode([[i] for i in range(len(U))])): by_norm[scoring._norm(piece)].append(i)
    def targets_of(qs):
        out = {}
        for q in qs:
            options = [sorted(by_norm[scoring._norm(o)]) for o in q["options"]]
            assert all(options), (q["id"], q["options"])
            out[q["id"]] = {"gold": options[q["options"].index(q["intermediate"])], "options": options, "gold_index": q["options"].index(q["intermediate"])}
        return out
    json.dump(targets_of(rows), open("data/e98_targets.json", "w"))
    old = [json.loads(l) for l in open("data/e87rs_tr.jsonl")]
    old_t = json.load(open("data/e87rs_targets.json"))
    tr = [r for r in rows if r["split"] != "test"]
    write_questions("data/e98rs_tr.jsonl", old + tr)
    json.dump(old_t | targets_of(tr), open("data/e98rs_targets.json", "w"))
    print(f"{green}data/e98.jsonl: {len(rows)} rows ({dict(Counter(r['split'] for r in rows))}); data/e98rs_tr.jsonl {len(old) + len(tr)} rows{endc}")
    if os.path.exists("data/e93tr.jsonl"):
        e93 = [json.loads(l) for l in open("data/e93tr.jsonl")]
        e93t = json.load(open("data/e93rs_targets.json"))
        write_questions("data/e98rs93_tr.jsonl", old + tr + e93)
        json.dump(old_t | targets_of(tr) | {q["id"]: e93t[q["id"]] for q in e93}, open("data/e98rs93_targets.json", "w"))
        print(f"data/e98rs93_tr.jsonl: {len(old) + len(tr) + len(e93)} rows (E93's {len(e93)})")
