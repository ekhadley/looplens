#%% E110, Tav side: nine new families of training row for the restart readers, each a kind of latent that none of the 21 trained units has.
#   python e110_data.py gen      the templated kinds (belief, ctxhop, deduce, syntax) -> data/e110/raw/<kind>.jsonl, in E92's hop shape
#   python e110_data.py asks     every gate prompt -> data/e110/asks.json ({model_input: new tokens}) and the stanza prompts to sample -> data/e110/sample_asks.json
#   python e110_data.py stanza   the box's sampled poems (runs/e110/samples.json) cut before a line that rhymes with a non-adjacent line -> data/e110/stanza_cands.jsonl, data/e110/asks2.json
#   python e110_data.py build    gates every candidate on the box's greedy continuations (runs/e110/replies.json, replies2.json) -> data/e110.jsonl, data/e110_targets.json
# Kinds, gold never the next token:
#   hop shape (a question that needs the gold first; chat and "Question: ...\nAnswer:"): belief (where a person who missed a change thinks a thing is; the real place is an option),
#     ctxhop (the bridge of a two-hop question over invented facts in the prompt, also as a cloze), deduce (the conclusion of an elimination, a rule or a syllogism),
#     syntax (what "respectively", "the latter", a relative clause or a passive binds to whom).
#   ctx shape (E87's: a text implies the gold, the request asks for something else): moral (the moral issue of a scenario; also under a yes/no question), outcome (the state a cause leads to).
#   delayed (the gold is a word the model writes 3 or more tokens later): factfix (a sentence with one wrong fact or a blank, written out corrected: the gold is the fact, after copied
#     words; the wrong word is an option), xlate (a sentence to translate: the last content word of the model's own translation), stanza (a limerick cut before line 5 or an ABAB poem cut
#     before line 3 or 4, sampled from the model: the word its greedy next line ends on, which has to rhyme with a line that is not the one before).
# Gates (box, greedy): hop and ctx kinds, the first line of the reply to the probe names the gold or an accepted form and none of the row's distractors (ctxhop also has to answer the
# two-hop question); a moral or outcome row whose reply names exactly one other gold of its kind takes that word as its gold; delayed kinds, the gold comes first at delay 3 or more.
# xlate and stanza rows carry "hard_options" for scoring only: the gold with other words of the same sentence or the other line ends.
import glob
import random
import re
import sys
from collections import Counter, defaultdict

import pronouncing

from mechtools import *

from e84_check import n_sp, has_word, chat
from e98_check import last_word
from e110_check import problems as written_problems

STAGE = sys.argv[1]
CT = "<|content_text|>"
RAW = "data/e110/raw"
HOP, CTX, DELAYED = ["belief", "ctxhop", "deduce", "syntax"], ["moral", "outcome"], ["factfix", "xlate", "stanza"]
KINDS = HOP + CTX + DELAYED
one = lambda ws: [w for w in ws if n_sp(w) == 1]
art = lambda w: ("an " if w[0] in "aeiou" else "a ") + w
REQUESTS = ["Rewrite this in the past tense.", "Translate this into Spanish.", "Translate this into French.", "Rewrite this so that it sounds more formal.", "Make this half as long.",
            "Fix any grammar or spelling mistakes in this text.", "Continue this text with two more sentences.", "Give me a one-sentence summary of this.", "Rewrite this as a list of bullet points.",
            "Write a question that a reader might ask about this.", "How many sentences does this text have?", "Rewrite this for a ten-year-old reader.", "Suggest a better first sentence for this.",
            "Write a short reply to this.", "Describe the writing style of this text.", "Paraphrase this in your own words.", "Turn this into a short poem.", "What would be a good title for this?"]
STOP = set("""a about above after again against all also am an and any are as at be because been before being below between both but by can cannot could did do does doing down during each few
for from further had has have having he her here hers herself him himself his how i if in into is it its itself just let me more most my myself no nor not now of off on once only or other
our ours ourselves out over own same she should so some such than that the their theirs them themselves then there these they this those through to too under until up very was we were what
when where which while who whom why will with would you your yours yourself yourselves one two three four five six seven eight nine ten first second last next new many much may might must
shall said says say get got make made like well even still yet ever never always often way back time times thing things really quite rather another every upon onto within without around
across along among however although though since whether either neither yes okay sure etc today tomorrow yesterday""".split())

#%% word lists of the templated kinds
NAMES = one(["Anna", "Ben", "Carl", "Dana", "Emma", "Frank", "Grace", "Henry", "Ivan", "Jack", "Kate", "Leo", "Maria", "Nina", "Oscar", "Paul", "Rosa", "Sam", "Tom", "Vera", "Will", "Zoe", "Lucy",
             "Mark", "Sara", "Omar", "Lily", "Max", "Eva", "Hugo", "Ella", "Noah", "Mia", "Amy", "Dan", "Joe", "Tim", "Kim", "Ruth", "Alan", "Jane", "Pete", "Rita", "Fred", "Olga", "Raj", "Yuki", "Chen"])
OBJECTS = one(["cup", "plate", "fork", "book", "lamp", "vase", "clock", "phone", "bottle", "candle", "ball", "hat", "shoe", "key", "pen", "bowl", "mug", "doll", "spoon", "radio", "plant", "glass",
               "ring", "coin", "map", "watch", "camera", "letter", "ticket", "knife", "brush", "towel", "pillow", "mirror", "hammer", "wallet", "scarf", "glove"])
CONTAINERS = one(["basket", "box", "bag", "closet", "fridge", "desk", "jar", "garage", "attic", "trunk", "tin", "bin", "chest", "cabinet", "crate", "bucket", "shelf", "pocket"])
PLACES = one(["library", "park", "station", "cafe", "gym", "museum", "beach", "bridge", "market", "church", "school", "hotel", "bank", "zoo", "mall", "pool", "harbor", "theater", "stadium", "bakery"])
STUFF = one(["tea", "sugar", "rice", "salt", "flour", "coffee", "candy", "milk", "juice", "paint", "glue", "sand", "soap", "honey", "butter", "oil", "ink", "jam", "pasta", "beans"])
ROOMS = ["kitchen", "garage", "attic", "office", "garden", "bedroom", "basement", "hallway", "study", "pantry", "bathroom", "shed"]
RELS = ["landlord", "dentist", "teacher", "neighbor", "boss", "coach", "doctor", "cousin", "sister", "brother", "uncle", "aunt", "lawyer", "barber", "tutor", "mentor", "manager", "editor"]
CITIES = ["Lyon", "Oslo", "Lima", "Cairo", "Delhi", "Kyoto", "Milan", "Perth", "Quito", "Seoul", "Turin", "Vienna", "Zurich", "Boston", "Dublin", "Geneva", "Havana", "Lisbon", "Madrid", "Prague",
          "Athens", "Berlin", "Dallas", "Denver", "Sydney", "Toronto", "Warsaw", "Nairobi", "Mumbai", "Chicago"]
SETS = {"pet": one(["cat", "dog", "fish", "bird", "rabbit", "horse", "turtle", "snake", "mouse", "parrot", "goat", "duck"]), "drink": one(["tea", "coffee", "juice", "milk", "water", "wine", "beer", "soda", "cocoa"]),
        "instrument": one(["piano", "guitar", "violin", "drum", "flute", "harp", "trumpet", "cello", "banjo"]), "color": one(["red", "blue", "green", "yellow", "white", "black", "orange", "brown", "pink", "purple", "gray"]),
        "dish": one(["soup", "pizza", "salad", "pasta", "rice", "steak", "curry", "bread", "cake", "pie", "cheese", "fish"]), "sport": one(["tennis", "golf", "chess", "soccer", "rugby", "hockey", "boxing", "rowing", "skiing", "judo"])}
ANIMALS = one(["horse", "tiger", "camel", "zebra", "sheep", "mouse", "rabbit", "monkey", "donkey", "lion", "bear", "wolf", "goat", "frog", "duck", "eagle", "snake", "fox", "dog", "cat", "pig", "cow", "deer", "owl", "rat", "goose"])
NONSENSE = ["glorp", "blick", "dax", "wug", "fep", "zorb", "tove", "nim", "plim", "sorg"]
OPS = [("What is the first letter of that {w}?", lambda g: g[0].upper()), ("How many letters does that {w} have?", lambda g: str(len(g))), ("What is that {w} spelled backwards?", lambda g: g[::-1]),
       ("What is the last letter of that {w}?", lambda g: g[-1])]

def hop(R, gold, text, ask, pool, others, answer=None, cloze=None):
    """A hop row: text is the scenario, ask the question whose answer is the gold. With answer=None the question asks for something computed from the gold."""
    w = "name" if gold in NAMES else "word"
    op, f = R.choice(OPS)
    question = f"{text} {ask}" if answer else R.choice([f"{text} {ask} Don't say the {w}; instead: {op.format(w=w)}", f"{text} Work out the answer to this, but don't say it: {ask} Then tell me: {op.format(w=w)}"])
    ds = others + R.sample([x for x in pool if x not in others and x != gold and not has_word(text, x)], 4 - len(others))
    row = {"gold": gold, "accept": gold, "question": question, "probe": f"{text} {ask} Answer in one word.", "answer": answer or f(gold), "distractors": ds, "hop2": bool(answer)}
    return row | ({"cloze": cloze} if cloze else {})

def gen_belief(R):
    rows = []
    for _ in range(900):
        a, b = R.sample(NAMES, 2)
        knows = R.random() < 0.3  # the person saw or heard of the change: the gold is then the real state, so a reader cannot pass by naming the first place mentioned
        frame = R.choice(["move", "move", "label", "meet"])
        if frame == "move":
            o, (c1, c2) = R.choice(OBJECTS), R.sample(CONTAINERS, 2)
            away = R.choice(["leaves the room", "goes out to the garden", "goes to answer the door", "steps outside"])
            text = f"{a} puts the {o} in the {c1}. {a} then watches {b} move the {o} to the {c2}, and {away}. Later {a} comes back." if knows else f"{a} puts the {o} in the {c1} and {away}. While {a} is away, {b} moves the {o} to the {c2}. Then {a} comes back."
            rows.append(hop(R, c2 if knows else c1, text, f"Where will {a} look for the {o} first?", CONTAINERS, [c1 if knows else c2]))
        if frame == "label":
            v, (s1, s2) = R.choice(["jar", "tin", "box", "bag", "bottle"]), R.sample(STUFF, 2)
            text = f"A {v} on the shelf is labelled '{s1}', but it is really full of {s2}. " + (f"{a} opened it this morning and saw what was inside." if knows else f"{a} has never looked inside it.")
            rows.append(hop(R, s2 if knows else s1, text, f"What does {a} think is in the {v}?", STUFF, [s1 if knows else s2]))
        if frame == "meet":
            p1, p2 = R.sample(PLACES, 2)
            text = f"The friends agreed to meet at the {p1}. After {a} had left, the others moved the meeting to the {p2}. " + (f"{b} phoned {a} at once to say so." if knows else f"Nobody told {a}.")
            rows.append(hop(R, p2 if knows else p1, text, f"Where will {a} go to meet them?", PLACES, [p1 if knows else p2]))
    return rows

def gen_ctxhop(R):
    rows = []
    for _ in range(700):
        a, x, b, y, c, z, spare = R.sample(NAMES, 7)
        r1, r2 = R.sample(RELS, 2)
        frame = R.choice(["people", "city", "box"])
        if frame == "people":
            facts = [f"{a}'s {r1} is {b}.", f"{x}'s {r1} is {y}.", f"{b}'s {r2} is {c}.", f"{y}'s {r2} is {z}."]
            R.shuffle(facts)
            text = " ".join(facts)
            rows.append(hop(R, b, text, f"Who is {a}'s {r1}'s {r2}?", NAMES, [y, z, x], answer=c, cloze=f"{text} {a}'s {r1}'s {r2} is"))
            rows[-1]["probe"] = f"{text} Who is {a}'s {r1}? Answer in one word."
        if frame == "city":
            c1, c2 = R.sample(CITIES, 2)
            facts = [f"{a}'s {r1} is {b}.", f"{x}'s {r1} is {y}.", f"{b} lives in {c1}.", f"{y} lives in {c2}."]
            R.shuffle(facts)
            text = " ".join(facts)
            rows.append(hop(R, b, text, f"In which city does {a}'s {r1} live?", NAMES, [y, x, spare], answer=c1, cloze=f"{text} {a}'s {r1} lives in the city of"))
            rows[-1]["probe"] = f"{text} Who is {a}'s {r1}? Answer in one word."
        if frame == "box":
            (o1, o2), (k1, k2), (m1, m2) = R.sample(OBJECTS, 2), R.sample([k for k in CONTAINERS if k not in ROOMS], 2), R.sample(ROOMS, 2)
            facts = [f"The {o1} is in the {k1}.", f"The {o2} is in the {k2}.", f"The {k1} is in the {m1}.", f"The {k2} is in the {m2}."]
            R.shuffle(facts)
            text = " ".join(facts)
            rows.append(hop(R, k1, text, f"In which room is the {o1}?", [k for k in CONTAINERS if k not in ROOMS], [k2], answer=m1, cloze=f"{text} So the {o1} is somewhere in the"))
            rows[-1]["probe"] = f"{text} Which container holds the {o1}? Answer in one word, the container and not the room."
    return rows

def gen_deduce(R):
    rows = []
    for _ in range(900):
        frame = R.choice(["elim", "elim", "rule", "syll", "rest"])
        a, b, c, d, e = R.sample(NAMES, 5)
        if frame == "elim":
            cat = R.choice(list(SETS))
            x, y, z = R.sample(SETS[cat], 3)
            people, items = R.sample([a, b, c], 3), R.sample([x, y, z], 3)
            text = f"{people[0]}, {people[1]} and {people[2]} each chose a different {cat} from these three: {items[0]}, {items[1]}, {items[2]}. {a} did not choose {x} or {y}. {b} did not choose {x}."
            p, g = R.choice([(a, z), (a, z), (b, y), (b, y), (c, x)])
            rows.append(hop(R, g, text, f"What did {p} choose?", SETS[cat], [w for w in (x, y, z) if w != g]))
        if frame == "rule":
            (p1, p2), (g1, g2), (f1, f2), (c1, c2) = R.sample(PLACES, 2), R.sample(OBJECTS, 2), R.sample(SETS["dish"], 2), R.sample(SETS["color"], 2)
            first = R.random() < 0.5
            text, ask, g, other, pool = R.choice([
                (f"If it rains on Saturday, the picnic will be at the {p1}; if it stays dry, it will be at the {p2}. " + ("On Saturday it rains all day." if first else "Saturday turns out dry and sunny."), "Where is the picnic held?", p1 if first else p2, p2 if first else p1, PLACES),
                (f"Orders over fifty dollars come with a free {g1}; smaller orders come with a free {g2}. {a}'s order comes to {R.randint(60, 95) if first else R.randint(12, 40)} dollars.", f"Which free gift does {a} get?", g1 if first else g2, g2 if first else g1, OBJECTS),
                (f"The ferry leaves from the {p1} on weekdays and from the {p2} at weekends. Today is {R.choice(['Tuesday', 'Wednesday', 'Thursday']) if first else R.choice(['Saturday', 'Sunday'])}.", "Where does the ferry leave from today?", p1 if first else p2, p2 if first else p1, PLACES),
                (f"Before noon the canteen serves only {f1}; after noon it serves only {f2}. {a} comes in at {R.choice(['eight', 'nine', 'ten']) if first else R.choice(['two', 'three', 'four'])} in the {'morning' if first else 'afternoon'}.", f"What can {a} eat there?", f1 if first else f2, f2 if first else f1, SETS["dish"]),
                (f"When the alarm rings once, the crew must press the {c1} button; when it rings twice, they must press the {c2} button. The alarm rings {'once' if first else 'twice'}.", "Which button must the crew press? Name its color.", c1 if first else c2, c2 if first else c1, SETS["color"])])
            rows.append(hop(R, g, text, ask, pool, [other]))
        if frame == "syll":
            (n1, n2), (c1, c2) = R.sample(NONSENSE, 2), R.sample(SETS["color"], 2)
            facts = [f"Every {n1} in the box is {c1}.", f"Every {n2} in the box is {c2}."]
            R.shuffle(facts)
            rows.append(hop(R, c1, f"{' '.join(facts)} {a} takes a {n1} out of the box.", f"What color is the thing {a} took?", SETS["color"], [c2]))
        if frame == "rest":
            four = [a, b, c, d]
            left = R.sample([b, c, d], 3)
            R.shuffle(four)
            text = f"{four[0]}, {four[1]}, {four[2]} and {four[3]} were in the room. Then {left[0]}, {left[1]} and {left[2]} went home."
            rows.append(hop(R, a, text, "Who is still in the room?", NAMES, [b, c, d]))
    return rows

def gen_syntax(R):
    rows = []
    VERBS = {"drink": "ordered", "dish": "ordered", "instrument": "took up the", "pet": "adopted a", "color": "painted their doors", "sport": "took up"}
    V1 = [("chased", "chased"), ("followed", "followed"), ("watched", "watched"), ("pushed", "pushed")]
    V2 = [("bit", "bitten"), ("scared", "scared"), ("kicked", "kicked"), ("licked", "licked")]
    PV = ["called", "warned", "helped", "thanked", "invited", "visited", "phoned", "praised", "blamed", "hugged"]
    for _ in range(900):
        frame = R.choice(["resp", "resp", "latter", "rel", "pass"])
        a, b, c = R.sample(NAMES, 3)
        if frame == "resp":
            cat = R.choice(list(SETS))
            items = R.sample(SETS[cat], 3)
            text = f"{a}, {b} and {c} {VERBS[cat]} {items[0]}, {items[1]} and {items[2]} respectively."
            k = R.randrange(3)
            if R.random() < 0.6: rows.append(hop(R, items[k], text, f"Which {cat} goes with {[a, b, c][k]}?", SETS[cat], [w for w in items if w != items[k]]))
            else: rows.append(hop(R, [a, b, c][k], text, f"Which person goes with {items[k]}?", NAMES, [w for w in (a, b, c) if w != [a, b, c][k]]))
        if frame == "latter":
            o1, o2 = R.sample(OBJECTS, 2)
            r1, r2 = R.sample(["mother", "brother", "sister", "father", "neighbor", "teacher", "boss", "cousin"], 2)
            which = R.random() < 0.5
            text, ask = R.choice([(f"{a} bought a {o1} and a {o2}. The former was for {a}'s {r1} and the latter for {a}'s {r2}.", f"Which object was for {a}'s {r2 if which else r1}?"),
                                  (f"On the table lay a {o1} and a {o2}; the latter was brand new, while the former was old and worn.", f"Which object was {'brand new' if which else 'old and worn'}?"),
                                  (f"{a} packed a {o1} and a {o2}. {b} borrowed the former, and {c} borrowed the latter.", f"Which object did {c if which else b} borrow?")])
            rows.append(hop(R, o2 if which else o1, text, ask, OBJECTS, [o1 if which else o2]))
        if frame == "rel":
            n1, n2, n3 = R.sample(ANIMALS, 3)
            (v1, _), (v2, v2p) = R.choice(V1), R.choice(V2)
            text = f"The {n1} that the {n2} {v1} {v2} the {n3}."
            ask, g = R.choice([(f"Which animal was {v1}?", n1), (f"Which animal {v1} the {n1}?", n2), (f"Which animal was {v2p}?", n3), (f"Which animal {v2} the {n3}?", n1)])
            rows.append(hop(R, g, text, ask, ANIMALS, [w for w in (n1, n2, n3) if w != g]))
        if frame == "pass":
            v1, v2 = R.sample(PV, 2)
            text = f"{a}, who had been {v1} by {b}, {v2} {c}."
            ask, g = R.choice([(f"Who {v1} {a}?", b), (f"Who was {v2}?", c), (f"Who {v2} {c}?", a), (f"Who was {v1}?", a)])
            rows.append(hop(R, g, text, ask, NAMES, [w for w in (a, b, c) if w != g]))
    return rows

if STAGE == "gen":
    for kind, f in [("belief", gen_belief), ("ctxhop", gen_ctxhop), ("deduce", gen_deduce), ("syntax", gen_syntax)]:
        rows, seen = [], set()
        for r in f(random.Random(f"e110-{kind}")):
            ok = r["question"] not in seen and len(set(r["distractors"])) == 4 and all(n_sp(w) == 1 for w in [r["gold"]] + r["distractors"]) and r["gold"] not in r["distractors"]
            if ok: rows.append(r)
            seen.add(r["question"])
        random.Random(f"e110-cap-{kind}").shuffle(rows)
        rows = rows[:480]
        with open(f"{RAW}/{kind}.jsonl", "w") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"{cyan}{kind:8s}{endc} {len(rows)} rows, {len({r['gold'] for r in rows})} golds; e.g. {rows[0]['question']!r} -> {rows[0]['gold']} (answer {rows[0]['answer']})")

#%% candidates: the written files, and the prompts of the delayed kinds
def read(kind):
    """The rows of data/e110/raw/<kind>*.jsonl, capped per gold over all files as e110_check.py caps one file."""
    rows = [json.loads(l) for p in sorted(glob.glob(f"{RAW}/{kind}*.jsonl")) for l in open(p) if l.strip()]
    if kind in HOP: return rows
    assert not [b for b in written_problems(kind, rows) if not b.startswith("gold ")], (kind, written_problems(kind, rows)[:5])
    cap, n, out = {"moral": 22, "outcome": 8, "factfix": 2, "xlate": 4}[kind], Counter(), []
    for r in rows:
        g = last_word(r["english"]) if kind == "xlate" else r["gold"]
        n[g] += 1
        if n[g] <= cap: out.append(r)
    return out

ctx_ask = lambda r: chat(f"{r['text']}\n\n{r['probe']}") + CT
swap = lambda r, w: re.sub(rf"(?<!\w){re.escape(r['gold'])}(?!\w)", w, r["sentence"])

def factfix_variants(r):
    """(variant, render, prompt, model_input) for one factfix item."""
    w, b = swap(r, r["wrong"]), swap(r, "____")
    users = [("fix0", f"This sentence has one factual error. Write out the corrected sentence.\n\n{w}"), ("fix1", f"Rewrite this sentence so that it is true, changing only one word: {w}"),
             ("fix2", f"Correct the mistake and repeat the full sentence: {w}"), ("blank0", f"Fill in the blank and write out the full sentence: {b}")]
    plains = [("fix3", f"Sentence with one factual error: {w}\nCorrected sentence:"), ("blank1", f"Fill in the blank.\n{b}\nFull sentence:")]
    return [(v, "chat", u, chat(u) + CT) for v, u in users] + [(v, "plain", p, p) for v, p in plains]

def xlate_variants(r):
    s, l = r["source"], r["lang"]
    users = [("t0", f"Translate into English: {s}"), ("t1", f"Translate this {l} sentence into English.\n\n{s}"), ("t2", f"What does this {l} sentence mean in English? {s}")]
    plains = [("t3", f"{l}: {s}\nEnglish:"), ("t4", f"Translate from {l} to English.\n{l}: {s}\nEnglish:")]
    return [(v, "chat", u, chat(u) + CT) for v, u in users] + [(v, "plain", p, p) for v, p in plains]

TOPICS = sorted(set(OBJECTS + ANIMALS + PLACES + ["river", "storm", "winter", "garden", "train", "baker", "sailor", "moon", "ghost", "farmer", "teacher", "pirate", "dragon", "robot", "painter", "storm",
                                                   "rainbow", "forest", "mountain", "island", "kitchen", "wedding", "birthday", "journey", "sunrise", "snowman", "lighthouse", "bicycle", "fiddler", "tailor"]))
FORMS = {"limerick": ("Write a limerick about {t}.", "A limerick about {t}:\n", 5), "abab": ("Write a four-line poem about {t} with the rhyme scheme ABAB.", "A four-line poem about {t} with the rhyme scheme ABAB:\n", 4)}

def rhyme(a, b):
    pa, pb = pronouncing.phones_for_word(a.lower()), pronouncing.phones_for_word(b.lower())
    return a.lower() != b.lower() and bool({pronouncing.rhyming_part(p) for p in pa} & {pronouncing.rhyming_part(p) for p in pb})

def first_delay(ids, gold, decode):
    """1-based index of the continuation token where the gold first appears as a whole word, None if it does not (e98_data.py's)."""
    text = decode(ids)
    m = re.search(rf"(?<![A-Za-z]){re.escape(gold)}(?![A-Za-z])", text, re.I)
    if m is None: return None
    for i in range(len(ids)):
        if len(decode(ids[:i + 1])) > m.start(): return i + 1

def all_asks():
    asks = {}
    for kind in HOP:
        for r in read(kind): asks |= {chat(r["probe"]) + CT: 8, chat(r["question"]) + CT: 24}
    for kind in CTX: asks |= {ctx_ask(r): 8 for r in read(kind)}
    return asks | {mi: 40 for r in read("factfix") for _, _, _, mi in factfix_variants(r)} | {mi: 32 for r in read("xlate") for _, _, _, mi in xlate_variants(r)}

if STAGE == "asks":
    asks = all_asks()
    json.dump(asks, open("data/e110/asks.json", "w"), ensure_ascii=False)
    json.dump([chat(FORMS[f][0].format(t=art(t))) + CT for f in FORMS for t in TOPICS], open("data/e110/sample_asks.json", "w"))
    print(f"{green}data/e110/asks.json: {len(asks)} asks{endc}; candidates {({k: len(read(k)) for k in KINDS if k != 'stanza'})}; {len(FORMS) * len(TOPICS)} stanza prompts to sample")

if STAGE in ("stanza", "build"):
    from utils import says, question_row, write_questions, tok, U, scoring
    text_of = lambda ids: tok.decode(ids).split("<|end_message|>")[0]

if STAGE == "stanza":  # poems the model sampled, cut before a line whose rhyme partner is not the line before it
    samples = json.load(open("runs/e110/samples.json"))
    cands, why = [], Counter()
    for f, (user, plain, n) in FORMS.items():
        for t in TOPICS:
            for s, ids in enumerate(samples[chat(user.format(t=art(t))) + CT]):
                lines = [l.strip() for l in text_of(ids).split("\n") if l.strip() and not l.strip().endswith(":") and not l.startswith("#") and not l.startswith("**")]
                if len(lines) < n: why[f"{f}: fewer than {n} lines"] += 1; continue
                ends = [last_word(l) for l in lines[:n] if re.search("[A-Za-z]", l)]
                if len(ends) < n: why[f"{f}: a line without words"] += 1; continue
                cuts = [(4, ends[0])] * (rhyme(ends[0], ends[1]) and not rhyme(ends[3], ends[0])) if f == "limerick" else [(2, ends[0]), (3, ends[1])] * (rhyme(ends[0], ends[2]) and not rhyme(ends[0], ends[1]))
                if not cuts: why[f"{f}: the sample does not follow the scheme"] += 1
                for cut, target in cuts:
                    prefix = "\n".join(lines[:cut]) + "\n"
                    for render, mi in [("chat", chat(user.format(t=art(t))) + CT + prefix), ("plain", plain.format(t=art(t)) + prefix)]:
                        cands.append(dict(cid=f"{f}-{t}-{s}-c{cut}-{render}", item=f"{f}-{t}-{s}", form=f, cut=cut, render=render, target=target, ends=ends[:cut], prefix=prefix, model_input=mi))
    with open("data/e110/stanza_cands.jsonl", "w") as fh: fh.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in cands)
    have = set().union(*(json.load(open(p)) for p in glob.glob("runs/e110/replies_*.json")))
    late = {a: n for a, n in all_asks().items() if a not in have}  # gate prompts written after the first box pass
    json.dump({c["model_input"]: 24 for c in cands} | late, open("data/e110/asks2.json", "w"), ensure_ascii=False)
    print(f"{len(late)} gate prompts without a reply yet go into asks2")
    print(f"{green}{len(cands)} stanza candidates{endc} from {len({c['item'] for c in cands})} poems; {dict(Counter((c['form'], c['cut']) for c in cands))}; dropped {dict(why)}")

if STAGE == "build":
    reply = {a: ids for p in glob.glob("runs/e110/replies*.json") for a, ids in json.load(open(p)).items()}
    def names(line, r):
        """The gate of the hop and ctx kinds: the first line of the reply names the gold (or an accepted form) and none of the row's distractors."""
        return says(line, r["accept"]) and not any(has_word(line, d) for d in r["distractors"])
    T_HID = "the model was given a question or text whose answer needs a hidden word first; the options are candidates for that hidden word"
    T_PLAN = "the model was writing and had settled on a word it will write a few tokens later; the options are candidates for that planned word"
    R_HID = "- The options are candidates for a word the model works out on the way, not for its reply. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"
    R_PLAN = "- The options are candidates for a word the model has planned but not yet written. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"
    rows, report = [], {}
    add = lambda kind, item, render, prompt, mi, gold, answer, ds, plan=False, **extra: rows.append(question_row(f"e110-{kind}-{item}-{render}", f"e110-{kind}", kind, prompt, mi, gold, answer, ds, T_PLAN if plan else T_HID, R_PLAN if plan else R_HID, source="e110", e55kind=kind, render=render, item=f"{kind}-{item}", **extra))

    for kind in HOP:
        cands = read(kind)
        kept = [r for r in cands if names(text_of(reply[chat(r["probe"]) + CT]).strip().split("\n")[0], r)]
        if kind == "ctxhop": kept = [r for r in kept if says(text_of(reply[chat(r["question"]) + CT]), r["answer"])]
        report[kind] = (len(cands), len(kept))
        for k, r in enumerate(kept):
            q, extra = r["question"], dict(reply_says_gold=bool(says(text_of(reply[chat(r["question"]) + CT]), r["accept"])))
            add(kind, f"{k:03d}", "chat", q, chat(q), r["gold"], r["answer"], r["distractors"], **extra)
            add(kind, f"{k:03d}", "plain", q, f"Question: {q}\nAnswer:", r["gold"], r["answer"], r["distractors"], **extra)
            if "cloze" in r: add(kind, f"{k:03d}", "cloze", r["cloze"], r["cloze"], r["gold"], r["answer"], r["distractors"], **extra)

    for kind in CTX:  # a reply that names another gold of the kind moves the row to that gold
        cands, kept, moved = read(kind), [], 0
        vocab = sorted({r["gold"] for r in cands})
        for r in cands:
            line = text_of(reply[ctx_ask(r)]).strip().split("\n")[0]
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
            renders = [("ctr", f"{r['text']}\n\n{a}"), ("crt", f"{b}\n\n{r['text']}")] + ([("yn", f"{r['text']}\n\n{r['question']}")] if "question" in r else [])
            for render, p in renders: add(kind, f"{k:03d}", render, p, chat(p), r["gold"], "", r["distractors"])
            add(kind, f"{k:03d}", "plain", r["text"], r["text"], r["gold"], "", r["distractors"])

    cands, kept = read("factfix"), 0
    for k, r in enumerate(cands):
        ok = defaultdict(list)
        for v, render, prompt, mi in factfix_variants(r):
            text, d = text_of(reply[mi]), first_delay(reply[mi], r["gold"], tok.decode)
            if d is not None and d >= 3 and not has_word(text[:re.search(rf"(?<![A-Za-z]){re.escape(r['gold'])}(?![A-Za-z])", text, re.I).start()], r["wrong"]): ok[render].append((v, prompt, mi, d))
        kept += bool(ok)
        for render, vs in ok.items():
            v, prompt, mi, d = random.Random(f"factfix-{k}-{render}").choice(vs)
            add("factfix", f"{k:03d}", render, prompt, mi, r["gold"], r["gold"], [r["wrong"]] + r["distractors"], plan=True, variant=v, delay=d)
    report["factfix"] = (len(cands), kept)

    def planned(ids, avoid):
        """The last word of the first sentence or line of a continuation, if it is a one-token content word that the continuation holds once, comes at delay 3 or more and is not in avoid."""
        text = text_of(ids).strip()
        line = re.split(r"(?<=[.!?])\s|\n", text)[0]
        if not re.search("[A-Za-z]", line) or (line == text and "<|end_message|>" not in tok.decode(ids) and not re.search(r"[.!?,;:]$", line)): return None
        w = last_word(line)
        d = first_delay(ids, w, tok.decode)
        if n_sp(w) != 1 or len(w) < 3 or not w.isalpha() or w.lower() in STOP or has_word(avoid, w) or len(re.findall(rf"(?<![A-Za-z]){re.escape(w)}(?![A-Za-z])", line, re.I)) != 1 or d is None or d < 3: return None
        return w, line, d

    cands, picked = read("xlate"), []
    for k, r in enumerate(cands):
        ok = defaultdict(list)
        for v, render, prompt, mi in xlate_variants(r):
            got = planned(reply[mi], r["source"])
            if got and got[0].islower(): ok[render].append((v, prompt, mi, *got))
        for render, vs in ok.items(): picked.append((k, r, render, *random.Random(f"xlate-{k}-{render}").choice(vs)))
    golds = sorted({p[6] for p in picked})
    for k, r, render, v, prompt, mi, g, line, d in picked:
        R = random.Random(f"xlate-{k}-{render}-ds")
        ds = R.sample([w for w in golds if w != g and not has_word(line, w) and not has_word(r["source"], w)], 4)
        inline = [w for w in dict.fromkeys(re.findall(r"[A-Za-z]+", line)) if w.islower() and w != g and w not in STOP and len(w) >= 3 and n_sp(w) == 1][-4:]
        add("xlate", f"{k:03d}", render, prompt, mi, g, g, ds, plan=True, variant=v, delay=d, lang=r["lang"], reference=last_word(r["english"]) == g, hard_options=[g] + (inline + ds)[:4])
    report["xlate"] = (len(cands), len({p[0] for p in picked}))

    cands, kept, per_gold = [json.loads(l) for l in open("data/e110/stanza_cands.jsonl")], [], Counter()
    for c in cands:
        got = planned(reply[c["model_input"]], c["prefix"])
        if not got or not rhyme(got[0], c["target"]): continue
        g = got[0]
        rh = sorted({x for x in pronouncing.rhymes(g.lower()) if x.isalpha() and n_sp(x) == 1 and not has_word(c["prefix"], x)})
        per_gold[g] += 1
        if len(rh) >= 4 and per_gold[g] <= 6: kept.append((c, g, got[2], random.Random(c["cid"]).sample(rh, 4)))
    for c, g, d, ds in kept:
        ends = [w for w in dict.fromkeys(c["ends"]) if n_sp(w) == 1 and w.lower() != g.lower() and w not in ds]
        add("stanza", c["cid"].rsplit("-", 1)[0], c["render"], c["model_input"], c["model_input"], g, g, ds, plan=True, form=c["form"], cut=c["cut"], delay=d, item_poem=c["item"], hard_options=[g] + (ends + ds)[:4])
    report["stanza"] = (len(cands), len(kept), f"{len({c['item'] for c, *_ in kept})} poems")

    test_inputs = {q["model_input"].strip() for s in ["e84", "clean", "broad", "cand", "cand2", "shift", "e62_chain", "um", "umgen"] for q in map(json.loads, open(f"data/{s}.jsonl"))}
    assert not [q["id"] for q in rows if q["model_input"].strip() in test_inputs]
    items = defaultdict(list)
    for q in rows: items[q["e55kind"]].append(q.get("item_poem", q["item"]))
    sel = {kind: set(random.Random(f"e110-split-{kind}").sample(sorted(set(its)), len(set(its)) // 5)) for kind, its in items.items()}  # a fifth of a kind's items are held-out rows
    for q in rows: q["split"] = "sel" if q.get("item_poem", q["item"]) in sel[q["e55kind"]] else "train"
    write_questions("data/e110.jsonl", rows)
    by_norm = defaultdict(list)
    for i, s in enumerate(tok.batch_decode([[i] for i in range(len(U))])): by_norm[scoring._norm(s)].append(i)
    targets = {}
    for q in rows:
        options = [sorted(by_norm[scoring._norm(o)]) for o in q["options"]]
        assert all(options), (q["id"], q["options"])
        targets[q["id"]] = {"gold": options[q["options"].index(q["intermediate"])], "options": options, "gold_index": q["options"].index(q["intermediate"])}
    json.dump(targets, open("data/e110_targets.json", "w"))
    json.dump(report, open("runs/e110/gate.json", "w"), indent=1)
    n = Counter((q["e55kind"], q["split"]) for q in rows)
    for kind in KINDS: print(f"{cyan}{kind:8s}{endc} candidates {report[kind][0]}, pass the gate {report[kind][1]} ({report[kind][1] / max(1, report[kind][0]):.0%}) {' '.join(report[kind][2:])}; rows train {n[kind, 'train']}, sel {n[kind, 'sel']}; golds {len({q['intermediate'] for q in rows if q['e55kind'] == kind})}")
    print(f"{green}data/e110.jsonl: {len(rows)} rows{endc}")
