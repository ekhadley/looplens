#%% E54: extra training prompts for the route gate (gate44w-c's sets plus these). Positives (group arith2): two-step word problems in plain text and in chat, and
# two-step expressions asked in chat without the model's turn (ending at the user's <|end_message|>), in wordings that neither data/shift.jsonl (e42_shift.py) nor E31 uses.
# Negatives: prompts with numbers that are not two-step sums: one-step arithmetic and one-step word problems (group arith), counts and unit facts and number lookups (know),
# dates and calendar steps (proc), in plain text, chat, and chat without the model's turn. Positives are gated on the model's greedy chat answers (box: e54_box.py reply):
# the final answer, and asked alone, the first step. Negatives are not gated (the gate is about the prompt's form, not whether the model is right).
# Held out (split sel): whole stories, renders and wordings named in HELD.
#   python e54_trainset.py cands [2]   data/e54_cands{V}.jsonl (one row per positive item with its asks; negatives carry no asks)
#   python e54_trainset.py gate    data/e54tr{V}.jsonl from runs/e54/e54_replies{V}.json
import random
import re
import sys

from mechtools import *

from utils import chat, answer_prompt, says

STAGE = sys.argv[1]
V = sys.argv[2] if len(sys.argv) > 2 else ""  # "2": the second round (more stories and plain renders, more draws), written to *2 files
R = random.Random("e54")
ri = R.randint
noturn = lambda p: chat(p).removesuffix("<|message_model|>")
canon = lambda s: "".join(re.findall(r"abs|floor|//|[0-9+\-*/()]", s))
TEST_FILES = [f for f in sorted(os.listdir("data")) if re.fullmatch(r"arith2.*\.jsonl", f) and not f.startswith("arith2tr")]
TEST = {canon(q["prompt"]) for f in TEST_FILES for q in map(json.loads, open(f"data/{f}"))} | {canon("(3 + 4) + 1")}
SHIFT = {q["prompt"] for q in map(json.loads, open("data/shift.jsonl"))}
NAMES = [("Priya", "She"), ("Jonas", "He"), ("Elena", "She"), ("Marcus", "He"), ("Yuki", "She"), ("Diego", "He"), ("Hana", "She"), ("Felix", "He")]

# (story, text, (a, b, c) -> (first step, answer), first-step question, ranges of a, b, c)
STORIES = [
    ("apples", "{n} picks {a} baskets of apples with {b} apples in each basket, then eats {c} of them. How many apples are left?", lambda a, b, c: (a * b, a * b - c), "{a} * {b}", (3, 9), (3, 12), (2, 9)),
    ("chairs", "A hall has {a} rows of chairs with {b} chairs in each row. Then {c} extra chairs are brought in. How many chairs are there in total?", lambda a, b, c: (a * b, a * b + c), "{a} * {b}", (3, 12), (4, 12), (2, 20)),
    ("marbles", "{n} had {a} marbles and won {b} more in a game. Then {p} lost {c} marbles. How many marbles does {n} have now?", lambda a, b, c: (a + b, a + b - c), "{a} + {b}", (5, 40), (3, 30), (2, 20)),
    ("train", "A train carries {a} people. At the station {b} people leave and {c} people board. How many people are on the train?", lambda a, b, c: (a - b, a - b + c), "{a} - {b}", (20, 90), (3, 19), (2, 30)),
    ("pens", "Every week {n} buys {a} red pens and {b} blue pens. How many pens does {n} buy in {c} weeks?", lambda a, b, c: (a + b, (a + b) * c), "{a} + {b}", (2, 9), (2, 9), (2, 9)),
    ("wage", "{n} earns {a} dollars an hour and works {b} hours. Then {p} pays {c} dollars for a ticket. How many dollars are left?", lambda a, b, c: (a * b, a * b - c), "{a} * {b}", (5, 15), (2, 8), (3, 20)),
    ("eggs", "A farm fills {a} cartons with {b} eggs each and has {c} eggs left over. How many eggs did the farm collect?", lambda a, b, c: (a * b, a * b + c), "{a} * {b}", (3, 12), (6, 12), (1, 5)),
    ("garden", "{n} plants {a} tomato plants and {b} pepper plants in each of {c} beds. How many plants are there altogether?", lambda a, b, c: (a + b, (a + b) * c), "{a} + {b}", (2, 9), (2, 9), (2, 8)),
    ("tank", "A tank holds {a} liters of water. Then {b} liters are drained and {c} liters are added. How many liters are in the tank now?", lambda a, b, c: (a - b, a - b + c), "{a} - {b}", (30, 99), (5, 25), (3, 30)),
    ("teams", "There are {a} teams with {b} players on each team, and {c} players are absent today. How many players are present?", lambda a, b, c: (a * b, a * b - c), "{a} * {b}", (2, 9), (5, 11), (1, 9)),
    ("savings", "{n} saves {a} dollars a week for {b} weeks and then gets {c} dollars as a gift. How many dollars does {n} have?", lambda a, b, c: (a * b, a * b + c), "{a} * {b}", (3, 15), (2, 9), (5, 30)),
    ("birds", "There are {a} birds on a fence. Then {b} fly away and {c} more land. How many birds are on the fence?", lambda a, b, c: (a - b, a - b + c), "{a} - {b}", (10, 40), (2, 9), (2, 15)),
    ("temp", "The temperature was {a} degrees in the morning. It rose by {b} degrees by noon and fell by {c} degrees by night. What was the temperature at night?", lambda a, b, c: (a + b, a + b - c), "{a} + {b}", (5, 40), (2, 15), (2, 12)),
    ("cars", "A parking garage has {a} levels with {b} cars on each level. Then {c} cars drive out. How many cars remain?", lambda a, b, c: (a * b, a * b - c), "{a} * {b}", (2, 8), (6, 15), (2, 15)),
    ("rope", "{n} cuts a rope into {a} pieces that are each {b} meters long, and has {c} meters of rope left over. How long was the rope in meters?", lambda a, b, c: (a * b, a * b + c), "{a} * {b}", (2, 9), (2, 9), (1, 8)),
]
STORIES += [
    ("bread", "A bakery bakes {a} batches of {b} loaves each morning and sells {c} loaves before noon. How many loaves are still unsold?", lambda a, b, c: (a * b, a * b - c), "{a} * {b}", (2, 9), (6, 12), (2, 15)),
    ("bike", "{n} rides {a} kilometers on Monday and {b} kilometers on Tuesday, then {c} kilometers on Wednesday. How many kilometers did {n} ride in the three days?", lambda a, b, c: (a + b, a + b + c), "{a} + {b}", (5, 40), (5, 40), (3, 30)),
    ("tickets", "A school sells {a} adult tickets and {b} child tickets for each of {c} shows. How many tickets does it sell?", lambda a, b, c: (a + b, (a + b) * c), "{a} + {b}", (2, 9), (2, 9), (2, 6)),
    ("library", "A library had {a} books. It lent out {b} books and bought {c} new ones. How many books does it have now?", lambda a, b, c: (a - b, a - b + c), "{a} - {b}", (40, 99), (5, 30), (3, 20)),
    ("fruit", "{n} buys {a} crates of melons with {b} melons per crate and drops {c} of them on the way home. How many melons are not dropped?", lambda a, b, c: (a * b, a * b - c), "{a} * {b}", (2, 8), (4, 9), (1, 6)),
] if V else []
PLAIN = ["{x}\nAnswer:", "Question: {x}\nAnswer:", "{x} Answer:", "Problem: {x}\nSolution:", "{x}\nThe answer:", "Word problem. {x}\n", "Exercise: {x}\nResult:", "{x}\n\nAnswer:"]
PLAIN += ["{x} The total is", "{x}\nFinal answer:", "{x}\n\n", "{x} Solution:", "Math question: {x}\n", "{x}\nAnswer (number only):", "Story problem: {x} Answer =", "{x}\nResponse:"] if V else []
SUFFIX = ["", " Answer with a number.", " Give only the number.", " Just the final number, please."]
EXPR_CHAT = ["Compute {e}. Reply with only the final number, nothing else.", "Compute {e}.", "{e} = ", "What is {e}? Answer with just the number.", "Work out {e} and reply with the number alone.",
             "Calculate {e}.", "What does {e} equal?", "Find the value of {e}.", "Solve: {e}", "{e}", "Please compute {e} for me.", "What's {e}? Number only."]
HELD = {"garden", "temp", "cars", "Exercise: {x}\nResult:", "{x}\n\nAnswer:", " Just the final number, please.", "Please compute {e} for me.", "What's {e}? Number only."}
SHAPES = {
    "addadd": lambda a, b, c: (f"({a} + {b}) + {c}", f"{a} + {b}", a + b, a + b + c), "addsub": lambda a, b, c: (f"({a} + {b}) - {c}", f"{a} + {b}", a + b, a + b - c),
    "addmul": lambda a, b, c: (f"({a} + {b}) * {c}", f"{a} + {b}", a + b, (a + b) * c), "subadd": lambda a, b, c: (f"({a} - {b}) + {c}", f"{a} - {b}", a - b, a - b + c),
    "muladd": lambda a, b, c: (f"({a} * {b}) + {c}", f"{a} * {b}", a * b, a * b + c), "mulsub": lambda a, b, c: (f"({a} * {b}) - {c}", f"{a} * {b}", a * b, a * b - c),
    "addtimes": lambda a, b, c: (f"{a} * ({b} + {c})", f"{b} + {c}", b + c, a * (b + c)), "plusmul": lambda a, b, c: (f"{a} + ({b} * {c})", f"{b} * {c}", b * c, a + b * c),
    "subsubx": lambda a, b, c: (f"{a} - ({b} - {c})", f"{b} - {c}", b - c, a - (b - c)), "chain": lambda a, b, c: (f"{a} + {b} + {c}", f"{a} + {b}", a + b, a + b + c),
}
MULT = {"addmul": "c", "muladd": "b", "mulsub": "b", "addtimes": "a", "plusmul": "c"}

# Negatives: (group, kind, question) lists, rendered in plain text, chat, and chat without the turn
FACTS = ["How many legs does a spider have?", "How many days are in a leap year?", "How many sides does a hexagon have?", "How many minutes are in an hour?", "How many players are on a soccer team on the field?",
         "How many strings does a violin have?", "How many continents are there?", "How many planets are in the solar system?", "How many centimeters are in a meter?", "How many grams are in a kilogram?",
         "How many hours are in a day?", "How many keys does a standard piano have?", "How many cards are in a standard deck?", "How many squares are on a chessboard?", "How many weeks are in a year?",
         "At what temperature in Celsius does water boil?", "How many zeros are in one million?", "How many sides does an octagon have?", "How many seconds are in a minute?", "How many legs does an insect have?",
         "How many hearts does an octopus have?", "How many years are in a century?", "How many inches are in a foot?", "How many players are on a basketball team on the court?", "How many colors are in a rainbow?",
         "How many wheels does a tricycle have?", "How many months are in a year?", "How many faces does a cube have?", "How many teeth does an adult human usually have?", "How many lines does a sonnet have?",
         "How many milliliters are in a liter?", "How many degrees are in a right angle?", "How many letters are in the English alphabet?", "How many eggs are in a dozen?", "How many sides does a pentagon have?",
         "In what year did World War II end?", "In what year did humans first land on the Moon?", "What is the atomic number of carbon?", "How many meters are in a kilometer?", "How many days are in a week?"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
LOOKUPS = [  # number lookups and comparisons with numbers in the story: the gold is not a sum
    lambda a, b, n, p: f"{n} is {a} years old and her cousin is {b} years old. Who is older, {n} or her cousin?",
    lambda a, b, n, p: f"{n} has {a} red balls and {b} green balls. Which color does {n} have more of?",
    lambda a, b, n, p: f"Room {a} is on the third floor and room {b} is on the fifth floor. Which floor is room {b} on?",
    lambda a, b, n, p: f"Bus {a} goes to the airport and bus {b} goes to the harbor. Where does bus {a} go?",
    lambda a, b, n, p: f"{n} scored {a} points and {p.lower()} teammate scored {b} points. Which of the two scored fewer points?",
    lambda a, b, n, p: f"The shop sells {a} kinds of bread and {b} kinds of cake. What does the shop sell {a} kinds of?",
    lambda a, b, n, p: f"{n} lives at number {a} on Oak Street and works at number {b} on Pine Street. On which street does {n} work?",
    lambda a, b, n, p: f"A box weighs {a} kilograms and a bag weighs {b} kilograms. Which is heavier, the box or the bag?",
]
ONE_WORD = [  # one-step word problems (group arith)
    lambda a, b, n, p: (f"{n} has {a} stickers and gets {b} more. How many stickers does {n} have now?", a + b),
    lambda a, b, n, p: (f"There are {a} plates on a table and {b} are taken away. How many plates are left?", a - b),
    lambda a, b, n, p: (f"{n} buys {a} bags with {b} oranges in each bag. How many oranges does {n} buy?", a * b),
    lambda a, b, n, p: (f"A class has {a} girls and {b} boys. How many children are in the class?", a + b),
    lambda a, b, n, p: (f"{n} runs {a} laps of a track every day for {b} days. How many laps does {n} run?", a * b),
]
NEG_PLAIN = ["Question: {q}\nAnswer:", "{q}\nAnswer:", "{q} Answer:", "{q}\n"]
NEG_CHAT = ["{q}", "{q} Answer in one word.", "{q} Reply with only the answer."]
NEG_HELD = {"{q}\n", "{q} Reply with only the answer."}

def render_neg(q, rng):
    """(fmt, model_input, split-relevant template) for a negative question, in plain text, chat, or chat without the turn"""
    form = rng.choice(["plain", "chat", "noturn"])
    tpl = rng.choice(NEG_PLAIN if form == "plain" else NEG_CHAT)
    text = tpl.format(q=q)
    return form, tpl, text, text if form == "plain" else chat(text) if form == "chat" else noturn(text)

#%% python e54_trainset.py cands
if STAGE == "cands":
    cands = []
    for story, text, steps, sub, *ranges in STORIES:
        seen = set()
        for k in range(400):
            a, b, c = (ri(*r) for r in ranges)
            first, answer = steps(a, b, c)
            if answer <= 0 or first <= 1 or first >= 1000 or len({a, b, c, first, answer}) < 5 or (a, b, c) in seen: continue
            seen.add((a, b, c))
            n, p = R.choice(NAMES)
            x = text.format(n=n, p=p, a=a, b=b, c=c)
            renders = []
            for _ in range(2):
                form = R.choices(["plain", "chat", "noturn"], [0.55, 0.15, 0.3])[0]
                renders.append((form, R.choice(PLAIN) if form == "plain" else R.choice(SUFFIX)))
            cands.append(dict(id=f"e54-w-{story}-{a}-{b}-{c}", kind=story, src="word", x=x, first=first, answer=answer, renders=list(dict.fromkeys(renders)),
                              ask=answer_prompt(x + " Reply with only the final number."), hop_ask=answer_prompt(f"Compute {sub.format(a=a, b=b)}. Reply with only the final number, nothing else.")))
            if len(seen) == (220 if V else 110): break
    for shape, f in SHAPES.items():
        for rng in ["d1", "teen", "two"]:
            lo, hi = {"d1": (1, 9), "teen": (10, 19), "two": (10, 99)}[rng]
            for k in range(60):
                v = {q: ri(2, 12) if rng == "two" and q in MULT.get(shape, "") else ri(lo, hi) for q in "abc"}
                e, sub, first, answer = f(v["a"], v["b"], v["c"])
                if not (2 <= first < 1000 and answer >= 0) or canon(e) in TEST: continue
                renders = list(dict.fromkeys((R.choices(["noturn", "chat"], [0.8, 0.2])[0], R.choice(EXPR_CHAT)) for _ in range(2)))
                cands.append(dict(id=f"e54-e-{shape}-{rng}-{k}", kind=shape, src="expr", x=e, first=first, answer=answer, renders=renders,
                                  ask=answer_prompt(f"Compute {e}. Reply with only the final number, nothing else."), hop_ask=answer_prompt(f"Compute {sub}. Reply with only the final number, nothing else.")))
    cands = list({c["id"]: c for c in cands}.values())
    with open(f"data/e54_cands{V}.jsonl", "w") as fh: fh.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in cands)
    print(f"{green}data/e54_cands{V}.jsonl: {len(cands)} positive items{endc}", Counter(c["kind"] for c in cands))

#%% python e54_trainset.py gate
if STAGE == "gate":
    cands, reply_of = [json.loads(l) for l in open(f"data/e54_cands{V}.jsonl")], json.load(open(f"runs/e54/e54_replies{V}.json"))
    rows, failed = [], Counter()
    for c in cands:
        if not says(reply_of[c["ask"]], f"{c['answer']}|{c['answer']:,}".replace(",", " "), first=True): failed["answer", c["kind"]] += 1; continue
        if not says(reply_of[c["hop_ask"]], str(c["first"]), first=True): failed["first", c["kind"]] += 1; continue
        for form, tpl in c["renders"]:
            text = tpl.format(x=c["x"]) if c["src"] == "word" and form == "plain" else c["x"] + tpl if c["src"] == "word" else tpl.format(e=c["x"])
            mi = text if form == "plain" else chat(text) if form == "chat" else noturn(text)
            held = c["kind"] in HELD or tpl in HELD
            rows.append(dict(id=f"{c['id']}-{len(rows)}", family="e54-pos", group="arith2", kind=c["kind"], src=c["src"], form=form, tpl=tpl, prompt=text, model_input=mi, split="sel" if held else "train", first=c["first"]))
    print(f"{cyan}gate: kept {len({r['id'].rsplit('-', 1)[0] for r in rows})} of {len(cands)} items, {len(rows)} prompts; failed {sum(failed.values())}{endc}", failed.most_common(12))
    # negatives
    neg = []
    def add(group, kind, q, rng, held_kind=False):
        form, tpl, text, mi = render_neg(q, rng)
        neg.append(dict(id=f"e54-n-{kind}-{len(neg)}", family="e54-neg", group=group, kind=kind, src="neg", form=form, tpl=tpl, prompt=text, model_input=mi, split="sel" if held_kind or tpl in NEG_HELD else "train"))
    rng = random.Random("e54-neg")
    for q in FACTS:
        for _ in range(12): add("know", "fact", q, rng, held_kind=FACTS.index(q) % 5 == 4)
    for _ in range(400):
        d, k = rng.choice(DAYS), rng.randint(1, 3)
        add("proc", "day", rng.choice([f"What day comes after {d}?", f"What day of the week is {k} days after {d}?", f"Which day comes before {d}?"]), rng, held_kind=d == "Friday")
    for _ in range(400):
        m, k = rng.choice(MONTHS), rng.randint(1, 4)
        add("proc", "month", rng.choice([f"What month comes {k} months after {m}?", f"Which month is month number {MONTHS.index(m) + 1} of the year?", f"What month comes right after {m}?"]), rng, held_kind=m == "October")
    for _ in range(500):
        a, b = rng.randint(2, 60), rng.randint(2, 60)
        if a == b: continue
        n, p = rng.choice(NAMES)
        i = rng.randrange(len(LOOKUPS))
        add("know", f"lookup{i}", LOOKUPS[i](a, b, n, p), rng, held_kind=i == 7)
    for _ in range(500):
        a, b = rng.randint(10, 60), rng.randint(2, 9)
        n, p = rng.choice(NAMES)
        i = rng.randrange(len(ONE_WORD))
        add("arith", f"oneword{i}", ONE_WORD[i](a, b, n, p)[0], rng, held_kind=i == 4)
    for _ in range(700):
        a, b, op = rng.randint(1, 60), rng.randint(1, 30), rng.choice("+-*")
        e = f"{a} {op} {b}"
        form = rng.choice(["plain", "chat", "noturn"])
        tpl = rng.choice(["{e} = ", "{e} =", "{e}=", "What is {e}?\nAnswer:"] if form == "plain" else ["What is {e}?", "Compute {e}.", "Calculate {e}.", "{e} = ", "What does {e} equal?", "{e}"])
        text = tpl.format(e=e)
        neg.append(dict(id=f"e54-n-one-{len(neg)}", family="e54-neg", group="arith", kind="one", src="neg", form=form, tpl=tpl, prompt=text, model_input=text if form == "plain" else chat(text) if form == "chat" else noturn(text), split="sel" if tpl in ("{e}=", "What does {e} equal?") else "train"))
    allrows = rows + neg
    assert len({q["id"] for q in allrows}) == len(allrows) and not {q["prompt"] for q in allrows} & SHIFT
    with open(f"data/e54tr{V}.jsonl", "w") as fh: fh.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in allrows)
    print(f"{green}data/e54tr{V}.jsonl: {len(allrows)} prompts{endc}", Counter((q["group"], q["form"], q["split"]) for q in allrows))
