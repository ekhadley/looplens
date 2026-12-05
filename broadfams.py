#%% E12: a broad readout set. One-step questions in the practice set's chat format, over kinds that the practice set and the local test set do not have,
# plus arithmetic in wordings other than the local set's "What is a + b? Answer in one word.". Each question is gated on the model's own answer, as in testset.py.
# It tests whether hidden dataset B (practice-style, 90 questions) holds kinds beyond the practice set's six, where a lens trained on those six would not carry over.
import random
import re

from mechtools import *

from utils import chat, answer_prompt, gen_cached, says, question_row, write_questions, harvest_questions, PRACTICE_RULES

# kind: (template, {subject: answer}, task line). An answer may list accepted forms as "a|b"; the first is the gold option.
KINDS = {
    "capital": ("What is the capital city of {}? Answer in one word.", {"France": "Paris", "Japan": "Tokyo", "Italy": "Rome", "Egypt": "Cairo", "Kenya": "Nairobi", "Peru": "Lima", "Russia": "Moscow", "Spain": "Madrid", "Greece": "Athens", "Germany": "Berlin", "Canada": "Ottawa", "Australia": "Canberra", "Norway": "Oslo", "Thailand": "Bangkok", "Iran": "Tehran", "Cuba": "Havana", "Portugal": "Lisbon", "Austria": "Vienna", "Poland": "Warsaw", "Ireland": "Dublin"},
        "the model was asked for the capital city of a country, to answer with a single word"),
    "language": ("What language is mainly spoken in {}? Answer in one word.", {"Brazil": "Portuguese", "Mexico": "Spanish", "Germany": "German", "Japan": "Japanese", "Egypt": "Arabic", "Iran": "Persian|Farsi", "the Netherlands": "Dutch", "Greece": "Greek", "Turkey": "Turkish", "Poland": "Polish", "Sweden": "Swedish", "Thailand": "Thai", "Vietnam": "Vietnamese", "Hungary": "Hungarian", "Finland": "Finnish", "Israel": "Hebrew", "Italy": "Italian", "Russia": "Russian"},
        "the model was asked which language is mainly spoken in a country, to answer with a single word"),
    "currency": ("What is the name of the currency used in {}? Answer in one word.", {"Japan": "yen", "India": "rupee", "Russia": "ruble|rouble", "Mexico": "peso", "China": "yuan|renminbi", "South Korea": "won", "Germany": "euro", "Switzerland": "franc", "Thailand": "baht", "Turkey": "lira", "Brazil": "real", "Israel": "shekel", "Vietnam": "dong", "South Africa": "rand", "the United Kingdom": "pound", "Poland": "zloty|złoty"},
        "the model was asked for the name of the currency of a country, to answer with a single word"),
    "element": ("Which chemical element has the symbol {}? Answer in one word.", {"Fe": "iron", "Au": "gold", "Ag": "silver", "Na": "sodium", "K": "potassium", "Pb": "lead", "Cu": "copper", "Hg": "mercury", "Sn": "tin", "He": "helium", "Ca": "calcium", "Zn": "zinc", "Ne": "neon", "Cl": "chlorine", "Mg": "magnesium", "W": "tungsten"},
        "the model was asked which chemical element has a given symbol, to answer with a single word"),
    "author": ("Who wrote {}? Answer with the author's surname only.", {"Moby-Dick": "Melville", "Nineteen Eighty-Four": "Orwell", "Hamlet": "Shakespeare", "War and Peace": "Tolstoy", "Pride and Prejudice": "Austen", "Don Quixote": "Cervantes", "Ulysses": "Joyce", "Frankenstein": "Shelley", "Dracula": "Stoker", "Lolita": "Nabokov", "The Trial": "Kafka", "Faust": "Goethe", "Candide": "Voltaire", "Great Expectations": "Dickens", "The Divine Comedy": "Dante", "Crime and Punishment": "Dostoevsky|Dostoyevsky"},
        "the model was asked who wrote a famous book, to answer with the author's surname"),
    "company": ("In which country is the company {} headquartered? Answer in one word.", {"Toyota": "Japan", "Nokia": "Finland", "IKEA": "Sweden", "Siemens": "Germany", "Nestlé": "Switzerland", "Ferrari": "Italy", "Renault": "France", "Lego": "Denmark", "Philips": "Netherlands", "Tata": "India", "Huawei": "China", "Embraer": "Brazil", "Sony": "Japan", "Volkswagen": "Germany", "Heineken": "Netherlands", "Rolex": "Switzerland"},
        "the model was asked in which country a company is headquartered, to answer with a single word"),
    "opposite": ("What is the opposite of the word \"{}\"? Answer in one word.", {"hot": "cold", "up": "down", "early": "late", "heavy": "light", "rich": "poor", "open": "closed|shut", "win": "lose", "inside": "outside", "ancient": "modern", "buy": "sell", "wet": "dry", "victory": "defeat", "loud": "quiet|soft", "empty": "full", "friend": "enemy|foe", "north": "south"},
        "the model was asked for the opposite of a word, to answer with a single word"),
    "past": ("What is the past tense of the verb \"{}\"? Answer in one word.", {"go": "went", "eat": "ate", "run": "ran", "see": "saw", "take": "took", "write": "wrote", "swim": "swam", "fly": "flew", "think": "thought", "buy": "bought", "sing": "sang", "drink": "drank", "give": "gave", "speak": "spoke", "break": "broke", "choose": "chose"},
        "the model was asked for the past tense of an English verb, to answer with a single word"),
    "plural": ("What is the plural of the word \"{}\"? Answer in one word.", {"mouse": "mice", "child": "children", "goose": "geese", "foot": "feet", "tooth": "teeth", "man": "men", "ox": "oxen", "person": "people", "cactus": "cacti", "wolf": "wolves", "knife": "knives", "leaf": "leaves", "woman": "women", "fungus": "fungi", "crisis": "crises", "louse": "lice"},
        "the model was asked for the plural of an English noun, to answer with a single word"),
    "sides": ("How many sides does a {} have? Answer with a number.", {"triangle": "3|three", "square": "4|four", "pentagon": "5|five", "hexagon": "6|six", "heptagon": "7|seven", "octagon": "8|eight", "nonagon": "9|nine", "decagon": "10|ten", "dodecagon": "12|twelve", "rectangle": "4|four", "rhombus": "4|four", "trapezoid": "4|four"},
        "the model was asked how many sides a shape has, to answer with a number"),
    "legs": ("How many legs does a {} have? Answer with a number.", {"spider": "8|eight", "ant": "6|six", "dog": "4|four", "chicken": "2|two", "beetle": "6|six", "horse": "4|four", "scorpion": "8|eight", "crab": "10|ten", "ostrich": "2|two", "butterfly": "6|six", "tick": "8|eight", "lobster": "10|ten", "kangaroo": "2|two", "cat": "4|four"},
        "the model was asked how many legs an animal has, to answer with a number"),
    "color": ("What color is a ripe {}? Answer in one word.", {"banana": "yellow", "lime": "green", "tomato": "red", "eggplant": "purple", "carrot": "orange", "blueberry": "blue", "lemon": "yellow", "cherry": "red", "plum": "purple", "avocado": "green", "pumpkin": "orange", "strawberry": "red", "blackberry": "black", "coconut": "brown"},
        "the model was asked what color a ripe fruit or vegetable is, to answer with a single word"),
    "young": ("What is a baby {} called? Answer in one word.", {"cat": "kitten", "dog": "puppy", "cow": "calf", "horse": "foal", "sheep": "lamb", "goat": "kid", "deer": "fawn", "kangaroo": "joey", "swan": "cygnet", "frog": "tadpole", "bear": "cub", "goose": "gosling", "owl": "owlet", "pig": "piglet", "duck": "duckling", "eagle": "eaglet"},
        "the model was asked what the young of an animal is called, to answer with a single word"),
    "team": ("What sport do the {} play? Answer in one word.", {"New York Yankees": "baseball", "Los Angeles Lakers": "basketball", "Toronto Maple Leafs": "hockey", "Boston Red Sox": "baseball", "Chicago Bulls": "basketball", "Montreal Canadiens": "hockey", "All Blacks": "rugby", "Green Bay Packers": "football", "Dallas Cowboys": "football", "Golden State Warriors": "basketball", "Detroit Red Wings": "hockey", "Chicago Cubs": "baseball", "Harlem Globetrotters": "basketball", "Springboks": "rugby"},
        "the model was asked which sport a famous team plays, to answer with a single word"),
    "planet": ("Which planet is {} from the Sun? Answer in one word.", {"first": "Mercury", "second": "Venus", "third": "Earth", "fourth": "Mars", "fifth": "Jupiter", "sixth": "Saturn", "seventh": "Uranus", "eighth": "Neptune"},
        "the model was asked which planet is at a given place from the Sun, to answer with a single word"),
    "monthbefore": ("What is the month before {}? Answer in one word.", {m: p for p, m in zip(["December", "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November"], ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"])},
        "the model was asked for the month before a given month, to answer with a single word"),
    "letter": ("Which letter of the English alphabet comes right after {}? Answer with the letter only.", {c: chr(ord(c) + 1) for c in "BDFHKMPRTW"},
        "the model was asked which letter comes after a given letter in the alphabet, to answer with the letter"),
}
POOLS = {"sides": [str(n) for n in range(3, 13)], "legs": ["2", "4", "6", "8", "10", "0", "12", "100"], "letter": [chr(c) for c in range(ord("A"), ord("Z") + 1)]}

# arithmetic in other wordings than the local set's, on operands of its range
ARITH = {
    "arith-compute": "Compute {a} {op} {b}. Reply with only the number.",
    "arith-words": "What is {a} {opw} {b}? Give just the number.",
    "arith-story": "Sam has {a} apples and {verb} {b}. How many apples does Sam have now? Answer with a number.",
}
OPS = [("+", "plus", "gets", lambda a, b: a + b), ("-", "minus", "gives away", lambda a, b: a - b)]

cands = []
for kind, (template, table, task) in KINDS.items():
    golds = [v.split("|")[0] for v in table.values()]
    for subject, accept in table.items():
        prompt = template.format(subject)
        gold = accept.split("|")[0]
        pool = [p for p in dict.fromkeys(POOLS.get(kind, golds)) if p.lower() not in {x.lower() for x in accept.split("|")} and p.lower() != subject.lower()]
        cands.append(dict(id=f"{kind}-{re.sub(r'[^a-z0-9]+', '-', subject.lower()).strip('-')}", kind=kind, prompt=prompt, accept=accept, gold=gold, pool=pool, task=task))
rng = random.Random("broad-arith")
for kind, template in ARITH.items():
    for _ in range(14):
        op, opw, verb, f = rng.choice(OPS)
        a, b = rng.randint(4, 15), rng.randint(1, 9)
        if f(a, b) < 0 or f(a, b) in (a, b):
            continue
        r = f(a, b)
        prompt = template.format(a=a, op=op, opw=opw, b=b, verb=verb)
        cands.append(dict(id=f"{kind}-{a}{opw}{b}", kind=kind, prompt=prompt, accept=str(r), gold=str(r), pool=[str(n) for n in range(max(13, r + 5)) if n not in (a, b, r)], task="the model was asked to do a one-step arithmetic problem, to answer with a number"))
cands = list({c["id"]: c for c in cands}.values())
print(len(cands), Counter(c["kind"] for c in cands))

#%% the gate: the model's 8-token reply with the answer channel open has to start with an accepted form
replies = gen_cached([answer_prompt(c["prompt"]) for c in cands], "data/broad_gate.json", max_new_tokens=8)
rows = []
for c, reply in zip(cands, replies):
    if not says(reply, c["accept"], first=True):
        continue
    rows.append(question_row(c["id"], "broad", c["kind"], c["prompt"], chat(c["prompt"]), c["gold"], c["gold"], random.Random(c["id"]).sample(c["pool"], 4), task_type=c["task"]))
broad = write_questions("data/broad.jsonl", rows)
print(f"{len(broad)} of {len(cands)} pass the gate", Counter(q["groups"]["kind"] for q in broad.values()))

#%% harvest on NDIF into acts/cand, beside the workspace-bench families
harvest_questions(list(broad.values()), "acts/cand")
