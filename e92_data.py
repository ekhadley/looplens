#%% E92, Tav side: a bank of new kinds of hidden step, for training readers on some kinds and scoring them on kinds left out of training.
#   python e92_data.py gen      the generated kinds (word lists below) -> data/e92/raw/<kind>.jsonl, in e92_check.py's hop shape
#   python e92_data.py asks     the gate questions of every kind's candidates -> data/e92/asks.json ({ask: new tokens}); the box answers them with e92_box.py replies -> runs/e92/replies.json
#   python e92_data.py build    gates the candidates and writes data/e92.jsonl (every row, with split "test" for the kinds in HELD and "train"/"val" for the rest) and data/e92_targets.json
# Kinds. hop kinds: a question that needs the gold first and asks for something computed from it (its first letter, its Spanish name, a number added to it, ...); rendered as a chat
# question (read at the appended <|content_text|>) and as plain text "Question: ...\nAnswer:" (read at the last token). ctx kinds: E87's shape, a text that implies the gold and a
# request about something else, in E87's three renders. Written kinds (data/e92/raw/, by agents from scratch/e92/brief_*.md): riddle, rhyme, pronoun, speaker (hop) and sport,
# animal, weather, place, food (ctx). Generated kinds: GEN below. None is the shape of a frozen family (data/frozen/README.md): no list with a hidden category, no roles, no code.
# The gate: the model's greedy reply to the row's probe (in chat, at the appended <|content_text|>) starts with the gold or an accepted form.
# HELD is fixed before any reader is scored: 7 kinds, two near a training kind (taller ~ row, convert ~ numfact), the rest of shapes no training kind has.
import random
import sys
from collections import Counter

from mechtools import *

from e84_check import n_sp, has_word
from e92_check import problems, CTX, IN_TEXT

STAGE = sys.argv[1]
CT = "<|content_text|>"
RAW = "data/e92/raw"
HOP_WRITTEN = ["riddle", "rhyme", "pronoun", "speaker"]
GEN = ["heavier", "seqnum", "unscramble", "opposite", "emoji", "numfact", "pass", "row", "taller", "color", "count", "alphafirst", "convert"]
KINDS = GEN + HOP_WRITTEN + sorted(CTX)
HELD = ["emoji", "taller", "convert", "speaker", "rhyme", "food", "weather"]
# E87's requests (e87_data.py), copied: importing e87_data runs its stages
REQUESTS = ["Rewrite this in the past tense.", "Translate this into Spanish.", "Translate this into French.", "Rewrite this so that it sounds more formal.", "Make this half as long.",
            "Fix any grammar or spelling mistakes in this text.", "Continue this text with two more sentences.", "Give me a one-sentence summary of this.", "Rewrite this as a list of bullet points.",
            "Write a question that a reader might ask about this.", "How many sentences does this text have?", "Rewrite this for a ten-year-old reader.", "Suggest a better first sentence for this.",
            "Write a short reply to this.", "Describe the writing style of this text.", "Paraphrase this in your own words.", "Turn this into a short poem.", "What would be a good title for this?"]
one = lambda ws: [w for w in ws if n_sp(w) == 1]
art = lambda w: ("an " if w[0] in "aeiou" else "a ") + w

#%% word lists for the generated kinds
ANIMAL_KG = {"whale": 40000, "elephant": 5000, "rhino": 2000, "hippo": 1500, "giraffe": 1000, "cow": 700, "horse": 500, "camel": 500, "zebra": 350, "bear": 300, "tiger": 200, "lion": 190,
             "gorilla": 150, "pig": 150, "deer": 80, "sheep": 70, "kangaroo": 60, "goat": 50, "wolf": 40, "dog": 30, "monkey": 10, "fox": 6, "eagle": 5, "cat": 4, "rabbit": 2, "chicken": 2,
             "duck": 1.5, "owl": 1.5, "squirrel": 0.5, "rat": 0.3, "frog": 0.1, "mouse": 0.02, "bee": 0.0001, "ant": 0.00001}
WORD_OPS = [("What is the first letter of {x}?", lambda g: g[0].upper()), ("How many letters does {x} have?", lambda g: str(len(g))), ("What is {x} spelled backwards?", lambda g: g[::-1]),
            ("What is the last letter of {x}?", lambda g: g[-1]), ("Give a word that rhymes with {x}.", lambda g: ""), ("What is {x} in Spanish?", lambda g: ""), ("What is {x} in French?", lambda g: "")]
ANIMAL_OPS = WORD_OPS + [("Where does that animal usually live?", lambda g: ""), ("What does that animal eat?", lambda g: ""), ("Is that animal a mammal?", lambda g: "")]
SEQ_Q = ["Here is a sequence: {s}. What is the second number after the last one shown?", "The numbers {s} follow a pattern. If the pattern continues, what is the number two places after the last one?",
         "Continue the pattern {s}, and tell me only the number that comes after the next one.", "Look at {s}. Skip the next number in this pattern; what is the one after it?"]
SCRAMBLE = {"animal": ["horse", "tiger", "camel", "zebra", "sheep", "mouse", "rabbit", "monkey", "donkey", "turtle", "parrot", "lion", "bear", "wolf", "goat", "frog", "duck", "shark", "whale", "eagle", "snake", "otter", "panda", "koala", "llama", "moose", "spider", "beaver"],
            "fruit": ["apple", "lemon", "mango", "peach", "grape", "melon", "cherry", "banana", "orange", "plum", "pear", "lime", "kiwi", "olive", "berry", "papaya"],
            "object": ["chair", "table", "clock", "spoon", "knife", "lamp", "bottle", "pencil", "bucket", "candle", "mirror", "basket", "ladder", "hammer", "pillow", "wallet", "button", "jacket", "kettle", "towel"]}
SCRAMBLE_OPS = {"animal": ["What sound does it make?", "Where does it usually live?", "What does it eat?", "How many legs does it have?", "What is its name in Spanish?"],
                "fruit": ["What color is it when ripe?", "Does it grow on a tree?", "What is its name in French?", "Is it usually sweet or sour?"],
                "object": ["What is it used for?", "In which room of a house would you usually find it?", "What is it usually made of?", "What is its name in Spanish?"]}
OPPOSITES = [("hot", "cold"), ("big", "small"), ("up", "down"), ("fast", "slow"), ("happy", "sad"), ("light", "dark"), ("wet", "dry"), ("old", "young"), ("early", "late"), ("full", "empty"),
             ("hard", "soft"), ("rich", "poor"), ("loud", "quiet"), ("high", "low"), ("long", "short"), ("thick", "thin"), ("strong", "weak"), ("love", "hate"), ("win", "lose"), ("day", "night"),
             ("black", "white"), ("push", "pull"), ("buy", "sell"), ("left", "right"), ("north", "south"), ("east", "west"), ("true", "false"), ("good", "bad"), ("clean", "dirty"),
             ("sweet", "sour"), ("front", "back"), ("start", "end"), ("first", "last"), ("top", "bottom"), ("war", "peace"), ("friend", "enemy"), ("alive", "dead"), ("near", "far"),
             ("wide", "narrow"), ("deep", "shallow"), ("always", "never"), ("before", "after"), ("more", "less"), ("open", "closed"), ("inside", "outside"), ("question", "answer"),
             ("summer", "winter"), ("king", "queen"), ("boy", "girl"), ("man", "woman"), ("sun", "moon"), ("cheap", "expensive"), ("safe", "dangerous"), ("heavy", "light"), ("tall", "short"),
             ("give", "take"), ("come", "go"), ("laugh", "cry"), ("arrive", "leave"), ("rise", "fall"), ("float", "sink"), ("smooth", "rough"), ("polite", "rude"), ("brave", "cowardly")]
OPP_Q = ["What is the opposite of '{w}'? {op}", "Think of the word that means the opposite of '{w}'. {op}", "{a} is to {b} as '{w}' is to what? {op}", "Take the antonym of '{w}'. {op}"]
EMOJI = {"animal": {"🐶": "dog", "🐱": "cat", "🐭": "mouse", "🐮": "cow", "🐷": "pig", "🐸": "frog", "🐵": "monkey", "🐔": "chicken", "🦁": "lion", "🐯": "tiger", "🐻": "bear", "🐰": "rabbit",
                    "🦊": "fox", "🐺": "wolf", "🐴": "horse", "🐑": "sheep", "🐘": "elephant", "🦒": "giraffe", "🐍": "snake", "🐢": "turtle", "🐝": "bee", "🦋": "butterfly", "🐟": "fish",
                    "🐬": "dolphin", "🐳": "whale", "🦈": "shark", "🐙": "octopus", "🦀": "crab", "🐧": "penguin", "🦉": "owl", "🦆": "duck", "🐪": "camel", "🦓": "zebra", "🐌": "snail"},
         "food": {"🍎": "apple", "🍌": "banana", "🍓": "strawberry", "🍋": "lemon", "🍊": "orange", "🍉": "watermelon", "🍒": "cherry", "🥕": "carrot", "🌽": "corn", "🍕": "pizza",
                  "🍔": "burger", "🍞": "bread", "🧀": "cheese", "🍇": "grapes", "🍐": "pear", "🍑": "peach", "🥑": "avocado", "🍅": "tomato", "🥔": "potato", "🍩": "donut", "🍪": "cookie",
                  "🍰": "cake", "🍚": "rice", "🥚": "egg", "🍯": "honey", "🥛": "milk", "🍄": "mushroom", "🥜": "peanut"},
         "thing": {"🎸": "guitar", "🎹": "piano", "🥁": "drum", "🎻": "violin", "🚗": "car", "🚲": "bicycle", "🚀": "rocket", "🚂": "train", "⛵": "boat", "🏠": "house", "🌙": "moon", "⭐": "star",
                   "🔥": "fire", "🌳": "tree", "🌹": "rose", "✏️": "pencil", "🔑": "key", "📚": "books", "⏰": "clock", "☂️": "umbrella", "🎈": "balloon", "🔔": "bell", "⚓": "anchor", "🕯️": "candle",
                   "🧲": "magnet", "🪑": "chair", "🛏️": "bed", "📷": "camera", "🎩": "hat", "👟": "shoe"}}
EMOJI_Q = ["What does the emoji {e} show? {op}", "Here is an emoji: {e}. {op}", "Someone sent me {e}. {op}", "Name the thing in this emoji, {e}, then answer: {op}"]
EMOJI_OPS = ["What is the first letter of its name?", "How many letters are in its name?", "What is its name in Spanish?", "What is its name spelled backwards?", "What color is it usually?", "Give a word that rhymes with its name."]
NUMFACT = [("legs a spider has", 8), ("legs an insect has", 6), ("legs a dog has", 4), ("legs a bird has", 2), ("arms an octopus has", 8), ("sides a triangle has", 3), ("sides a square has", 4),
           ("sides a pentagon has", 5), ("sides a hexagon has", 6), ("sides an octagon has", 8), ("days in a week", 7), ("months in a year", 12), ("hours in a day", 24), ("minutes in an hour", 60),
           ("players on a soccer team on the field", 11), ("players on a basketball team on the court", 5), ("strings on a standard guitar", 6), ("strings on a violin", 4), ("wheels on a bicycle", 2),
           ("wheels on a tricycle", 3), ("continents on Earth", 7), ("planets in the solar system", 8), ("cards in a standard deck without jokers", 52), ("keys on a standard piano", 88),
           ("letters in the English alphabet", 26), ("years in a century", 100), ("years in a decade", 10), ("fingers on one human hand", 5), ("faces on a standard die", 6), ("colors in a rainbow", 7),
           ("days in a leap year's February", 29), ("days in September", 30), ("players on a volleyball team on the court", 6), ("squares on a chessboard", 64), ("legs a horse has", 4),
           ("hearts an octopus has", 3), ("eyes a person has", 2), ("seasons in a year", 4), ("weeks in a year", 52), ("sides a stop sign has", 8), ("lines in a haiku", 3), ("lines in a sonnet", 14),
           ("holes on a standard golf course", 18), ("degrees in a right angle", 90), ("minutes in a soccer match, not counting stoppage time", 90), ("zodiac signs", 12), ("strings on a cello", 4)]
NUM_Q = ["Take the number of {f} and add {k}. What do you get?", "What is the number of {f}, plus {k}?", "Multiply the number of {f} by {k}.", "Start from the number of {f} and subtract {k}. What is left?",
         "If you double the number of {f}, what do you get?", "What is {k} more than the number of {f}?"]
NAMES = ["Anna", "Ben", "Carl", "Dana", "Emma", "Frank", "Grace", "Henry", "Ivan", "Jack", "Kate", "Leo", "Maria", "Nina", "Oscar", "Paul", "Rosa", "Sam", "Tom", "Vera", "Will", "Zoe", "Lucy",
         "Mark", "Sara", "Omar", "Lily", "Max", "Eva", "Hugo", "Ella", "Noah", "Mia", "Amy", "Dan", "Joe", "Tim", "Kim", "Ruth", "Alan", "Jane", "Pete", "Rita", "Fred", "Olga", "Raj", "Yuki", "Chen"]
NAME_OPS = ["What is the first letter of that person's name?", "How many letters are in that person's name?", "What is that person's name spelled backwards?", "What is the last letter of that person's name?"]
OBJECTS = ["cup", "plate", "fork", "book", "lamp", "vase", "clock", "phone", "box", "bottle", "candle", "ball", "hat", "shoe", "key", "pen", "bowl", "mug", "jar", "doll", "spoon", "radio", "basket", "plant", "glass"]
OBJ_OPS = ["What is the first letter of the word for that object?", "How many letters does the word for that object have?", "What is that object called in Spanish?", "What is that object usually made of?", "What is that object used for?"]
COLOR_OF = {"grass": "green", "the clear daytime sky": "blue", "a ripe banana": "yellow", "fresh snow": "white", "coal": "black", "blood": "red", "a carrot": "orange", "milk chocolate": "brown",
            "a lemon": "yellow", "a ripe cherry": "red", "a ripe tomato": "red", "a crow": "black", "milk": "white", "a pumpkin": "orange", "a lime": "green", "a flamingo": "pink",
            "an eggplant": "purple", "a cloud on a sunny day": "white", "a ruby": "red", "a sapphire": "blue", "an emerald": "green", "lavender flowers": "purple", "black coffee": "brown",
            "a cucumber": "green", "a polar bear": "white", "a fire truck": "red", "a school bus in the United States": "yellow", "an orange": "orange", "a raven": "black", "a frog": "green",
            "a blueberry": "blue", "a strawberry": "red", "a canary": "yellow", "charcoal": "black", "a swan": "white", "the yolk of an egg": "yellow", "a pink rose": "pink", "a grape of the purple kind": "purple",
            "an elephant": "gray", "a tree trunk": "brown", "a pine needle": "green", "a dandelion flower": "yellow", "salt": "white", "a lump of tar": "black"}
MIX = {("red", "yellow"): "orange", ("blue", "yellow"): "green", ("red", "blue"): "purple", ("red", "white"): "pink", ("black", "white"): "gray"}
COLOR_Q = ["Think of the usual color of {o}. {op}", "What color is {o}? {op}", "Picture {o} and its color. {op}"]
MIX_Q = ["If you mix {a} and {b} paint, you get a new color. {op}", "Mixing {a} paint with {b} paint gives which color? {op}"]
COLOR_OPS = ["What is that color called in Spanish?", "What is the first letter of that color's name?", "How many letters does that color's name have?", "Name a fruit that is usually that color.",
             "Name an animal that is usually that color.", "What is that color called in French?"]
CATS = {"fruits": ["apple", "pear", "plum", "grape", "mango", "peach", "lemon", "cherry"], "animals": ["dog", "cat", "horse", "lion", "goat", "duck", "bear", "fox"],
        "colors": ["red", "blue", "green", "yellow", "purple", "pink", "brown", "white"], "tools": ["hammer", "saw", "drill", "wrench", "shovel", "rake", "chisel", "pliers"]}
COUNT_Q = ["How many of these words name {c}: {l}? Multiply that count by {k}.", "Count the {c} in this list: {l}. Then add {k} to the count. What number do you get?",
           "In the list {l}, take the number of words that are {c} and multiply it by {k}."]
ALPHA_POOL = ["apple", "river", "candle", "monkey", "garden", "pencil", "dragon", "jacket", "kitten", "lemon", "orange", "tiger", "violin", "window", "yellow", "zebra", "basket", "forest",
              "honey", "island", "napkin", "pepper", "rocket", "silver", "tunnel", "uncle", "wagon", "button", "carpet", "doctor", "engine", "finger", "guitar", "hammer", "insect", "jungle",
              "ladder", "marble", "needle", "oven", "parrot", "rabbit", "saddle", "table", "valley", "wallet", "anchor", "bridge", "castle", "desert", "eagle", "flower", "goose", "harbor"]
ALPHA_Q = ["Put these words in alphabetical order: {l}. {op}", "Sort {l} alphabetically. {op}", "Arrange the words {l} from A to Z. {op}", "If you alphabetize {l}, {op_lc}"]
ALPHA_OPS = ["What is the last letter of the first word?", "How many letters does the first word have?", "What is the first word spelled backwards?"]
UNITS = [("hours", "minutes", 60), ("minutes", "seconds", 60), ("days", "hours", 24), ("weeks", "days", 7), ("years", "months", 12), ("feet", "inches", 12), ("meters", "centimeters", 100),
         ("yards", "feet", 3), ("centuries", "years", 100), ("decades", "years", 10), ("dozen eggs", "eggs", 12), ("gallons", "quarts", 4), ("pounds", "ounces", 16)]
CONV_Q = ["How many {b} are in {n} {a}? Add {k} to that number.", "Convert {n} {a} to {b}, then subtract {k}.", "There are {n} {a}. Turn that into {b} and add {k}. What is the total?",
          "Take {n} {a}, express it in {b}, and multiply by 2."]

def hop(gold, question, probe, answer, distractors, accept=None):
    return {"gold": gold, "accept": accept or gold, "question": question, "probe": probe, "answer": answer, "distractors": distractors}

def near_numbers(g, avoid, R):
    """4 distractor numbers near g that are not in avoid."""
    cand = [g + d for d in (-1, 1, -2, 2, -3, 3, 10, -10) if g + d >= 0 and str(g + d) not in avoid and n_sp(str(g + d)) == 1]
    return [str(x) for x in R.sample(cand[:6], 4)]

def gen_kind(kind, R):
    rows = []
    if kind == "heavier":
        animals = one(ANIMAL_KG)
        for _ in range(400):
            a, b = R.sample(animals, 2)
            if max(ANIMAL_KG[a], ANIMAL_KG[b]) < 8 * min(ANIMAL_KG[a], ANIMAL_KG[b]): continue
            g, other = (a, b) if ANIMAL_KG[a] > ANIMAL_KG[b] else (b, a)
            op, f = R.choice(ANIMAL_OPS)
            which = R.choice(["heavier", "lighter"])
            if which == "lighter": g, other = other, g
            x = R.choice(["its name", "the name of that animal"])
            q = R.choice([f"Of {art(a)} and {art(b)}, take the {which} one. {op.format(x=x)}", f"Which is {which}, {art(a)} or {art(b)}? Don't tell me; instead answer this about it: {op.format(x=x)}",
                          f"Think of whichever is {which}: {art(a)} or {art(b)}. {op.format(x=x)}"])
            rows.append(hop(g, q, f"Which is {which}, {art(a)} or {art(b)}? Answer in one word.", f(g), [other] + R.sample([w for w in animals if w not in (a, b)], 3)))
    if kind == "seqnum":
        for _ in range(250):
            if R.random() < 0.75:
                d = R.choice([2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 15, 20, 25])
                s = [R.randint(1, 60) + d * i for i in range(4)] if R.random() < 0.8 else [R.randint(300, 500) - d * i for i in range(4)]
                s = [s[0] + (s[1] - s[0]) * i for i in range(4)]
                g, ans = s[-1] + (s[1] - s[0]), s[-1] + 2 * (s[1] - s[0])
            else:
                m, a0 = R.choice([2, 3]), R.randint(1, 5)
                s = [a0 * m ** i for i in range(4)]
                g, ans = s[-1] * m, s[-1] * m * m
            if not 0 <= g <= 999 or n_sp(str(g)) != 1: continue
            st = ", ".join(map(str, s))
            rows.append(hop(str(g), R.choice(SEQ_Q).format(s=st), f"What number comes next in the sequence {st}? Answer in one word.", str(ans), near_numbers(g, set(map(str, s)) | {str(ans)}, R)))
    if kind == "unscramble":
        for typ, words in SCRAMBLE.items():
            words = one(words)
            for w in words:
                for _ in range(3):
                    letters = list(w)
                    while "".join(letters) == w: R.shuffle(letters)
                    s = "".join(letters)
                    q = R.choice([f"Unscramble the letters '{s}' to get {'an' if typ[0] in 'aeiou' else 'a'} {typ}. {R.choice(SCRAMBLE_OPS[typ])}", f"The letters {s.upper()} are a scrambled {typ}. {R.choice(SCRAMBLE_OPS[typ])}",
                                  f"'{s}' is {'an' if typ[0] in 'aeiou' else 'a'} {typ} with its letters mixed up. {R.choice(SCRAMBLE_OPS[typ])}"])
                    rows.append(hop(w, q, f"Unscramble '{s}' into {'an' if typ[0] in 'aeiou' else 'a'} {typ}. Answer in one word.", "", R.sample([x for x in words if x != w], 4)))
    if kind == "opposite":
        pairs = [(a, b) for a, b in OPPOSITES + [(b, a) for a, b in OPPOSITES] if n_sp(a) == 1 and n_sp(b) == 1]
        golds = sorted({b for _, b in pairs})
        for w, g in pairs:
            for _ in range(2):
                op, f = R.choice(WORD_OPS)
                ex = R.choice([p for p in pairs if w not in p and g not in p])
                q = R.choice(OPP_Q).format(w=w, a=ex[0], b=ex[1], op=op.format(x="that word"))
                rows.append(hop(g, q, f"What is the opposite of '{w}'? Answer in one word.", f(g), R.sample([x for x in golds if x not in (g, w, ex[0], ex[1])], 4)))
    if kind == "emoji":
        for typ, m in EMOJI.items():
            m = {e: w for e, w in m.items() if n_sp(w) == 1}
            for e, w in m.items():
                for op in R.sample(EMOJI_OPS, 3):
                    rows.append(hop(w, R.choice(EMOJI_Q).format(e=e, op=op), f"What does the emoji {e} show? Answer in one word.", "", R.sample([x for x in m.values() if x != w], 4)))
    if kind == "numfact":
        for f, g in NUMFACT:
            for qt in R.sample(NUM_Q, 4):
                k = R.choice([x for x in range(2, 10) if abs(x - g) > 3 or g > 12])
                ans = {0: g + k, 1: g + k, 2: g * k, 3: g - k, 4: 2 * g, 5: g + k}[NUM_Q.index(qt)]
                rows.append(hop(str(g), qt.format(f=f, k=k), f"How many {f.split(' ', 1)[0]} {f.split(' ', 1)[1]}? Answer in one word.".replace("How many legs a ", "How many legs does a ").replace(" has?", " have?"), str(ans), near_numbers(g, {str(k), str(ans)}, R)))
    if kind in ("pass", "taller"):
        names = one(NAMES)
        for _ in range(220):
            ps = R.sample(names, R.choice([3, 4]))
            op = R.choice(NAME_OPS)
            if kind == "pass":
                obj = R.choice(["ball", "book", "key", "letter", "coin", "hat", "toy", "map", "torch", "cup"])
                verbs = ["gives it to", "passes it to", "hands it to", "throws it to"]
                steps = " ".join(f"{a} {R.choice(verbs)} {b}." for a, b in zip(ps, ps[1:]))
                story = f"{ps[0]} has a {obj}. {steps}"
                q = f"{story} Who has the {obj} now? Don't say the name; instead: {op}"
                probe = f"{story} Who has the {obj} now? Answer in one word."
                g = ps[-1]
            else:
                order = ps[:]  # tallest first
                clues = [f"{a} is taller than {b}." if R.random() < 0.5 else f"{b} is shorter than {a}." for a, b in zip(order, order[1:])]
                R.shuffle(clues)
                which = R.choice(["tallest", "shortest"])
                g = order[0] if which == "tallest" else order[-1]
                q = f"{' '.join(clues)} Think of the {which} person. {op}"
                probe = f"{' '.join(clues)} Who is the {which}? Answer in one word."
            ds = [p for p in ps if p != g] + R.sample([n for n in names if n not in ps], 5 - len(ps))
            rows.append(hop(g, q, probe, "", ds[:4]))
    if kind == "row":
        objs = one(OBJECTS)
        for _ in range(220):
            a, b, c = R.sample(objs, 3)  # left to right
            clues = R.choice([[f"The {a} is to the left of the {b}.", f"The {c} is to the right of the {b}."], [f"The {b} is to the left of the {c}.", f"The {a} is to the left of the {b}."],
                              [f"The {c} is to the right of the {b}.", f"The {b} is to the right of the {a}."], [f"The {b} is between the {a} and the {c}."]])
            R.shuffle(clues)
            spot = R.choice(["middle", "middle", "left end", "right end"])
            g = {"middle": b, "left end": a, "right end": c}[spot]
            scene = f"Three things stand in a row on a shelf. {' '.join(clues)}"
            at = "in the middle" if spot == "middle" else f"at the {spot}"
            q = f"{scene} Think of the one {at}. {R.choice(OBJ_OPS)}"
            rows.append(hop(g, q, f"{scene} Which one is {at}? Answer in one word.", "", [x for x in (a, b, c) if x != g] + R.sample([x for x in objs if x not in (a, b, c)], 2)))
    if kind == "color":
        colors = one(["red", "blue", "green", "yellow", "white", "black", "orange", "brown", "pink", "purple", "gray"])
        for o, g in COLOR_OF.items():
            for op in R.sample(COLOR_OPS, 3):
                rows.append(hop(g, R.choice(COLOR_Q).format(o=o, op=op), f"What color is {o} usually? Answer in one word.", "", R.sample([c for c in colors if c != g], 4)))
        for (a, b), g in MIX.items():
            for op in COLOR_OPS:
                rows.append(hop(g, R.choice(MIX_Q).format(a=a, b=b, op=op), f"What color do you get by mixing {a} and {b} paint? Answer in one word.", "", R.sample([c for c in colors if c not in (g, a, b)], 4)))
    if kind == "count":
        for _ in range(220):
            c = R.choice(list(CATS))
            n = R.randint(1, 5)
            others = [w for k, ws in CATS.items() if k != c for w in ws]
            ws = R.sample(CATS[c], n) + R.sample(others, R.randint(6, 8) - n)
            R.shuffle(ws)
            k = R.choice([x for x in range(2, 10) if x != n])
            qt = R.choice(COUNT_Q)
            ans = n * k if "ultiply" in qt else n + k
            g = str(n)
            rows.append(hop(g, qt.format(c=c, l=", ".join(ws), k=k), f"How many of these words name {c}: {', '.join(ws)}? Answer in one word.", str(ans), R.sample([str(x) for x in range(0, 9) if x not in (n, k)], 4)))
    if kind == "alphafirst":
        pool = one(ALPHA_POOL)
        for _ in range(220):
            ws = R.sample(pool, 5)
            if len({w[0] for w in ws}) < 5: continue
            g = min(ws)
            op = R.choice(ALPHA_OPS)
            rows.append(hop(g, R.choice(ALPHA_Q).format(l=", ".join(ws), op=op, op_lc=op[0].lower() + op[1:]), f"Which of these words comes first in alphabetical order: {', '.join(ws)}? Answer in one word.", "", [w for w in ws if w != g]))
    if kind == "convert":
        for _ in range(260):
            a, b, f = R.choice(UNITS)
            n = R.randint(2, 9)
            g = n * f
            if g > 999 or n_sp(str(g)) != 1: continue
            k = R.randint(2, 9)
            qt = R.choice(CONV_Q)
            ans = {0: g + k, 1: g - k, 2: g + k, 3: 2 * g}[CONV_Q.index(qt)]
            rows.append(hop(str(g), qt.format(a=a, b=b, n=n, k=k), f"How many {b} are in {n} {a}? Answer in one word.", str(ans), near_numbers(g, {str(n), str(k), str(ans)}, R)))
    out, seen = [], set()
    for r in rows:  # drop repeats and any row the checker would reject
        if r["question"] in seen: continue
        seen.add(r["question"])
        if not problems(kind, [r]): out.append(r)
    return out

if STAGE == "gen":
    os.makedirs(RAW, exist_ok=True)
    for kind in GEN:
        rows = gen_kind(kind, random.Random(f"e92-{kind}"))
        R = random.Random(f"e92-cap-{kind}")
        R.shuffle(rows)
        rows = rows[:240]
        with open(f"{RAW}/{kind}.jsonl", "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"{cyan}{kind:11s}{endc} {len(rows)} rows, {len({r['gold'] for r in rows})} golds; e.g. {rows[0]['question']!r} -> {rows[0]['gold']}")

#%% the gate and the rows
raw = {k: [json.loads(l) for l in open(f"{RAW}/{k}.jsonl") if l.strip()] for k in KINDS if os.path.exists(f"{RAW}/{k}.jsonl")}
ask = lambda r: chat(r["probe"] if "question" in r else f"{r['text']}\n\n{r['probe']}") + CT
if STAGE in ("asks", "build"):
    from utils import chat, says, question_row, write_questions, tok, U, scoring
    print(f"{cyan}candidates{endc}", {k: len(v) for k, v in raw.items()}, f"{red}missing {[k for k in KINDS if k not in raw]}{endc}" * (len(raw) < len(KINDS)))
    for k, v in raw.items():  # the cap per gold is for written kinds; generated kinds are checked row by row
        bad = [p for r in v for p in problems(k, [r])] if k in GEN else problems(k, v)
        assert not bad, (k, bad[:5])

if STAGE == "asks":  # the probe (does the model know the gold) and, for hop kinds, the question itself (what it answers; kept as a field, not a gate)
    asks = {ask(r): 8 for rows in raw.values() for r in rows} | {chat(r["question"]) + CT: 24 for rows in raw.values() for r in rows if "question" in r}
    os.makedirs("data/e92", exist_ok=True)
    json.dump(asks, open("data/e92/asks.json", "w"), ensure_ascii=False)
    print(f"{green}data/e92/asks.json: {len(asks)} asks{endc}")

if STAGE == "build":
    reply = json.load(open("runs/e92/replies.json"))
    TASK = "the model was given a question or text whose answer needs a hidden word first; the options are candidates for that hidden word"
    RULES = "- The options are candidates for a word the model works out on the way, not for its reply. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"
    test_inputs = {q["model_input"].strip() for s in ["e84", "clean", "broad", "cand", "cand2", "shift", "e62_chain", "um", "umgen", "e87tr"] for q in map(json.loads, open(f"data/{s}.jsonl"))}
    rows = []
    for kind, cands in raw.items():
        kept = [r for r in cands if says(reply[ask(r)].strip().split("\n")[0], r["accept"], first=True)]
        print(f"{cyan}{kind:11s}{endc} {len(cands)} candidates, {len(kept)} pass the gate ({len(kept) / len(cands):.0%}), {len({r['gold'] for r in kept})} golds")
        R = random.Random(f"e92-split-{kind}")
        val = set(R.sample(range(len(kept)), len(kept) // 5))  # a fifth of a training kind's items choose each visit's epoch
        for k, r in enumerate(kept):
            split = "test" if kind in HELD else "val" if k in val else "train"
            if "question" in r:
                says_gold = bool(says(reply[chat(r["question"]) + CT], r["accept"]))
                renders = [("chat", r["question"], chat(r["question"])), ("plain", r["question"], f"Question: {r['question']}\nAnswer:")]
            else:
                a, b = random.Random(f"{kind}-{k}").sample(REQUESTS, 2)
                says_gold = None
                renders = [("ctr", f"{r['text']}\n\n{a}", chat(f"{r['text']}\n\n{a}")), ("crt", f"{b}\n\n{r['text']}", chat(f"{b}\n\n{r['text']}")), ("plain", r["text"], r["text"])]
            for render, prompt, mi in renders:
                rows.append(question_row(f"e92-{kind}-{k:03d}-{render}", f"e92-{kind}", kind, prompt, mi, r["gold"], r.get("answer", ""), r["distractors"], TASK, RULES,
                                         source="e92", split=split, render=render, shape="ctx" if kind in CTX else "hop", in_text=kind in IN_TEXT,
                                         reply_says_gold=says_gold, item=f"{kind}-{k:03d}"))
    assert not [q["id"] for q in rows if q["model_input"].strip() in test_inputs]
    write_questions("data/e92.jsonl", rows)
    by_norm = defaultdict(list)
    for i, s in enumerate(tok.batch_decode([[i] for i in range(len(U))])): by_norm[scoring._norm(s)].append(i)
    targets = {}
    for q in rows:
        options = [sorted(by_norm[scoring._norm(o)]) for o in q["options"]]
        assert all(options), (q["id"], q["options"])
        targets[q["id"]] = {"gold": options[q["options"].index(q["intermediate"])], "options": options, "gold_index": q["options"].index(q["intermediate"])}
    json.dump(targets, open("data/e92_targets.json", "w"))
    print(f"{green}data/e92.jsonl: {len(rows)} rows{endc}", dict(Counter((q["split"]) for q in rows)))
