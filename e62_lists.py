#%% E62: the lists and facts behind the same-type chains, shared by e62_data.py (the test family) and e62_train.py (the training rows). Nothing here runs the model.
# A chain takes two steps and ends on a member of an ordered list; its first step (the gold) is a member of the same list. In a pure chain both steps move through the
# list ("the day after the day after Monday"). In a bridged chain the first step is a fact ("the planet known as the Red Planet") and the second moves one place.
import hashlib
import random
import re
import string

from items import DAYS, MONTHS, COUNTS

PLANETS = "Mercury Venus Earth Mars Jupiter Saturn Uranus Neptune".split()
ELEMENTS = "hydrogen helium lithium beryllium boron carbon nitrogen oxygen fluorine neon sodium magnesium aluminium silicon phosphorus sulfur chlorine argon potassium calcium scandium titanium vanadium chromium manganese iron cobalt nickel copper zinc".split()
SYMBOLS = "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn".split()
PRESIDENTS = "Hoover Roosevelt Truman Eisenhower Kennedy Johnson Nixon Ford Carter Reagan Bush Clinton".split()  # 1929 to 2001, in order, each surname once
NUMBERS = [str(n) for n in range(1, 31)]
# kind: (members in order, the list wraps around, noun, plural, words that say which order is meant, steps of two places are drawn too)
LISTS = {
    "day": (DAYS, True, "day", "days", "", True),
    "month": (MONTHS, True, "month", "months", "", True),
    "letter": (list(string.ascii_uppercase), False, "letter", "letters", "in the alphabet, ", False),
    "numword": ("one two three four five six seven eight nine ten eleven twelve".split(), False, "number", "numbers", "", False),
    "planet": (PLANETS, False, "planet", "planets", "counting outward from the Sun, ", False),
    "element": (ELEMENTS[:20], False, "element", "elements", "in the periodic table, ", False),
    "greek": ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega".split(), False, "letter", "letters", "in the Greek alphabet, ", False),
    "rainbow": ("red orange yellow green blue indigo violet".split(), False, "colour", "colours", "in the order of the colours of the rainbow, ", False),
    "roman": ("I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI XVII XVIII XIX XX".split(), False, "Roman numeral", "Roman numerals", "", False),
    "ordinal": ("first second third fourth fifth sixth".split(), False, "ordinal", "ordinals", "in the sequence first, second, third and so on, ", False),
    "digit": (NUMBERS, False, "number", "numbers", "", True),
    "note": ("do re mi fa sol la ti".split(), False, "note", "notes", "in the solfège scale, ", False),
}
PLANET_FACTS = [("known as the Red Planet", "Mars"), ("with the Great Red Spot", "Jupiter"), ("famous for its bright rings", "Saturn"), ("closest to the Sun", "Mercury"), ("that humans live on", "Earth"),
                ("named after the Roman goddess of love", "Venus"), ("named after the Roman god of the sea", "Neptune"), ("discovered by William Herschel in 1781", "Uranus"), ("that is the largest in the Solar System", "Jupiter"),
                ("with the hottest surface in the Solar System", "Venus"), ("whose largest moon is Titan", "Saturn"), ("with the moons Phobos and Deimos", "Mars"), ("that is the smallest in the Solar System", "Mercury"),
                ("named after the Roman god of war", "Mars"), ("whose largest moon is Triton", "Neptune"), ("with the moons Europa and Ganymede", "Jupiter"), ("that the Moon orbits", "Earth"), ("that rotates on its side", "Uranus")]
MONTH_FACTS = [("April Fools' Day", "April"), ("Cinco de Mayo", "May"), ("Juneteenth", "June"), ("Veterans Day in the United States", "November"), ("Pi Day", "March"), ("Star Wars Day", "May"), ("Thanksgiving in Canada", "October"),
               ("Flag Day in the United States", "June"), ("Epiphany", "January"), ("Black Friday", "November"), ("the inauguration of a US president", "January"), ("the Boston Marathon", "April"), ("the Wimbledon tennis finals", "July"),
               ("the Super Bowl", "February"), ("the Kentucky Derby", "May"), ("the feast of St. Nicholas", "December"), ("Tax Day in the United States", "April"), ("the Day of the Dead", "November"), ("the Masters golf tournament", "April"),
               ("the US Open tennis finals", "September"), ("the anniversary of the D-Day landings", "June"), ("the anniversary of the attack on Pearl Harbor", "December"), ("the anniversary of the first Moon landing", "July"),
               ("the anniversary of the fall of the Berlin Wall", "November"), ("World AIDS Day", "December"), ("International Workers' Day", "May"), ("Martin Luther King Jr.'s birthday", "January"), ("the Indianapolis 500", "May"),
               ("the Nobel Prize award ceremony", "December"), ("the anniversary of the sinking of the Titanic", "April"), ("the anniversary of the atomic bombing of Hiroshima", "August"), ("India's Independence Day", "August"),
               ("the peak of the Perseid meteor shower", "August"), ("International Talk Like a Pirate Day", "September"), ("the start of Oktoberfest in Munich", "September")]
PRESIDENT_FACTS = [("ordered the atomic bombings of Japan", "Truman"), ("had been Supreme Allied Commander in Europe in World War II", "Eisenhower"), ("was assassinated in Dallas in 1963", "Kennedy"),
                   ("signed the Civil Rights Act of 1964", "Johnson"), ("resigned over the Watergate scandal", "Nixon"), ("pardoned Richard Nixon", "Ford"), ("had been a peanut farmer in Georgia", "Carter"),
                   ("had been a Hollywood actor and governor of California", "Reagan"), ("launched the New Deal", "Roosevelt"), ("was in office when the Wall Street Crash of 1929 happened", "Hoover"),
                   ("led the country during the 1991 Gulf War", "Bush"), ("faced the Cuban Missile Crisis", "Kennedy"), ("opened relations with China with a visit in 1972", "Nixon"), ("brokered the Camp David Accords", "Carter"),
                   ("told Gorbachev to tear down the Berlin Wall", "Reagan"), ("created the interstate highway system", "Eisenhower"), ("was elected to four terms", "Roosevelt"), ("launched the Great Society programs", "Johnson")]
TEST_WORDS = "garden house table river monkey pencil window flower bridge castle dragon engine jungle kitchen lemon number orange queen silver tiger umbrella violin yellow apple island north".split()
TRAIN_WORDS = "basket candle doctor eagle forest guitar hammer insect jacket kettle ladder mirror needle ocean pillow rabbit saddle tunnel unicorn valley wallet yogurt anchor button cotton dinner elbow finger goblin helmet magnet napkin oyster parrot quiver ribbon".split()
NEW_COUNTS = [("wheels on a bicycle", 2), ("legs on a dog", 4), ("fingers on one hand", 5), ("dwarfs in the story of Snow White", 7), ("players on a baseball team on the field", 9), ("pins in a game of tenpin bowling", 10),
              ("players on a cricket team on the field", 11), ("apostles chosen by Jesus", 12), ("Great Lakes of North America", 5), ("strings on a cello", 4), ("legs on a tripod", 3), ("blind mice in the nursery rhyme", 3),
              ("horsemen of the Apocalypse", 4), ("commandments given to Moses", 10), ("pillars of Islam", 5), ("deadly sins", 7), ("zeros in one thousand", 3), ("zeros in one million", 6), ("sides of a nonagon", 9),
              ("sides of a decagon", 10), ("events in a decathlon", 10), ("events in a heptathlon", 7), ("events in a modern pentathlon", 5), ("players on a volleyball team on the court", 6), ("sides of a square", 4),
              ("sides of an octagon", 8), ("wonders of the ancient world", 7), ("lives a cat is said to have", 9), ("wheels on a car", 4), ("points on a Star of David", 6), ("Musketeers in the title of Dumas's novel", 3),
              ("legs on a crab", 10), ("strings on a ukulele", 4), ("oceans on Earth", 5), ("players on an ice hockey team on the ice", 6), ("faces on a cube", 6), ("days in a weekend", 2), ("sides of a heptagon", 7),
              ("books in the Pentateuch", 5), ("noble truths of Buddhism", 4)]
assert not {t for t, _ in NEW_COUNTS} & {t for t, _ in COUNTS}
# bridged kind: (the list its members are in, [(the first step in words, the member it names)], words that say which order is meant, the second step forward, the second step back)
def bridged(words: list[str], counts: list[tuple[str, int]]) -> dict:
    return {
        "b-planet": (PLANETS, [(f"the planet {f}", m) for f, m in PLANET_FACTS], "counting outward from the Sun, ", "the planet after {x}", "the planet before {x}"),
        "b-month": (MONTHS, [(f"the month of {e}", m) for e, m in MONTH_FACTS], "", "the month after {x}", "the month before {x}"),
        "b-president": (PRESIDENTS, [(f"the US president who {f}", m) for f, m in PRESIDENT_FACTS], "", "the US president who came right after {x}", "the US president who came right before {x}"),
        "b-element": (ELEMENTS, [(f"the element with the chemical symbol {s}", e) for s, e in zip(SYMBOLS, ELEMENTS)], "", "the element whose atomic number is one more than that of {x}", "the element whose atomic number is one less than that of {x}"),
        "b-letter": (list(string.ascii_uppercase), [(f"the {which} letter of the word '{w}'", w[0 if which == "first" else -1].upper()) for w in words for which in ("first", "last")], "in the alphabet, ", "the letter after {x}", "the letter before {x}"),
        "b-count": (NUMBERS, [(f"the number of {t}", str(n)) for t, n in counts], "", "the number that is one more than {x}", "the number that is one less than {x}"),
    }
SEEN = ("day", "letter")  # pure kinds that are both tested and trained on: a chain is a test chain or a training chain by a hash of its key (is_test)
HELD_OUT = {"near": ("month", "b-month", "numword", "roman", "greek"), "far": ("b-planet", "b-element", "b-president", "planet", "element", "rainbow")}  # kinds in no training row; near ones have a training kind of a like type (day; digit and b-count; letter)

cap = lambda s: s[0].upper() + s[1:]
slug = lambda x: re.sub(r"[^a-z0-9]+", "-", x.lower()).strip("-")
is_test = lambda key: int(hashlib.md5(key.encode()).hexdigest(), 16) % 2 == 0
ask_word = lambda kind: "who is" if kind == "b-president" else "what is"
one_word = lambda kind: "Answer with one letter." if kind in ("letter", "b-letter") else "Answer with a number only." if kind in ("digit", "b-count") else "Answer in one word."

def member(members: list[str], wraps: bool, i: int):
    """The list's member at place i, or None past either end of a list that does not wrap."""
    return members[i % len(members)] if wraps or 0 <= i < len(members) else None

def step_phrase(kind: str, step: int, x: str, wording: int = 0) -> str:
    noun, plural = LISTS[kind][2:4]
    way = "after" if step > 0 else "before"
    if wording == 0: return f"the {noun} {'two ' + plural + ' ' if abs(step) == 2 else ''}{way} {x}"
    return f"the {noun} that comes {'two ' + plural if abs(step) == 2 else 'right'} {way} {x}"

def options_of(key: str, members: list[str], wraps: bool, i: int, avoid: tuple) -> tuple[str, list[str]]:
    """For a gold at place i: the nearest list member that is not in avoid, and three more members (seeded by the key)."""
    near = [m for d in (1, -1, 2, -2, 3, -3) if (m := member(members, wraps, i + d)) not in (None, *avoid)][0]
    pool = [m for m in dict.fromkeys(members) if m not in (*avoid, near)]
    return near, random.Random(key).sample(pool, min(3, len(pool)))

def pure_chains(kind: str, wording: int = 0) -> list[dict]:
    """Every chain of two steps through the kind's list whose start, first step and final answer are three different members."""
    members, wraps, noun, plural, order, twos = LISTS[kind]
    out, steps = [], (1, -1, 2, -2) if twos else (1, -1)
    for i, start in enumerate(members):
        for s1 in steps:
            for s2 in steps:
                gold, answer = member(members, wraps, i + s1), member(members, wraps, i + s1 + s2)
                if gold is None or answer is None or len({start, gold, answer}) < 3: continue
                key = f"{kind}-{slug(start)}-{'pm'[s1 < 0]}{abs(s1)}{'pm'[s2 < 0]}{abs(s2)}"
                near, others = options_of(key, members, wraps, i + s1, (start, gold, answer))
                inner = step_phrase(kind, s1, start, wording)
                out.append(dict(kind=kind, key=key, start=start, gold=gold, answer=answer, near=near, others=others, steps="one" if abs(s1) == 1 == abs(s2) else "two",
                                order=order, inner=inner, outer=step_phrase(kind, s2, inner, wording)))
    return out

def bridged_chains(kind: str, spec: tuple) -> list[dict]:
    """Every chain of the bridged kind: a fact names a member, and the second step moves one place forward or back."""
    members, facts, order, forward, back = spec
    out = []
    for inner, gold in facts:
        i = members.index(gold)
        for way, template in (("p", forward), ("m", back)):
            answer = member(members, kind == "b-month", i + (1 if way == "p" else -1))
            if answer is None: continue
            key = f"{kind}-{slug(inner)}-{way}"
            near, others = options_of(key, members, kind == "b-month", i, (gold, answer))
            out.append(dict(kind=kind, key=key, start=inner, gold=gold, answer=answer, near=near, others=others, steps="one", order=order, inner=inner, outer=template.format(x=inner)))
    return out

def renders(c: dict) -> dict:
    """The chain as a chat question, a sentence to complete, a Q:/A: prompt and a bare sentence."""
    question, sentence = cap(f"{c['order']}{ask_word(c['kind'])} {c['outer']}?"), cap(f"{c['order']}{c['outer']} is")
    return {"chat": f"{question} {one_word(c['kind'])}", "fact": f"Fact: {sentence}", "qa": f"Q: {question}\nA:", "bare": sentence}

def hop_question(c: dict) -> str:
    return cap(f"{c['order']}{ask_word(c['kind'])} {c['inner']}? {one_word(c['kind'])}")
