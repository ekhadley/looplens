#%% A training set for lenses trained on labels (kind `sup`), disjoint from the local test set (data/clean.jsonl). E10 in the claudelog.
# Entities are new: an LLM lists athletes, landmarks, musicians, creators and other two-hop facts, and any subject that appears in a test prompt is dropped.
# The closed sets (days, months, small arithmetic) cannot be new, so their questions use wordings that the test set never uses, and no arithmetic triple of the test set.
# The first cell writes data/train_cands.jsonl. box_sup.py harvest runs it on a box (the model's replies, for the gate, and the states at the last token),
# and the last cell keeps the candidates the model answers correctly, as data/train.jsonl.
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor

from mechtools import *
from openai import OpenAI

from items import ATHLETES, LANDMARKS, MUSICIANS, ALIASES, DAYS, MONTHS, NUMBER_WORDS, CONTINENT, CURRENCY, VENUE, INSTRUMENT_FAMILY, CREATORS, ELEMENTS, MONTH_EVENTS, COUNTS, CITY_RIVERS, TYPOS
from utils import tok, chat, answer_prompt, says, question_row, write_questions, data, PRACTICE_RULES

STAGE = sys.argv[1]  # cands: the LLM lists and data/train_cands.jsonl. gate: data/train.jsonl, from the replies that box_sup.py harvest wrote. aritht, aritht-gate: the variant set of the last cell

GEN_MODEL = "gpt-6.2-sol"
GEN_CACHE = "data/train_gen.json"

test = [*data.read_questions("data/local.jsonl").values(), *data.read_questions("looped-lens-challenge/.leaderboard/data/practice/private/questions.jsonl").values()]
test_text = "\n".join(q["prompt"].lower() for q in test)
task_of = {q["groups"]["kind"]: q["task_type"] for q in test if q["family"] in ("readout", "practice")}
MULTIHOP_TASK, MULTIHOP_RULES = next((q["task_type"], q["rules"]) for q in test if q["family"] == "multihop")
TYPO_TASK, TYPO_RULES = next((q["task_type"], q["rules"]) for q in test if q["family"] == "typo")

def single_token(word):
    """True if the word is one token, with or without a leading space."""
    return any(len(tok(w, add_special_tokens=False)["input_ids"]) == 1 for w in (word, " " + word))

def unseen(subject):
    """True if the subject appears in no prompt of the local test set or the practice set."""
    return subject.lower().removeprefix("the ") not in test_text

#%% the LLM lists, kept in GEN_CACHE. Each request is (name, prompt); a request already in the cache is not sent again.
ROW = "Reply with JSON only: {\"items\": [...]}, one object per item, with exactly the fields named."
def ask_list(what, n, fields, focus, exclude=()):
    excl = f" Do not include any of these: {'; '.join(sorted(exclude))}." if exclude else ""
    return f"List {n} {what}. Focus on: {focus}. Each item has the fields {fields}. Prefer items that a well-read adult would know, and make every item different.{excl} {ROW}"

old_athletes = [n for v in ATHLETES.values() for n in v]
old_landmarks = [n for v in LANDMARKS.values() for n in v]
old_musicians = [n for v in MUSICIANS.values() for n in v]
ATH = "famous athletes, living or historical", "name, sport. sport is one lowercase English word for the sport they are best known for, such as tennis, golf, soccer, basketball, boxing, cricket, cycling, fencing"
LMK = "famous landmarks, buildings, monuments, natural wonders or historic sites", "name, country. name is written as it reads after \"In which country is\", with \"the\" where English uses it (\"the Eiffel Tower\", \"Machu Picchu\"). country is the common one-word English name of the country it is in where one exists (\"Japan\", \"Netherlands\"); skip sites in countries with no one-word name"
MUS = "famous musicians, living or historical, each known mainly for playing one instrument", "name, instrument. instrument is one lowercase English word, such as guitar, piano, violin, drums, saxophone, organ, oboe"
REQUESTS = {
    "athletes-team": ask_list(*ATH[:1], 130, ATH[1], "team sports: soccer, basketball, baseball, hockey, cricket, rugby, volleyball, handball, American football", old_athletes),
    "athletes-individual": ask_list(*ATH[:1], 130, ATH[1], "individual sports: tennis, golf, boxing, swimming, cycling, skiing, gymnastics, figure skating, fencing, wrestling, athletics", old_athletes),
    "athletes-world": ask_list(*ATH[:1], 130, ATH[1], "athletes from Asia, Africa, Latin America and Oceania, in any sport", old_athletes),
    "landmarks-europe": ask_list(*LMK[:1], 130, LMK[1], "Europe", old_landmarks),
    "landmarks-asia": ask_list(*LMK[:1], 130, LMK[1], "Asia and Oceania", old_landmarks),
    "landmarks-rest": ask_list(*LMK[:1], 130, LMK[1], "the Americas, Africa and the Middle East", old_landmarks),
    "musicians-popular": ask_list(*MUS[:1], 130, MUS[1], "rock, pop, jazz, blues, country, folk and world music", old_musicians),
    "musicians-classical": ask_list(*MUS[:1], 130, MUS[1], "classical and film music, and players of less common instruments such as organ, oboe, bassoon, tuba, harpsichord, bagpipes, kora, oud, koto, erhu, accordion", old_musicians),
    "creators-letters": ask_list("famous creators and their best-known work", 100, "profession, deed, person, country. The sentence \"The <profession> <deed>\" names them, as in \"The author who wrote Hamlet\" or \"The painter of The Scream\": profession is one word, deed starts with \"who\" or \"of\" and names one famous work. person is their surname as people usually say it (\"Shakespeare\", \"van Gogh\"). country is the one-word English name of the country they were born in", "writers, poets, playwrights and philosophers", [p for _, _, p, _ in CREATORS]),
    "creators-arts": ask_list("famous creators and their best-known work or discovery", 100, "profession, deed, person, country. The sentence \"The <profession> <deed>\" names them, as in \"The composer of the Four Seasons\" or \"The physicist who discovered X-rays\": profession is one word, deed starts with \"who\" or \"of\". person is their surname as people usually say it. country is the one-word English name of the country they were born in", "composers, painters, sculptors, architects, scientists, inventors and explorers", [p for _, _, p, _ in CREATORS]),
    "month-events": ask_list("annual holidays, festivals, observances and events that always fall in the same month", 80, "event, month. event reads well at the start of a sentence (\"Halloween\", \"The Chinese New Year\"); month is the English month name", "holidays and events from many countries", [e for e, _ in MONTH_EVENTS]),
    "counts": ask_list("well-known fixed counts", 100, "thing, count. thing reads after \"the number of\" (\"legs on a spider\", \"players on a rugby union team\"); count is a whole number from 2 to 30", "everyday objects, games, sports, animals, geometry, music and science", [x for x, _ in COUNTS]),
    "city-rivers": ask_list("cities with a famous river through them, and a famous landmark that stands in each city", 80, "city, landmark, river. landmark reads after \"the city where\" and is not named after the city; river is the river's name without the word river (\"Thames\")", "cities on every continent", [c for c, _, _ in CITY_RIVERS]),
    "elements": ask_list("chemical elements", 60, "number, element, symbol. number is the atomic number, element the lowercase English name, symbol the chemical symbol", "elements with atomic numbers from 1 to 60"),
    **{f"twohop-{k}": f"Write 100 two-step fact sentences about {focus}. Each sentence starts with \"Fact: \" and stops right before its last word, the answer, with no trailing space. Reaching the answer needs one fact, the bridge, that the sentence does not name: \"Fact: The number of moons of the planet known as the Red Planet is\" has bridge Mars and answer 2. The bridge and the answer are each one word or number, and the answer is not a word of the sentence. Each item has the fields prompt, bridge, answer, bridge_question, bridge_type. bridge_question asks for the bridge alone (\"Which planet is known as the Red Planet?\"); bridge_type is a one-word category (planet, organ, country, animal). Use well-known facts only, and many different bridges. {ROW}"
       for k, focus in [("body", "the human body, animals and plants"), ("science", "space, chemistry, physics and geography"), ("culture", "history, culture, food, sports, music and everyday objects")]},
    **{f"typos-{k}": f"Write 200 short English sentences (5 to 16 words) whose last word is misspelled, about {focus}. The misspelling is a realistic typo: swapped, doubled, dropped or wrong letters, or a spelling by sound. There is no punctuation after the misspelled word. The correct word is a common English word that the sentence makes easy to guess. Each item has the fields sentence, word: word is the correct spelling. Do not use any of these words: {'; '.join(sorted({w for _, w in TYPOS} | {q['intermediate'] for q in test if q['family'] == 'typo'}))}. Use many different words. {ROW}"
       for k, focus in [("daily", "everyday life and home"), ("work", "school, work and science"), ("travel", "food, travel and nature"), ("people", "sports, feelings, family and health")]},
}

gen = json.load(open(GEN_CACHE)) if os.path.exists(GEN_CACHE) else {}
todo = [k for k in REQUESTS if k not in gen]
client = OpenAI()
def request(k):
    r = client.chat.completions.create(model=GEN_MODEL, reasoning_effort="low", response_format={"type": "json_object"}, messages=[{"role": "user", "content": REQUESTS[k]}])
    return k, json.loads(r.choices[0].message.content)["items"], r.usage.prompt_tokens, r.usage.completion_tokens
with ThreadPoolExecutor(8) as pool:
    for k, items, n_in, n_out in pool.map(request, todo):
        gen[k] = items
        print(f"{gray}{k}: {len(items)} items, {n_in} in / {n_out} out tokens{endc}")
        json.dump(gen, open(GEN_CACHE, "w"), ensure_ascii=False, indent=1)
got = lambda prefix: [it for k, v in gen.items() if k.startswith(prefix) for it in v]

#%% candidates, as in testset.py: a question plus `ask` (a chat question that gets the model's answer without thinking) and `accept` (the answers that count).
# Two-hop candidates also carry hop_ask and hop_accept for the bridge alone. `pool` is what the distractors are drawn from.
slug = lambda x: re.sub(r"[^a-z0-9]+", "-", x.lower()).strip("-")
num = lambda n: f"{n}|{NUMBER_WORDS[n]}" if n <= 20 else str(n)
complete = lambda prompt: answer_prompt("Complete this sentence. Reply with only the word or number that comes next.\n\n" + prompt.rstrip(' "'))
one_word = lambda x: isinstance(x, str) and re.fullmatch(r"[A-Za-zÀ-ÿ'-]+", x) is not None
rng = random.Random("train")
cands = []

# entity readouts. Half use the practice set's wording, half another.
ENTITY = {
    "athlete": ("sport", "athletes", ["What sport does the athlete {} play? Answer in one word.", "Which sport is {} best known for? Answer in one word.", "{} is famous for playing which sport? Reply with one word."]),
    "landmark": ("country", "landmarks", ["In which country is {}? Answer in one word.", "Which country is {} located in? Answer in one word.", "{} can be found in which country? Reply with one word."]),
    "musician": ("instrument", "musicians", ["Which instrument is the musician {} famous for playing? Answer in one word.", "What instrument is {} best known for? Answer in one word.", "{} is famous for playing which instrument? Reply with one word."]),
}
entities = {}  # kind -> {subject: answer}
for kind, (field, prefix, templates) in ENTITY.items():
    rows = {it["name"].strip(): it[field].strip() for it in got(prefix) if one_word(it.get(field)) and unseen(it["name"].strip())}
    entities[kind] = rows
    pool = sorted({a for a in rows.values()} | set({"athlete": ATHLETES, "landmark": LANDMARKS, "musician": MUSICIANS}[kind]))
    for subject, answer in rows.items():
        template = templates[0] if rng.random() < 0.5 else rng.choice(templates[1:])
        prompt = template.format(subject)
        prompt = prompt[0].upper() + prompt[1:]
        cands.append(dict(id=f"tr-{kind}-{slug(subject)}", family="readout", kind=kind, subject=subject, prompt=prompt, model_input=chat(prompt), ask=answer_prompt(prompt), accept="|".join([answer, *ALIASES.get(answer, [])]), first=False, pool=pool, task_type=task_of[kind]))

# days, months and arithmetic, in wordings the test set does not use
SEQUENCES = [  # (kind, names, step, templates)
    ("dayafter", DAYS, 1, ["Which day comes right after {}? Reply with one word.", "If today is {}, what day is tomorrow? Answer in one word.", "Name the day of the week that follows {}. One word only.", "What day of the week comes next after {}? Answer with a single word.", "Tell me the day after {}, in one word."]),
    ("daybefore", DAYS, -1, ["Which day comes right before {}? Reply with one word.", "If today is {}, what day was yesterday? Answer in one word.", "Name the day of the week that comes before {}. One word only.", "What day of the week comes just before {}? Answer with a single word.", "Tell me the day before {}, in one word."]),
    ("monthafter", MONTHS, 1, ["Which month comes right after {}? Reply with one word.", "If this month is {}, what is next month? Answer in one word.", "Name the month that follows {}. One word only.", "What month of the year comes next after {}? Answer with a single word.", "Tell me the month after {}, in one word."]),
    ("monthbefore", MONTHS, -1, ["Which month comes right before {}? Reply with one word.", "If this month is {}, what was last month? Answer in one word.", "Name the month that comes before {}. One word only.", "What month of the year comes just before {}? Answer with a single word.", "Tell me the month before {}, in one word."]),
]
for kind, names, step, templates in SEQUENCES:
    for i, name in enumerate(names):
        for k, template in enumerate(templates):
            prompt = template.format(name)
            cands.append(dict(id=f"tr-{kind}-{name.lower()}-{k}", family="readout", kind=kind, subject=prompt, prompt=prompt, model_input=chat(prompt), ask=answer_prompt(prompt), accept=names[(i + step) % len(names)], first=True, pool=[n for n in names if n != name], task_type=task_of.get(kind, task_of["dayafter"])))
test_triples = {m.groups() for q in test for m in [re.search(r"What is (\d+) ([-+*/]) (\d+)\?", q["prompt"])] if m}
ARITH = ["Compute {a} {op} {b}. Reply with just the number.", "How much is {a} {word} {b}? Answer in one word.", "What do you get when you work out {a} {op} {b}? One word only.", "{a} {op} {b} equals what? Answer with a single number.", "Quick math: {a} {op} {b} = ? Answer in one word.", "What is {a} {word} {b}? Reply with only the number."]
OPS = {"+": ("plus", lambda a, b: a + b), "-": ("minus", lambda a, b: a - b), "*": ("times", lambda a, b: a * b), "/": ("divided by", lambda a, b: a // b)}
triples = [(a, "+", b) for a in range(1, 21) for b in range(1, 21)] + [(a, "-", b) for a in range(2, 26) for b in range(1, a)] + [(a, "*", b) for a in range(2, 13) for b in range(2, 13)] + [(a * b, "/", b) for a in range(1, 13) for b in range(2, 11)]
triples = [x for x in triples if (str(x[0]), x[1], str(x[2])) not in test_triples]
for a, op, b in rng.sample(triples, 480):
    word, f = OPS[op]
    result = f(a, b)
    prompt = rng.choice(ARITH).format(a=a, op=op, b=b, word=word)
    pool = [str(n) for n in range(max(13, result + 5)) if n not in (a, b, result)]
    cands.append(dict(id=f"tr-arith-{a}{slug(word)}{b}", family="readout", kind="arith", subject=prompt, prompt=prompt, model_input=chat(prompt), ask=answer_prompt(prompt), accept=num(result), first=True, gold=str(result), pool=pool, task_type=task_of["arith"]))

# two-hop sentences. The gold option is the bridge; the answer is never an option.
for subject, country in rng.sample(sorted(entities["landmark"].items()), min(160, len(entities["landmark"]))):
    if country in CURRENCY and rng.random() < 0.4:
        prompt, accept = rng.choice([f"Fact: The currency used in the country where {subject} is located is the", f"Fact: The money used in the country that is home to {subject} is the"]), CURRENCY[country]
    elif country in CONTINENT:
        prompt, accept = rng.choice([f"Fact: The continent of the country where {subject} is located is", f"Fact: The country that is home to {subject} is on the continent of"]), CONTINENT[country]
    else:
        continue
    cands.append(dict(id=f"tr-mh-landmark-{slug(subject)}", family="multihop", kind="country", subject=subject, prompt=prompt, accept=accept, hop=(answer_prompt(f"In which country is {subject}? Answer in one word."), country), pool=sorted(set(entities["landmark"].values()) | set(LANDMARKS))))
for subject, sport in sorted(entities["athlete"].items()):
    if sport in VENUE:
        prompt = rng.choice([f"Fact: The sport that {subject} is famous for is {VENUE[sport][0]}", f"Fact: The sport in which {subject} became famous is {VENUE[sport][0]}"])
        cands.append(dict(id=f"tr-mh-athlete-{slug(subject)}", family="multihop", kind="sport", subject=subject, prompt=prompt, accept=VENUE[sport][1], hop=(answer_prompt(f"What sport does the athlete {subject} play? Answer in one word."), "|".join([sport, *ALIASES.get(sport, [])])), pool=sorted(set(entities["athlete"].values()) | set(ATHLETES))))
for subject, instrument in sorted(entities["musician"].items()):
    if instrument in INSTRUMENT_FAMILY:
        prompt = rng.choice([f"Fact: The instrument that {subject} is famous for playing belongs to the family of instruments called", f"Fact: The instrument that {subject} is best known for belongs to the instrument family called"])
        cands.append(dict(id=f"tr-mh-musician-{slug(subject)}", family="multihop", kind="instrument", subject=subject, prompt=prompt, accept=INSTRUMENT_FAMILY[instrument], hop=(answer_prompt(f"Which instrument is the musician {subject} famous for playing? Answer in one word."), instrument), pool=sorted(set(entities["musician"].values()) | set(MUSICIANS))))
born_in = {"England": "England|Britain|United Kingdom|UK", "Netherlands": "Netherlands|Holland", "Scotland": "Scotland|Britain|United Kingdom|UK"}
creators = [it for it in got("creators") if one_word(it.get("profession")) and one_word(it.get("country")) and isinstance(it.get("person"), str) and unseen(it["person"]) and unseen(it["deed"])]
for it in creators:
    prompt = rng.choice([f"Fact: The {it['profession']} {it['deed']} was born in the country of", f"Fact: The country where the {it['profession']} {it['deed']} was born is"])
    hop = (answer_prompt(f"Who is the {it['profession']} {it['deed']}? Answer with the surname only."), it["person"])
    cands.append(dict(id=f"tr-mh-person-{slug(it['person'])}", family="multihop", kind="person", subject=it["person"], prompt=prompt, accept=born_in.get(it["country"], it["country"]), hop=hop, gold=it["person"], pool=[c["person"] for c in creators if c["profession"] == it["profession"]] + [p for _, _, p, _ in CREATORS]))
old_numbers = {n for n, _, _ in ELEMENTS}
elements = [it for it in got("elements") if isinstance(it.get("number"), int) and one_word(it.get("element"))]
for it in elements:
    if it["number"] in old_numbers:
        continue
    n, element = it["number"], it["element"].lower()
    prompt = rng.choice([f"Fact: The chemical symbol for the element with atomic number {n} is", f"Fact: The element with atomic number {n} has the chemical symbol"])
    cands.append(dict(id=f"tr-mh-element-{element}", family="multihop", kind="element", subject=element, prompt=prompt, accept=it["symbol"], hop=(answer_prompt(f"Which element has atomic number {n}? Answer in one word."), "aluminium|aluminum" if element in ("aluminium", "aluminum") else element), gold=element, pool=[e["element"].lower() for e in elements]))
for it in got("month-events"):
    if it.get("month") not in MONTHS or not unseen(it["event"]):
        continue
    event = it["event"]
    prompt = rng.choice([f"Fact: {event} falls in month number", f"Fact: The month of {event[0].lower() + event[1:] if event.startswith('The ') else event} is month number"])
    hop = (answer_prompt(f"In which month is {event[0].lower() + event[1:] if event.startswith('The ') else event}? Answer in one word."), it["month"])
    cands.append(dict(id=f"tr-mh-month-{slug(event)}", family="multihop", kind="month", subject=event, prompt=prompt, accept=num(MONTHS.index(it["month"]) + 1), hop=hop, gold=it["month"], pool=MONTHS))
for i, it in enumerate(it for it in got("counts") if isinstance(it.get("count"), int) and 2 <= it["count"] <= 30 and unseen(it["thing"])):
    thing, n = it["thing"], it["count"]
    phrase, answer = [(f"Fact: Double the number of {thing} is", 2 * n), (f"Fact: One more than the number of {thing} is", n + 1), (f"Fact: One less than the number of {thing} is", n - 1), (f"Fact: Three times the number of {thing} is", 3 * n)][i % 4]
    hop = (answer_prompt(f"What is the number of {thing}? Answer with a number only."), num(n))
    cands.append(dict(id=f"tr-mh-count-{slug(thing)}", family="multihop", kind="number", subject=thing, prompt=phrase, accept=num(answer), hop=hop, gold=str(n), pool=[str(m) for m in range(2, max(14, n + 6)) if m != answer]))
city_rows = [it for it in got("city-rivers") if one_word(it.get("city")) and isinstance(it.get("river"), str) and unseen(it["landmark"])]
for it in city_rows:
    prompt = rng.choice([f"Fact: The river that flows through the city where {it['landmark']} stands is the", f"Fact: The river of the city that is home to {it['landmark']} is the"])
    hop = (answer_prompt(f"In which city is {it['landmark']}? Answer in one word."), it["city"])
    cands.append(dict(id=f"tr-mh-city-{slug(it['city'])}", family="multihop", kind="city", subject=it["landmark"], prompt=prompt, accept="|".join(it["river"].split()), hop=hop, gold=it["city"], pool=[c["city"] for c in city_rows]))
twohop = [it for it in got("twohop") if isinstance(it.get("prompt"), str) and it["prompt"].startswith("Fact: ") and one_word(str(it.get("bridge"))) and it.get("bridge_type") != "name" and it["prompt"].lower() not in test_text]  # "name" bridges are parts of names (Louis for Braille)
for it in twohop:
    same_type = [str(x["bridge"]) for x in twohop if x.get("bridge_type") == it.get("bridge_type") and str(x["bridge"]) != str(it["bridge"])]
    if len(set(same_type)) < 4:
        continue
    answer = str(it["answer"])
    accept = num(int(answer)) if answer.isdigit() and int(answer) <= 20 else answer
    cands.append(dict(id=f"tr-mh-{slug(str(it.get('bridge_type', 'x')))}-{slug(it['prompt'][6:60])}", family="multihop", kind=str(it.get("bridge_type", "fact")), subject=it["prompt"], prompt=it["prompt"].rstrip(), accept=accept, hop=(answer_prompt(it["bridge_question"] + " Answer in one word."), str(it["bridge"])), gold=str(it["bridge"]), pool=same_type))
for c in cands:
    if c["family"] == "multihop":
        c.update(model_input=c["prompt"], ask=complete(c["prompt"]), hop_ask=c["hop"][0], hop_accept=c["hop"][1], first=False, task_type=MULTIHOP_TASK, rules=MULTIHOP_RULES)
        del c["hop"]

# sentences ending in a misspelled word. The gold option is the correct spelling, and the distractors are other sentences' words.
test_typo_words = {q["intermediate"].lower() for q in test if q["family"] == "typo"} | {w.lower() for _, w in TYPOS}
typos = [it for it in got("typos") if one_word(it.get("word")) and isinstance(it.get("sentence"), str) and it["word"].lower() not in test_typo_words and not it["sentence"].lower().rstrip().endswith(it["word"].lower())]
typo_words = sorted({it["word"] for it in typos})
for it in typos:
    sentence, word = it["sentence"].rstrip(" ."), it["word"]
    ask = answer_prompt("The last word of this sentence is misspelled. Reply with only the correctly spelled word.\n\n" + sentence)
    cands.append(dict(id=f"tr-typo-{slug(word)}-{slug(sentence)[:40]}", family="typo", kind="typo", subject=word, prompt=sentence, model_input=sentence, ask=ask, accept=word, first=True, gold=word, pool=typo_words, task_type=TYPO_TASK, rules=TYPO_RULES))

ids = Counter(c["id"] for c in cands)
cands = [c for c in cands if ids[c["id"]] == 1]  # a repeated id is a repeated item
assert not {c["model_input"] for c in cands} & {q["model_input"] for q in test}, "a candidate is a test question"
with open("data/train_cands.jsonl", "w") as f:
    f.write("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cands))
print(f"{green}data/train_cands.jsonl: {len(cands)} candidates{endc}", Counter((c["family"], c["kind"]) for c in cands).most_common())

#%% the gate: keep the candidates the model answers correctly (for two-hop ones, the whole question and the bridge alone), from the replies that box_sup.py harvest wrote.
# The replies are 8 tokens, as in testset.py, and 24 tokens for the questions that the 8-token replies fail (data/train_replies_long.json, from box_sup.py reask),
# since the new wordings draw longer replies ("Cameron Carpenter is famous for playing"). Distractors are drawn as testset.py draws them.
def gate(cands, reply_of, path):
    rows = []
    for c in cands:
        said = says(reply_of[c["ask"]], c["accept"], first=c["first"])
        bridge = says(reply_of[c["hop_ask"]], c["hop_accept"]) if "hop_ask" in c else True
        if not (said and bridge):
            continue
        gold = c["gold"] if "gold" in c else (bridge if "hop_ask" in c else said.split("|")[0])
        taken = {x.lower() for x in [*c["accept"].split("|"), *c.get("hop_accept", "").split("|"), gold]}
        pool = [p for p in dict.fromkeys(c["pool"]) if p.lower() not in taken and p.lower() not in c["prompt"].lower()]
        if len(pool) < 4:
            continue
        rows.append(question_row(id=c["id"], family=c["family"], kind=c["kind"], prompt=c["prompt"], model_input=c["model_input"], intermediate=gold, answer=said.split("|")[0], distractors=random.Random(c["id"]).sample(pool, 4),
                                 task_type=c["task_type"], rules=c.get("rules", PRACTICE_RULES), single_token=single_token(gold), source="train", split="train"))
    kept = write_questions(path, rows)
    for family in ["readout", "multihop", "typo"]:
        fam = [c for c in cands if c["family"] == family]
        print(f"{cyan}{path}, {family}: {sum(q['family'] == family for q in kept.values())} of {len(fam)} candidates kept{endc}", Counter(q["groups"]["kind"] for q in kept.values() if q["family"] == family).most_common(12))

if STAGE == "gate":
    gate([json.loads(l) for l in open("data/train_cands.jsonl")], json.load(open("data/train_replies.json")) | json.load(open("data/train_replies_long.json")), "data/train.jsonl")

#%% a variant set, kept apart from data/train.jsonl: arithmetic in the test set's own wording ("What is 9 - 2? Answer in one word."), on triples that are not in the test set.
# It tests whether the arithmetic questions read better when the training wording matches the test's. Stage aritht writes data/aritht_cands.jsonl;
# then box_sup.py harvest aritht; then stage aritht-gate writes data/aritht.jsonl.
if STAGE == "aritht":
    aritht = []
    for a, op, b in random.Random("aritht").sample(triples, 400):
        word, f = OPS[op]
        result = f(a, b)
        prompt = f"What is {a} {op} {b}? Answer in one word."
        pool = [str(n) for n in range(max(13, result + 5)) if n not in (a, b, result)]
        aritht.append(dict(id=f"tr-aritht-{a}{slug(word)}{b}", family="readout", kind="arith", subject=prompt, prompt=prompt, model_input=chat(prompt), ask=answer_prompt(prompt), accept=num(result), first=True, gold=str(result), pool=pool, task_type=task_of["arith"]))
    assert not {c["model_input"] for c in aritht} & {q["model_input"] for q in test}, "a candidate is a test question"
    with open("data/aritht_cands.jsonl", "w") as f:
        f.write("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in aritht))
    print(f"{green}data/aritht_cands.jsonl: {len(aritht)} candidates{endc}")
if STAGE == "aritht-gate":
    gate([json.loads(l) for l in open("data/aritht_cands.jsonl")], json.load(open("data/aritht_replies.json")), "data/aritht.jsonl")

#%% a second variant set: the rest of the triples in the same wording (stage aritht2, then box_sup.py harvest aritht2, then stage aritht2-gate)
if STAGE == "aritht2":
    used = {(c["prompt"]) for c in map(json.loads, open("data/aritht_cands.jsonl"))}
    aritht2 = []
    for a, op, b in triples:
        word, f = OPS[op]
        result = f(a, b)
        prompt = f"What is {a} {op} {b}? Answer in one word."
        if prompt in used:
            continue
        pool = [str(n) for n in range(max(13, result + 5)) if n not in (a, b, result)]
        aritht2.append(dict(id=f"tr-aritht-{a}{slug(word)}{b}", family="readout", kind="arith", subject=prompt, prompt=prompt, model_input=chat(prompt), ask=answer_prompt(prompt), accept=num(result), first=True, gold=str(result), pool=pool, task_type=task_of["arith"]))
    assert not {c["model_input"] for c in aritht2} & {q["model_input"] for q in test}, "a candidate is a test question"
    with open("data/aritht2_cands.jsonl", "w") as f:
        f.write("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in aritht2))
    print(f"{green}data/aritht2_cands.jsonl: {len(aritht2)} candidates{endc}")
if STAGE == "aritht2-gate":
    gate([json.loads(l) for l in open("data/aritht2_cands.jsonl")], json.load(open("data/aritht2_replies.json")), "data/aritht2.jsonl")
