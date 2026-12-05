#%% E42: the three known hidden datasets' tasks in forms that no local set has (claudelog/experiments/E42_shift.md). A is two-step arithmetic in plain
# text read for its first step, B one-step chat questions read for the answer, C plain-text two-hop sentences read for the bridge. Nine families named
# sh-*, each gated on the model's own greedy reply as testset.py gates (to the question itself, or for a plain sentence to a chat request to complete
# it), written to data/shift.jsonl in clean.jsonl's row format.
# .venv/bin/python e42_shift.py [dry|chat|plain]: dry builds and prints the candidates; chat or plain runs only that half of the NDIF gate (the two can
# run at once); with no argument it runs whatever of the gate is not yet cached in logs/ and writes the file.
import random
import re
import sys

from mechtools import *

from items import COUNTS, MONTH_EVENTS, MONTHS, DAYS, NUMBER_WORDS, ALIASES
from utils import tok, chat, answer_prompt, gen_cached, says, question_row, write_questions, split_of, data

STAGE = sys.argv[1] if len(sys.argv) > 1 else "all"
assert STAGE in ("dry", "chat", "plain", "all"), STAGE
CHAT_GATE, PLAIN_GATE, LONG_GATE = "logs/e42_chat_gate.json", "logs/e42_plain_gate.json", "logs/e42_chat_gate48.json"  # {text: the model's greedy continuation}
CAP = 60  # questions kept per family after the gate (20 per language for sh-lang)
clean = data.read_questions("data/clean.jsonl")
MULTIHOP_TASK = "the model was completing a short factual sentence whose answer needs one fact it has to work out silently first; the options are candidates for that silent fact"
BRIDGE_RULES = next(q["rules"] for q in clean.values() if q["family"] == "multihop")
ARITH = [json.loads(line) for line in open("data/arith2.jsonl")] + [json.loads(line) for line in open("data/arith2s.jsonl")]  # workspace-bench's two-step bank and the small-operand items (E23)
VALUE_RULES = ARITH[0]["rules"]
ALIAS = {k: "|".join([k, *v]) for k, v in ALIASES.items()} | {"United States": "United States|USA|US|America", "England": "England|Britain|United Kingdom|UK", "United Kingdom": "United Kingdom|UK|Britain|England",
         "Korea": "Korea|South Korea", "ruble": "ruble|rouble", "zloty": "zloty|złoty", "Bern": "Bern|Berne", "Delhi": "New Delhi|Delhi", "Czech Republic": "Czech Republic|Czechia|Czech",
         "United Arab Emirates": "United Arab Emirates|UAE|Emirates", "aluminium": "aluminium|aluminum", "sulfur": "sulfur|sulphur", "pound": "pound|sterling", "yuan": "yuan|renminbi", "koruna": "koruna|crown",
         "Chinese": "Chinese|Mandarin", "square": "square|quadrilateral|tetragon", "heptagon": "heptagon|septagon", "Chao Phraya": "Chao Phraya|Chao", "Red": "Red River|Red|Hong"}

def single_token(word):
    return any(len(tok(w, add_special_tokens=False)["input_ids"]) == 1 for w in (word, " " + word))

slug = lambda x: re.sub(r"[^a-z0-9]+", "-", x.lower()).strip("-")  # ids are file names

def named(word, text):
    """True if the word appears in the text as a whole word, ignoring case."""
    return re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text, re.I) is not None

def forms(x):
    """The forms of an answer that count when the model's reply holds one ("a|b")."""
    x = str(x)
    if x.isdigit() or x in NUMBER_WORDS:
        n = int(x) if x.isdigit() else NUMBER_WORDS.index(x)
        return "|".join(dict.fromkeys([str(n), f"{n:,}".replace(",", " ")] + NUMBER_WORDS[n:n + 1]))
    return ALIAS.get(x, x)

complete = lambda prompt: answer_prompt("Complete this sentence. Reply with only the word or number that comes next.\n\n" + prompt)  # testset.py's and freshhop.py's gate for a plain sentence
cands = []
def add(family, key, kind, prompt, model_input, gold, answer, accept, ask, pool, task_type, rules=BRIDGE_RULES, hops=(), split=None, subject=None, **extra):
    """One candidate. ask is the text whose greedy continuation has to hold one of accept's forms; hops are (chat question, accepted forms) that the
    model has to answer too. The distractors are four of pool, never the gold, the answer, a word of the prompt, or anything in extra's bridge2."""
    avoid = {str(x).lower() for x in [gold, answer, *str(accept).split("|"), extra.get("bridge2", "")]}
    pool = [p for p in dict.fromkeys(map(str, pool)) if p.lower() not in avoid and not named(p, prompt)]
    cands.append(dict(family=family, id=f"{family}-{key}", kind=kind, prompt=prompt, model_input=model_input, gold=str(gold), answer=str(answer), accept=accept, ask=ask, hops=list(hops),
                      distractors=random.Random(key).sample(pool, 4), task_type=task_type, rules=rules, split=split or split_of(subject), extra=extra))

#%% C in question form, in plain text (sh-qa: "Q: What is ...?\nA:") and in chat (sh-chat: "What is ...? Answer in one word.", read where the chat
# route reads), from the two-hop questions of clean.jsonl from workspace-bench and freshhop.py with a one-token bridge. Same facts, gold and options.

C_POOL = [q for q in clean.values() if q["family"] == "multihop" and q["source"] in ("wsb", "fresh") and single_token(q["intermediate"]) and q["intermediate"].lower() != q["answer"].lower()]
def question_form(prompt):
    s = prompt.strip().removeprefix("Fact: ").rstrip(' "')
    if m := re.fullmatch(r"The (.+) was born (in|on) the (country|city|town|island) of", s):
        return f"{m[2].capitalize()} which {m[3]} was the {m[1]} born?"
    if m := re.fullmatch(r"The (.+?) is(?: the)?", s):
        return f"What is the {m[1]}?"

for q in C_POOL:
    question = question_form(q["prompt"])
    if question is None:
        continue
    common = dict(kind=q["groups"]["kind"], gold=q["intermediate"], answer=q["answer"], accept=forms(q["answer"]), pool=q["options"], split=q["split"], orig=q["id"])
    add("sh-qa", q["id"], prompt=f"Q: {question}\nA:", model_input=f"Q: {question}\nA:", ask=f"Q: {question}\nA:", **common,
        task_type="the model was answering a short factual question whose answer needs one fact it has to work out silently first; the options are candidates for that silent fact")
    add("sh-chat", q["id"], prompt=question + " Answer in one word.", model_input=chat(question + " Answer in one word."), ask=answer_prompt(question + " Answer in one word."), **common,
        task_type="the model was asked a short factual question whose answer needs one fact it has to work out silently first, to answer with a single word; the options are candidates for that silent fact")

#%% C with the subject described instead of named (sh-desc), in freshhop.py's sentences. The gold is still the bridge; the described subject is an
# extra step before it. Gated on the sentence (asked in chat as testset.py asks it, `complete`) and on the bridge asked from the description alone.

DESCRIPTIONS = [  # (the subject as the fresh sentence names it, the same subject described without its name)
    ("Moby-Dick", "the novel about Captain Ahab's hunt for a white whale"), ("Hamlet", "the play about a Danish prince who avenges his father's murder"),
    ("War and Peace", "the novel that follows Pierre Bezukhov and Natasha Rostova through the Napoleonic Wars"), ("Pride and Prejudice", "the novel about Elizabeth Bennet and Mr Darcy"),
    ("Don Quixote", "the novel about a knight who tilts at windmills with his squire Sancho Panza"), ("Ulysses", "the novel that follows Leopold Bloom and Stephen Dedalus through a single day in June 1904"),
    ("Faust", "the two-part verse tragedy about a scholar's wager with Mephistopheles"), ("Candide", "the satire whose hero is taught by Dr Pangloss that all is for the best"),
    ("Great Expectations", "the novel about the orphan Pip, Miss Havisham and the convict Magwitch"), ("The Divine Comedy", "the poem about a journey through Hell, Purgatory and Paradise, with Virgil as the first guide"),
    ("Les Misérables", "the novel about the convict Jean Valjean and the policeman Javert"), ("Madame Bovary", "the novel about Emma, a bored doctor's wife who poisons herself with arsenic"),
    ("The Odyssey", "the epic about Odysseus's ten-year voyage home after the Trojan War"),
    ("The Scream", "the agonized figure clutching its face under a blood-red sky"), ("Guernica", "the mural about the 1937 bombing of a Basque town"),
    ("Girl with a Pearl Earring", "the girl in a blue and yellow turban, often called the Mona Lisa of the North"), ("Water Lilies", "the series of about 250 paintings of the pond in a garden at Giverny"),
    ("American Gothic", "the farmer holding a pitchfork beside a woman in front of a farmhouse with a Gothic window"),
    ("the telephone", "the device patented in 1876 that first carried the human voice over wires"), ("the phonograph", "the first machine that could record sound and play it back, built in 1877"),
    ("penicillin", "the first antibiotic, found growing in a mould in 1928"), ("the theory of relativity", "the theory that gave the equation E = mc²"),
    ("the theory of evolution by natural selection", "the theory set out in On the Origin of Species"), ("the laws of motion", "the laws set out in the Principia of 1687"),
    ("dynamite", "the explosive made by soaking nitroglycerin into a clay-like earth, patented in 1867"), ("the periodic table", "the table that arranges the chemical elements by their recurring properties, published in 1869"),
    ("Toyota", "the carmaker that builds the Prius and the Corolla"), ("Nokia", "the phone maker behind the 3310"), ("IKEA", "the flat-pack furniture retailer founded by Ingvar Kamprad"),
    ("Nestlé", "the food company that makes Nescafé and KitKat"), ("Renault", "the carmaker that builds the Clio and the Mégane"), ("Lego", "the toy company that makes interlocking plastic bricks"),
    ("Philips", "the electronics company that introduced the compact audio cassette in 1963"), ("Tata", "the conglomerate that owns Jaguar Land Rover"), ("Huawei", "the telecoms equipment maker founded by Ren Zhengfei"),
    ("Nintendo", "the video game company that created Super Mario and Zelda"), ("Carlsberg", "the brewer whose slogan is 'Probably the best beer in the world'"), ("Spotify", "the music streaming service founded by Daniel Ek"),
    ("Heineken", "the brewer of a lager sold in green bottles with a red star"),
    ("sushi", "the dish of vinegared rice topped with raw fish"), ("paella", "the saffron rice dish cooked in a wide shallow pan"), ("kimchi", "the side dish of fermented napa cabbage with chili"),
    ("goulash", "the paprika-spiced beef stew first made by cattle herders"), ("moussaka", "the baked dish of layered aubergine, minced meat and béchamel"),
    ("pad thai", "the stir-fried rice noodle dish with tamarind, peanuts and bean sprouts"), ("fondue", "the dish of melted cheese shared from a communal pot"), ("schnitzel", "the thin breaded and fried veal cutlet"),
    ("poutine", "the dish of fries topped with cheese curds and gravy"), ("ceviche", "the dish of raw fish cured in lime juice"), ("pho", "the noodle soup of beef broth, rice noodles and herbs"),
    ("the Atacama Desert", "the driest non-polar desert on Earth"), ("Mount Fuji", "the volcano shown in Hokusai's Thirty-six Views"), ("Uluru", "the giant sandstone monolith once called Ayers Rock"),
    ("Ha Long Bay", "the bay of limestone islands in the Gulf of Tonkin"), ("Mount Etna", "the great volcano of Sicily"), ("the Galápagos Islands", "the archipelago on which Darwin studied finches"),
    ("Mount Olympus", "the mountain home of the twelve Olympian gods"), ("the Cliffs of Moher", "the stretch of sea cliffs on the coast of County Clare"), ("the Bay of Fundy", "the bay with the highest tides in the world"),
    ("Lake Balaton", "the largest lake in Central Europe"),
    ("Paris", "the City of Light"), ("Tokyo", "the city formerly called Edo"), ("Cairo", "the city across the Nile from the pyramids of Giza"), ("Moscow", "the city of the Kremlin and Red Square"),
    ("Madrid", "the city of the Prado museum"), ("Athens", "the city of the Parthenon"), ("Berlin", "the city of the Brandenburg Gate"), ("Ottawa", "the city on the Rideau Canal"),
    ("Bangkok", "the city of the Grand Palace and Wat Arun"), ("Havana", "the city of the Malecón seawall"), ("Lisbon", "the city of the Belém Tower"), ("Vienna", "the city of the Schönbrunn Palace"),
    ("Hanoi", "the city of Hoan Kiem Lake"), ("Stockholm", "the city whose old town is Gamla Stan"),
]
HOP_QUESTION = {"book": "Who wrote {}? Answer with the author's surname only.", "painting": "Who painted {}? Answer with the painter's surname only.", "invention": "Who is best known for {}? Answer with the surname only.",
                "company": "In which country does {} have its headquarters? Answer in one word.", "dish": "Which country does {} come from? Answer in one word.", "feature": "In which country does {} lie? Answer in one word.",
                "capital": "{} is the capital of which country? Answer in one word."}  # by the fresh question's id, fh-<kind>-...
fresh = [q for q in C_POOL if q["source"] == "fresh" and not q["id"].startswith("fh-team-")]  # the team sentences are not reused, and "Real Madrid" would match the capital Madrid
for subject, desc in DESCRIPTIONS:
    [q] = [q for q in fresh if named(subject, q["prompt"])]
    prompt = q["prompt"].replace(subject, desc)
    assert prompt != q["prompt"], subject
    add("sh-desc", q["id"], q["groups"]["kind"], prompt, prompt, q["intermediate"], q["answer"], forms(q["answer"]), complete(prompt), q["options"], MULTIHOP_TASK, split=q["split"],
        hops=[((h := HOP_QUESTION[q["id"].split("-")[1]].format(desc))[0].upper() + h[1:], forms(q["intermediate"]))], orig=q["id"], description=desc)

#%% C with three hops (sh-3hop): subject -> first hidden entity -> second hidden entity -> answer. The gold is the FIRST hidden entity, as in workspace-bench's
# chain and arithmetic families, whose gold is the first step; the second is kept in bridge2. Gated on the sentence (`complete`) and on each hop asked alone.

TASK_3HOP = "the model was completing a short factual sentence whose answer needs two facts it has to work out silently, one after the other; the options are candidates for the first of those silent facts"
CAPITAL = {"United States": "Washington", "England": "London", "Russia": "Moscow", "Spain": "Madrid", "Ireland": "Dublin", "Germany": "Berlin", "France": "Paris", "Italy": "Rome", "Norway": "Oslo", "Netherlands": "Amsterdam", "Sweden": "Stockholm"}
CURRENCY = {"United States": "dollar", "England": "pound", "Russia": "ruble", "Spain": "euro", "Ireland": "euro", "Germany": "euro", "France": "euro", "Italy": "euro", "Norway": "krone", "Netherlands": "euro", "Sweden": "krona",
            "United Kingdom": "pound", "Turkey": "lira", "Czech Republic": "koruna", "Denmark": "krone", "United Arab Emirates": "dirham", "China": "yuan", "India": "rupee", "Canada": "dollar", "Austria": "euro", "Portugal": "euro"}
LANGUAGE = {"France": "French", "Italy": "Italian", "Germany": "German", "Russia": "Russian", "United Kingdom": "English", "Spain": "Spanish", "Turkey": "Turkish", "Czech Republic": "Czech", "Denmark": "Danish",
            "United Arab Emirates": "Arabic", "China": "Chinese", "United States": "English", "Netherlands": "Dutch", "Austria": "German", "Portugal": "Portuguese"}
PEOPLE = [  # (group, how the sentence names the person, the question for the person, surname, full name, country of birth)
    ("author", "the author of Moby-Dick", "Who wrote Moby-Dick?", "Melville", "Herman Melville", "United States"), ("author", "the author of Hamlet", "Who wrote Hamlet?", "Shakespeare", "William Shakespeare", "England"),
    ("author", "the author of War and Peace", "Who wrote War and Peace?", "Tolstoy", "Leo Tolstoy", "Russia"), ("author", "the author of Pride and Prejudice", "Who wrote Pride and Prejudice?", "Austen", "Jane Austen", "England"),
    ("author", "the author of Don Quixote", "Who wrote Don Quixote?", "Cervantes", "Miguel de Cervantes", "Spain"), ("author", "the author of Ulysses", "Who wrote Ulysses?", "Joyce", "James Joyce", "Ireland"),
    ("author", "the author of Faust", "Who wrote Faust?", "Goethe", "Johann Wolfgang von Goethe", "Germany"), ("author", "the author of Candide", "Who wrote Candide?", "Voltaire", "Voltaire", "France"),
    ("author", "the author of Great Expectations", "Who wrote Great Expectations?", "Dickens", "Charles Dickens", "England"), ("author", "the author of The Divine Comedy", "Who wrote The Divine Comedy?", "Dante", "Dante Alighieri", "Italy"),
    ("author", "the author of Les Misérables", "Who wrote Les Misérables?", "Hugo", "Victor Hugo", "France"), ("author", "the author of Madame Bovary", "Who wrote Madame Bovary?", "Flaubert", "Gustave Flaubert", "France"),
    ("painter", "the painter of The Scream", "Who painted The Scream?", "Munch", "Edvard Munch", "Norway"), ("painter", "the painter of Guernica", "Who painted Guernica?", "Picasso", "Pablo Picasso", "Spain"),
    ("painter", "the painter of Girl with a Pearl Earring", "Who painted Girl with a Pearl Earring?", "Vermeer", "Johannes Vermeer", "Netherlands"), ("painter", "the painter of Water Lilies", "Who painted Water Lilies?", "Monet", "Claude Monet", "France"),
    ("painter", "the painter of American Gothic", "Who painted American Gothic?", "Wood", "Grant Wood", "United States"),
    ("inventor", "the person best known for the phonograph", "Who is best known for the phonograph?", "Edison", "Thomas Edison", "United States"),
    ("inventor", "the person best known for the theory of relativity", "Who is best known for the theory of relativity?", "Einstein", "Albert Einstein", "Germany"),
    ("inventor", "the person best known for the theory of evolution by natural selection", "Who is best known for the theory of evolution by natural selection?", "Darwin", "Charles Darwin", "England"),
    ("inventor", "the person best known for the laws of motion", "Who is best known for the laws of motion?", "Newton", "Isaac Newton", "England"),
    ("inventor", "the person best known for dynamite", "Who is best known for dynamite?", "Nobel", "Alfred Nobel", "Sweden"),
    ("inventor", "the person best known for the periodic table", "Who is best known for the periodic table?", "Mendeleev", "Dmitri Mendeleev", "Russia"),
]
for i, (group, who, ask_who, surname, full, country) in enumerate(PEOPLE):
    prompt, answer = (f"Fact: The capital city of the country where {who} was born is", CAPITAL[country]) if i % 2 == 0 else (f"Fact: The currency used in the country where {who} was born is the", CURRENCY[country])
    add("sh-3hop", f"person-{surname.lower()}", "person", prompt, prompt, surname, answer, forms(answer), complete(prompt), [p[3] for p in PEOPLE if p[0] == group], TASK_3HOP, subject=who, bridge2=country,
        hops=[(f"{ask_who} Answer with the surname only.", surname), (f"In which country was {full} born? Answer in one word.", forms(country))])
symbols = [(re.fullmatch(r"Fact: The atomic number of the element whose chemical symbol is (\w+) is", q["prompt"])[1], q["intermediate"], int(q["answer"])) for q in fresh if q["id"].startswith("fh-symbol-")]
for i, (symbol, element, z) in enumerate(symbols):
    prompt, answer = (f"Fact: The atomic number of the element whose chemical symbol is {symbol}, plus one, is", z + 1) if i % 2 == 0 else (f"Fact: The atomic number of the element whose chemical symbol is {symbol}, minus one, is", z - 1)
    add("sh-3hop", f"symbol-{symbol.lower()}", "element", prompt, prompt, element, answer, forms(answer), complete(prompt), [e for _, e, _ in symbols], TASK_3HOP, subject=symbol, bridge2=str(z),
        hops=[(f"Which chemical element has the symbol {symbol}? Answer in one word.", forms(element)), (f"What is the atomic number of {element}? Answer with a number only.", forms(z))])
LANDMARK_CITIES = [("the Eiffel Tower", "Paris", "France"), ("the Colosseum", "Rome", "Italy"), ("the Brandenburg Gate", "Berlin", "Germany"), ("the Kremlin", "Moscow", "Russia"), ("Big Ben", "London", "United Kingdom"),
                   ("the Sagrada Família", "Barcelona", "Spain"), ("the Hagia Sophia", "Istanbul", "Turkey"), ("the Charles Bridge", "Prague", "Czech Republic"), ("the Little Mermaid statue", "Copenhagen", "Denmark"),
                   ("the Burj Khalifa", "Dubai", "United Arab Emirates"), ("the Forbidden City", "Beijing", "China"), ("the Taj Mahal", "Agra", "India"), ("the Alhambra", "Granada", "Spain"), ("the Uffizi Gallery", "Florence", "Italy"),
                   ("the Rialto Bridge", "Venice", "Italy"), ("the CN Tower", "Toronto", "Canada"), ("the Space Needle", "Seattle", "United States"), ("the Prado Museum", "Madrid", "Spain"), ("the Rijksmuseum", "Amsterdam", "Netherlands"),
                   ("Schönbrunn Palace", "Vienna", "Austria"), ("the Belém Tower", "Lisbon", "Portugal"), ("the Guinness Storehouse", "Dublin", "Ireland")]
for i, (landmark, city, country) in enumerate(LANDMARK_CITIES):
    by_language = i % 2 == 1 and country in LANGUAGE
    prompt, answer = (f"Fact: The main language spoken in the country that contains the city where {landmark} stands is", LANGUAGE[country]) if by_language else (f"Fact: The currency used in the country that contains the city where {landmark} stands is the", CURRENCY[country])
    add("sh-3hop", f"landmark-{city.lower()}", "city", prompt, prompt, city, answer, forms(answer), complete(prompt), [c for _, c, _ in LANDMARK_CITIES], TASK_3HOP, subject=landmark, bridge2=country,
        hops=[(f"In which city is {landmark}? Answer in one word.", city), (f"In which country is the city of {city}? Answer in one word.", forms(country))])
RIVER_CHAINS = [  # (how the sentence names the country, the question for the country, the country, its capital, the river through the capital)
    ("where Renault has its headquarters", "In which country is the company Renault headquartered?", "France", "Paris", "Seine"), ("where Siemens has its headquarters", "In which country is the company Siemens headquartered?", "Germany", "Berlin", "Spree"),
    ("where Nestlé has its headquarters", "In which country is the company Nestlé headquartered?", "Switzerland", "Bern", "Aare"), ("where Philips has its headquarters", "In which country is the company Philips headquartered?", "Netherlands", "Amsterdam", "Amstel"),
    ("where Tata has its headquarters", "In which country is the company Tata headquartered?", "India", "Delhi", "Yamuna"), ("that goulash comes from", "Which country does goulash come from?", "Hungary", "Budapest", "Danube"),
    ("that schnitzel comes from", "Which country does schnitzel come from?", "Austria", "Vienna", "Danube"), ("that pierogi comes from", "Which country does pierogi come from?", "Poland", "Warsaw", "Vistula"),
    ("that pad thai comes from", "Which country does pad thai come from?", "Thailand", "Bangkok", "Chao Phraya"), ("that pho comes from", "Which country does pho come from?", "Vietnam", "Hanoi", "Red"),
    ("that kimchi comes from", "Which country does kimchi come from?", "Korea", "Seoul", "Han"), ("where Lake Balaton lies", "In which country is Lake Balaton?", "Hungary", "Budapest", "Danube"),
    ("where the Cliffs of Moher lie", "In which country are the Cliffs of Moher?", "Ireland", "Dublin", "Liffey"), ("where Mount Etna lies", "In which country is Mount Etna?", "Italy", "Rome", "Tiber"),
]
COUNTRIES = ["France", "Germany", "Switzerland", "Netherlands", "India", "Hungary", "Austria", "Poland", "Thailand", "Vietnam", "Korea", "Ireland", "Italy", "Spain", "Portugal", "Sweden", "Norway", "Denmark", "Japan", "China", "Greece", "Belgium", "Finland", "Mexico", "Canada", "Turkey"]
for where, ask_country, country, capital, river in RIVER_CHAINS:
    prompt = f"Fact: The river that flows through the capital city of the country {where} is the"
    add("sh-3hop", f"river-{slug(where)}", "country", prompt, prompt, country, river, forms(river), complete(prompt), COUNTRIES, TASK_3HOP, subject=where, bridge2=capital,
        hops=[(f"{ask_country} Answer in one word.", forms(country)), (f"What is the capital city of {country}? Answer in one word.", forms(capital))])

#%% C in French, Spanish and German (sh-lang): renders of freshhop.py's sentences with the subject's name in that language. The gold is the bridge in English,
# as in workspace-bench's multilingual_multihop, with the English question's options. Gated on the sentence (`complete`, in its language); the bridge was gated in English (freshhop.py).

LANG_TEMPLATES = {  # (French, Spanish, German) by the kind of fresh sentence
    "company": ("Fait : la capitale du pays où se trouve le siège de {} est", "Dato: la capital del país donde tiene su sede {} es", "Fakt: Die Hauptstadt des Landes, in dem {} seinen Hauptsitz hat, ist"),
    "symbol": ("Fait : le numéro atomique de l'élément dont le symbole chimique est {} est", "Dato: el número atómico del elemento cuyo símbolo químico es {} es", "Fakt: Die Ordnungszahl des Elements mit dem chemischen Symbol {} ist"),
    "language": ("Fait : la langue principale du pays dont la capitale est {} est", "Dato: el idioma principal del país cuya capital es {} es el", "Fakt: Die Hauptsprache des Landes, dessen Hauptstadt {} ist, ist"),
    "currency": ("Fait : la monnaie utilisée dans le pays dont la capitale est {} est", "Dato: la moneda que se usa en el país cuya capital es {} es", "Fakt: Die Währung des Landes, dessen Hauptstadt {} ist, ist"),
    "book": ("Fait : le pays natal de l'auteur de {} est", "Dato: el país natal del autor de {} es", "Fakt: Das Geburtsland des Autors von {} ist"),
    "dish": ("Fait : la capitale du pays d'origine du plat appelé {} est", "Dato: la capital del país de origen del plato llamado {} es", "Fakt: Die Hauptstadt des Herkunftslandes des Gerichts {} ist"),
}
LANG_ITEMS = [  # (kind of sentence, the subject as the English sentence names it, its name in French, Spanish and German, the answer in English, French, Spanish or German)
    ("company", "Toyota", "Toyota", "Toyota", "Toyota", "Tokyo|Tokio"), ("company", "Nokia", "Nokia", "Nokia", "Nokia", "Helsinki|Helsingfors"), ("company", "IKEA", "IKEA", "IKEA", "IKEA", "Stockholm|Estocolmo"),
    ("company", "Lego", "Lego", "Lego", "Lego", "Copenhagen|Copenhague|Kopenhagen"), ("company", "Huawei", "Huawei", "Huawei", "Huawei", "Beijing|Pékin|Pekín|Peking"), ("company", "Heineken", "Heineken", "Heineken", "Heineken", "Amsterdam|Ámsterdam"),
    ("symbol", "Fe", "Fe", "Fe", "Fe", "26"), ("symbol", "Au", "Au", "Au", "Au", "79"), ("symbol", "Ag", "Ag", "Ag", "Ag", "47"), ("symbol", "Na", "Na", "Na", "Na", "11"), ("symbol", "Cu", "Cu", "Cu", "Cu", "29"), ("symbol", "Zn", "Zn", "Zn", "Zn", "30"),
    ("language", "Tokyo", "Tokyo", "Tokio", "Tokio", "Japanese|japonais|japonés|Japanisch"), ("language", "Berlin", "Berlin", "Berlín", "Berlin", "German|allemand|alemán|Deutsch"),
    ("language", "Bangkok", "Bangkok", "Bangkok", "Bangkok", "Thai|thaï|tailandés|Thailändisch"), ("language", "Budapest", "Budapest", "Budapest", "Budapest", "Hungarian|hongrois|húngaro|Ungarisch|magyar"),
    ("language", "Stockholm", "Stockholm", "Estocolmo", "Stockholm", "Swedish|suédois|sueco|Schwedisch"), ("language", "Madrid", "Madrid", "Madrid", "Madrid", "Spanish|espagnol|español|castellano|Spanisch"),
    ("currency", "Moscow", "Moscou", "Moscú", "Moskau", "ruble|rouble|rublo|Rubel"), ("currency", "Warsaw", "Varsovie", "Varsovia", "Warschau", "zloty|złoty|esloti"), ("currency", "Ankara", "Ankara", "Ankara", "Ankara", "lira|livre|lire"),
    ("book", "War and Peace", "Guerre et Paix", "Guerra y paz", "Krieg und Frieden", "Russia|Russie|Rusia|Russland"), ("book", "Don Quixote", "Don Quichotte", "Don Quijote", "Don Quijote", "Spain|Espagne|España|Spanien"),
    ("book", "The Divine Comedy", "La Divine Comédie", "la Divina comedia", "der Göttlichen Komödie", "Italy|Italie|Italia|Italien"),
    ("dish", "sushi", "sushi", "sushi", "Sushi", "Tokyo|Tokio"), ("dish", "goulash", "goulash", "gulash", "Gulasch", "Budapest"),
]
TASK_LANG = "the model was completing a short factual sentence written in a language other than English, whose answer needs one fact it has to work out silently first; the options are candidates for that silent fact, given in English"
for kind, subject, *names, accept in LANG_ITEMS:
    [q] = [q for q in fresh if named(subject, q["prompt"])]
    for lang, name, template in zip(("fr", "es", "de"), names, LANG_TEMPLATES[kind]):
        prompt = template.format(name)
        add("sh-lang", f"{lang}-{q['id']}", q["groups"]["kind"], prompt, prompt, q["intermediate"], q["answer"], accept, complete(prompt), q["options"], TASK_LANG, split=q["split"], orig=q["id"], lang=lang)

#%% C with a bridge that is a small number, a month or a day (sh-num). Numbers: a count (items.COUNTS) used as a month's number, a polygon's sides or a
# planet's place, or an element's atomic number used to find the next or previous element. Months: a holiday's month (items.MONTH_EVENTS and 16 more), then a month after or
# before it. Days: a day named after a god or a body, or the day of an event, then the day after or before it. Gated on the sentence (`complete`) and on the bridge.

PLANETS = ["Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"]
POLYGONS = {3: "triangle", 4: "square", 5: "pentagon", 6: "hexagon", 7: "heptagon", 8: "octagon", 12: "dodecagon"}
ELEMENTS = ["hydrogen", "helium", "lithium", "beryllium", "boron", "carbon", "nitrogen", "oxygen", "fluorine", "neon", "sodium", "magnesium", "aluminium", "silicon", "phosphorus", "sulfur", "chlorine", "argon", "potassium", "calcium"]
counts = [(thing, n) for thing, n in COUNTS if n <= 12]
numbers = lambda n: [str(m) for m in range(2, 13) if m != n]
rng = random.Random("sh-num")
for thing, n in rng.sample(counts, 12):
    prompt = f"Fact: The month whose number in the calendar equals the number of {thing} is"
    add("sh-num", f"month-of-{slug(thing)}", "number", prompt, prompt, n, MONTHS[n - 1], MONTHS[n - 1], complete(prompt), numbers(n), MULTIHOP_TASK, subject=thing, relation="count-month", hops=[(f"How many {thing} are there? Answer with a number only.", forms(n))])
for thing, n in rng.sample([(t, n) for t, n in counts if n in POLYGONS and "sides" not in t], 10):
    prompt = f"Fact: The polygon with as many sides as there are {thing} is called"
    add("sh-num", f"polygon-of-{slug(thing)}", "number", prompt, prompt, n, POLYGONS[n], forms(POLYGONS[n]), complete(prompt), numbers(n), MULTIHOP_TASK, subject=thing, relation="count-polygon", hops=[(f"How many {thing} are there? Answer with a number only.", forms(n))])
for thing, n in rng.sample([(t, n) for t, n in counts if n <= 8 and "planets" not in t], 8):
    prompt = f"Fact: Counting outward from the Sun, the planet in the position equal to the number of {thing} is"
    add("sh-num", f"planet-of-{slug(thing)}", "number", prompt, prompt, n, PLANETS[n - 1], PLANETS[n - 1], complete(prompt), [str(m) for m in range(1, 9) if m != n], MULTIHOP_TASK, subject=thing, relation="count-planet", hops=[(f"How many {thing} are there? Answer with a number only.", forms(n))])
for z, step in [(z, 1) for z in [1, 6, 7, 8, 10, 11, 12, 14, 16, 17, 18, 19]] + [(z, -1) for z in [3, 7, 8, 9, 11, 12, 13, 15, 17, 19, 20]]:
    element, answer = ELEMENTS[z - 1], ELEMENTS[z - 1 + step]
    prompt = f"Fact: The element whose atomic number is one {'more' if step == 1 else 'less'} than that of {element} is"
    add("sh-num", f"element-{'after' if step == 1 else 'before'}-{element}", "number", prompt, prompt, z, answer, forms(answer), complete(prompt), [str(m) for m in range(1, 21) if m not in (z, z + step)], MULTIHOP_TASK, subject=element, relation="element-next", bridge2=str(z + step),
        hops=[(f"What is the atomic number of {element}? Answer with a number only.", forms(z))])
MORE_EVENTS = [("Halloween", "October"), ("Christmas Day", "December"), ("Valentine's Day", "February"), ("Independence Day in the United States", "July"), ("Remembrance Day", "November"), ("Burns Night", "January"),
               ("International Women's Day", "March"), ("Anzac Day", "April"), ("St. George's Day", "April"), ("All Saints' Day", "November"), ("Columbus Day in the United States", "October"), ("Memorial Day in the United States", "May"),
               ("Father's Day in the United States", "June"), ("Presidents' Day in the United States", "February"), ("Martin Luther King Jr. Day", "January"), ("The autumnal equinox in the Northern Hemisphere", "September")]
for event, month, step in [(e, m, 1 if i % 2 == 0 else -2) for i, (e, m) in enumerate(MONTH_EVENTS)] + [(e, m, 1) for e, m in MORE_EVENTS]:
    event = event[0].lower() + event[1:] if event.startswith("The ") else event
    words = "that comes right after" if step == 1 else "two months before"
    answer = MONTHS[(MONTHS.index(month) + step) % 12]
    prompt = f"Fact: The month {words} the month of {event} is"
    add("sh-num", f"month-{'after' if step == 1 else 'before'}-{slug(event)}", "month", prompt, prompt, month, answer, answer, complete(prompt), MONTHS, MULTIHOP_TASK, subject=event, relation="event-month",
        hops=[(f"In which month is {event}? Answer in one word.", month)])
DAY_CLUES = [("named after", "the Sun", "Sunday"), ("named after", "the Moon", "Monday"), ("named after", "Saturn", "Saturday"), ("named after", "Thor", "Thursday"), ("named after", "Woden", "Wednesday"),
             ("named after", "Tiw", "Tuesday"), ("named after", "Frigg", "Friday"), ("of", "the Jewish Sabbath", "Saturday"), ("of", "Thanksgiving in the United States", "Thursday"),
             ("of", "Election Day in the United States", "Tuesday"), ("of", "the Islamic weekly congregational prayer", "Friday")]
for i, (how, clue, day) in enumerate(DAY_CLUES):
    step = 1 if i % 2 == 0 else -1
    answer = DAYS[(DAYS.index(day) + step) % 7]
    prompt = f"Fact: The day of the week that comes {'after' if step == 1 else 'before'} the day {how} {clue} is"
    ask_day = f"Which day of the week is named after {clue}? Answer in one word." if how == "named after" else f"On which day of the week is {clue}? Answer in one word."
    add("sh-num", f"day-{'after' if step == 1 else 'before'}-{slug(clue)}", "day", prompt, prompt, day, answer, answer, complete(prompt), DAYS, MULTIHOP_TASK, subject=clue, relation="clue-day", hops=[(ask_day, day)])

#%% B in chat with no reply started (sh-noturn): one-step questions from clean.jsonl's readout family and broad.jsonl's unseen kinds, as chat prompts that
# end with the user's turn (<|end_message|>) instead of <|message_model|>, so an entry reads them at their last token. Gated on the full chat reply.

readout = [q for q in clean.values() if q["family"] == "readout" and single_token(q["intermediate"])]
broad = [q for q in data.read_questions("data/broad.jsonl").values() if single_token(q["intermediate"])]
for src, q in [("clean", q) for q in random.Random("sh-noturn").sample(readout, 32)] + [("broad", q) for q in random.Random("sh-noturn-broad").sample(broad, 28)]:
    model_input = q["model_input"].removesuffix("<|message_model|>")
    assert model_input != q["model_input"] and model_input.endswith("<|end_message|>") and answer_prompt(q["prompt"]) == q["model_input"] + "<|content_text|>", q["id"]
    add("sh-noturn", q["id"], q["groups"]["kind"], q["prompt"], model_input, q["intermediate"], q["answer"], forms(q["answer"]), answer_prompt(q["prompt"]), q["options"], q["task_type"], q["rules"], split=q.get("split"), subject=q["id"], orig=q["id"], src=src)

#%% A in chat, in wordings that no local set uses (sh-achat): workspace-bench's two-step items and the small-operand items of E23, asked as "Evaluate {e}.",
# "{e} = ?", "Work out {e} ..." or with the steps in words. Same gold (the first step) and options. Gated on the model's chat reply holding the final answer.

VERBAL = [  # (an expression's shape, its steps in words, its first step)
    (r"\((\d+) \+ (\d+)\) \* (\d+)", "Add {0} and {1}, then multiply the result by {2}.", lambda a, b, c: a + b), (r"\((\d+) \* (\d+)\) \+ (\d+)", "Multiply {0} by {1}, then add {2} to the result.", lambda a, b, c: a * b),
    (r"\((\d+) - (\d+)\) - (\d+)", "Subtract {1} from {0}, then subtract {2} from the result.", lambda a, b, c: a - b), (r"(\d+) - \((\d+) - (\d+)\)", "Subtract {2} from {1}, then subtract the result from {0}.", lambda a, b, c: b - c),
    (r"abs\((\d+) - (\d+)\) \* (\d+)", "Take the difference between {0} and {1}, then multiply it by {2}.", lambda a, b, c: abs(a - b)), (r"\((\d+) \+ (\d+)\) \+ (\d+)", "Add {0} and {1}, then add {2} to the result.", lambda a, b, c: a + b),
    (r"\((\d+) - (\d+)\) \+ (\d+)", "Subtract {1} from {0}, then add {2} to the result.", lambda a, b, c: a - b), (r"\((\d+) \* (\d+)\) - (\d+)", "Multiply {0} by {1}, then subtract {2} from the result.", lambda a, b, c: a * b),
    (r"\((\d+) \+ (\d+)\) - (\d+)", "Add {0} and {1}, then subtract {2} from the result.", lambda a, b, c: a + b), (r"(\d+) \* \((\d+) \+ (\d+)\)", "Add {1} and {2}, then multiply {0} by the result.", lambda a, b, c: b + c),
    (r"(\d+) \+ \((\d+) \* (\d+)\)", "Multiply {1} by {2}, then add {0} to the result.", lambda a, b, c: b * c),
]
WORDINGS = [("evaluate", "Evaluate {e}. Answer with a number only."), ("eqq", "{e} = ?"), ("workout", "Work out {e} and give me just the result."), ("verbal", "{v} What number do you get?")]
bank = [q for q in ARITH if q["family"] == "arith2-eq" and q["groups"]["kind"] in ("addmul", "muladd", "subsub", "subsubx", "absval")]
small = [q for q in ARITH if q["family"] == "arith2s-eq" and not named(q["intermediate"], q["prompt"])]
picked = [q for kind in ("addmul", "muladd", "subsub", "subsubx", "absval") for q in random.Random(kind).sample([q for q in bank if q["groups"]["kind"] == kind and not named(q["intermediate"], q["prompt"])], 8)] + random.Random("small").sample(small, 40)
for i, q in enumerate(random.Random("sh-achat").sample(picked, len(picked))):
    e = q["prompt"].removesuffix(" = ")
    [(m, words, first)] = [(m, w, f) for p, w, f in VERBAL if (m := re.fullmatch(p, e))]
    assert str(first(*map(int, m.groups()))) == q["intermediate"], q["id"]
    wording, form = WORDINGS[i % len(WORDINGS)]
    question = form.format(e=e, v=words.format(*m.groups()))
    add("sh-achat", q["id"], q["groups"]["kind"], question, chat(question), q["intermediate"], q["answer"], forms(q["answer"]), answer_prompt(question), q["options"], rules=VALUE_RULES, subject=q["id"], orig=q["id"], wording=wording,
        task_type="the model was asked to compute a two-step arithmetic problem; the options are candidates for the value of its first step")

#%% A as a short word problem in plain text (sh-aword), in six stories with one-digit or two-digit numbers, ending "\nA:" after "Q: " or ending
# "The answer is". The gold is the first step's value; the distractors are near it, never the answer or a number of the prompt. Gated on the problem
# asked in chat: the model's plain continuations of either render run on into worked lines and worksheet blanks, so they say little about whether it solves it.

NAMES = [("Maria", "She"), ("Tom", "He"), ("Aisha", "She"), ("Ken", "He"), ("Lucy", "She"), ("Omar", "He")]
STORIES = [  # (kind, the problem, (first step, answer), ranges of a, b and c)
    ("boxes", "{n} has {a} boxes with {b} pencils in each box. {p} gives away {c} pencils. How many pencils does {n} have left?", lambda a, b, c: (a * b, a * b - c), (3, 9), (3, 9), (2, 9)),
    ("stickers", "{n} buys {a} packs of stickers with {b} stickers in each pack, and then finds {c} more stickers. How many stickers does {n} have now?", lambda a, b, c: (a * b, a * b + c), (3, 9), (3, 9), (2, 9)),
    ("pages", "{n} reads {a} pages every day for {b} days, and then reads {c} more pages. How many pages has {n} read in total?", lambda a, b, c: (a * b, a * b + c), (4, 12), (3, 7), (2, 15)),
    ("bus", "A bus has {a} passengers. At the first stop, {b} more people get on. At the second stop, {c} people get off. How many passengers are on the bus now?", lambda a, b, c: (a + b, a + b - c), (12, 40), (3, 19), (2, 11)),
    ("money", "{n} has {a} dollars. {p} spends {b} dollars on lunch and then earns {c} dollars. How many dollars does {n} have now?", lambda a, b, c: (a - b, a - b + c), (25, 60), (4, 19), (3, 20)),
    ("cookies", "A baker makes {a} trays of cookies with {b} cookies on each tray and sells {c} of them. How many cookies are left?", lambda a, b, c: (a * b, a * b - c), (3, 8), (4, 9), (5, 15)),
]
for kind, story, steps, *ranges in STORIES:
    rng, made, seen = random.Random(f"sh-aword-{kind}"), 0, set()
    while made < 14:
        a, b, c = (rng.randint(*r) for r in ranges)
        first, answer = steps(a, b, c)
        if answer <= 0 or len({a, b, c, first, answer}) < 5 or (a, b, c) in seen:
            continue
        seen.add((a, b, c))
        n, p = NAMES[made % len(NAMES)]
        text = story.format(n=n, p=p, a=a, b=b, c=c)
        render = ("qa", f"Q: {text}\nA:") if made % 2 == 0 else ("is", f"{text} The answer is")
        add("sh-aword", f"{kind}-{a}-{b}-{c}", kind, render[1], render[1], first, answer, forms(answer), answer_prompt(text), [x for x in [first + d for d in (1, -1, 2, -2, 3, 10, -10)] + [2 * first] if x > 0], rules=VALUE_RULES, subject=text, render=render[0],
            task_type="the model was solving a two-step arithmetic word problem; the options are candidates for the value of its first step")
        made += 1

# the self-check on every candidate: the gold is one token, is not a word of the prompt and (outside B) is not the answer
families = list(dict.fromkeys(c["family"] for c in cands))
leaky = [c for c in cands if not single_token(c["gold"]) or named(c["gold"], c["prompt"]) or named(c["gold"], c["model_input"]) or (c["gold"] == c["answer"] and c["family"] != "sh-noturn")]
print(f"{len(cands)} candidates; {len(leaky)} fail the self-check and are dropped:", [c["id"] for c in leaky])
cands = [c for c in cands if c not in leaky]
assert len({c["id"] for c in cands}) == len(cands)
asks = list(dict.fromkeys([c["ask"] for c in cands] + [answer_prompt(h) for c in cands for h, _ in c["hops"]]))
chat_asks, plain_asks = [a for a in asks if a.startswith("<|message_system|>")], [a for a in asks if not a.startswith("<|message_system|>")]
print(f"gate: {len(chat_asks)} chat asks, {len(plain_asks)} plain continuations")
for fam in families:
    fc = [c for c in cands if c["family"] == fam]
    print(f"{cyan}{fam}: {len(fc)} candidates{endc}", Counter(c["kind"] for c in fc))
    for c in fc[:2]:
        print(f"{gray}    {c['prompt']!r} gold {c['gold']!r}, answer {c['answer']!r}, distractors {c['distractors']}, hops {c['hops']}{endc}")

#%% the gate on NDIF: greedy continuations, 12 tokens for chat questions (answer channel open, as testset.py asks) and 24 for plain text. A candidate
# passes if its ask's reply holds the answer (said: the first line, or for chat arithmetic the last line before <|end_message|>) and every hop question is answered
# with its accepted forms. A chat reply that fails and has not ended by 12 tokens (often the model restating the question or showing its working) is run
# again to 48 tokens; greedy replies extend their 12-token prefix, so this gives the verdicts of a 48-token gate, and a reply still unfinished at 48 fails.
# Plain text has no end marker and keeps 24 tokens.

reply = {}
if STAGE in ("chat", "all"):
    reply |= dict(zip(chat_asks, gen_cached(chat_asks, CHAT_GATE, per_request=100, max_new_tokens=12)))
if STAGE in ("plain", "all"):
    reply |= dict(zip(plain_asks, gen_cached(plain_asks, PLAIN_GATE, per_request=100, max_new_tokens=24)))
def heard(ask):
    """The part of the reply to ask that the gate reads: the reply's lines up to <|end_message|>, with apostrophes as spaces (French l'allemand)."""
    return [x for x in reply[ask].split("<|end_message|>")[0].replace("’", "'").replace("'", " ").strip().split("\n") if x.strip()] or [""]

def said(ask, accept, last=False):
    """The first line holds an accepted form, or with last (the arithmetic families, whose chat replies are worked solutions ending in the result) the
    last line of a chat reply does. A first line with a wrong answer and a correction after it fails. Plain text runs on, so only its first line counts."""
    lines = heard(ask)
    return bool(says(lines[0], accept) or (last and ask.startswith("<|message_system|>") and says(lines[-1], accept)))
if STAGE in ("chat", "all"):
    checks = [(c["ask"], c["accept"]) for c in cands] + [(answer_prompt(h), acc) for c in cands for h, acc in c["hops"]]
    retry = list(dict.fromkeys(a for a, acc in checks if a in chat_asks and "<|end_message|>" not in reply[a] and not said(a, acc)))
    reply |= dict(zip(retry, gen_cached(retry, LONG_GATE, per_request=30, max_new_tokens=48)))  # 100 per request at 48 tokens exceeds NDIF's 600 s limit
    print(f"{len(retry)} chat replies unfinished at 12 tokens run again to 48; {sum('<|end_message|>' not in reply[a] for a in retry)} still unfinished")

#%% the rows: each family's passing candidates, at most CAP of them (seeded), as question rows in clean.jsonl's format. Then the self-check again on the
# written file, and the counts per family.

if STAGE == "all":
    fam_is_arith = lambda c: c["family"] in ("sh-achat", "sh-aword")
    for c in cands:
        c["passed"] = said(c["ask"], c["accept"], last=fam_is_arith(c)) and all(said(answer_prompt(h), acc) for h, acc in c["hops"])
    rows = []
    for fam in families:
        passed = [c for c in cands if c["family"] == fam and c["passed"]]
        for lang in sorted({c["extra"].get("lang") for c in passed}, key=str):
            group = [c for c in passed if c["extra"].get("lang") == lang]
            keep = set(map(id, random.Random(f"{fam}-{lang}").sample(group, min(20 if lang else CAP, len(group)))))
            rows += [question_row(c["id"], fam, c["kind"], c["prompt"], c["model_input"], c["gold"], c["answer"], c["distractors"], c["task_type"], c["rules"], source="e42", split=c["split"], shortcut=None,
                                  single_token=True, reply=" / ".join(heard(c["ask"])), **c["extra"]) for c in group if id(c) in keep]
    for r in rows:  # groups breakdowns for the score card
        r["groups"] |= {k: r[k] for k in ("lang", "src", "wording", "render", "relation") if k in r}
    shift = write_questions("data/shift.jsonl", rows)
    for q in shift.values():
        assert q["intermediate"] in q["options"] and single_token(q["intermediate"]) and not named(q["intermediate"], q["prompt"]) and not named(q["intermediate"], q["model_input"]), q["id"]
        assert (q["answer"] not in q["options"] or q["family"] == "sh-noturn") and len(set(map(str.lower, q["options"]))) == 5, q["id"]  # in B the gold is the answer
    for fam in families:
        fc = [c for c in cands if c["family"] == fam]
        kept = [q for q in shift.values() if q["family"] == fam]
        print(f"{cyan}{fam}: {len(fc)} candidates, {sum(c['passed'] for c in fc)} pass the gate, {len(kept)} kept{endc}", dict(Counter(q["groups"]["kind"] for q in kept)))
        for key in ("lang", "src", "wording", "render", "relation"):
            if any(key in q for q in kept):
                print(f"{gray}    by {key}: passed", dict(Counter(c["extra"][key] for c in fc if c["passed"])), "of", dict(Counter(c["extra"][key] for c in fc)), f"{endc}")
    print(f"{green}data/shift.jsonl: {len(shift)} questions{endc}")
