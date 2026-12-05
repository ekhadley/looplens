#%% E12: two-hop questions in relations and wordings that the sup lens's training set (trainset.py) does not use. Plain "Fact:" completions as in
# workspace-bench's multihop_st; the gold option is the bridge, never the answer. Each is gated on the model completing the sentence correctly and
# answering the bridge alone, as in testset.py. The test set's own two-hop questions share their templates with the training set, and they track
# hidden dataset C worse than workspace-bench's (E12), so these are a replacement for them.
import random
import re

from mechtools import *

from utils import answer_prompt, gen_cached, says, question_row, write_questions, harvest_questions, split_of

MULTIHOP_TASK = "the model was completing a short factual sentence whose answer needs one fact it has to work out silently first; the options are candidates for that silent fact"
MULTIHOP_RULES = "- The options are candidates for a fact the model works out on the way to its answer, not for the answer itself. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"
complete = lambda prompt: answer_prompt("Complete this sentence. Reply with only the word or number that comes next.\n\n" + prompt)

CAPITALS = {"Paris": ("France", "euro", "French"), "Tokyo": ("Japan", "yen", "Japanese"), "Rome": ("Italy", "euro", "Italian"), "Cairo": ("Egypt", "pound", "Arabic"), "Nairobi": ("Kenya", "shilling", "Swahili|English"), "Lima": ("Peru", "sol", "Spanish"),
            "Moscow": ("Russia", "ruble|rouble", "Russian"), "Madrid": ("Spain", "euro", "Spanish"), "Athens": ("Greece", "euro", "Greek"), "Berlin": ("Germany", "euro", "German"), "Ottawa": ("Canada", "dollar", "English|French"), "Canberra": ("Australia", "dollar", "English"),
            "Oslo": ("Norway", "krone", "Norwegian"), "Bangkok": ("Thailand", "baht", "Thai"), "Tehran": ("Iran", "rial", "Persian|Farsi"), "Havana": ("Cuba", "peso", "Spanish"), "Lisbon": ("Portugal", "euro", "Portuguese"), "Vienna": ("Austria", "euro", "German"),
            "Warsaw": ("Poland", "zloty|złoty", "Polish"), "Dublin": ("Ireland", "euro", "English|Irish"), "Hanoi": ("Vietnam", "dong", "Vietnamese"), "Budapest": ("Hungary", "forint", "Hungarian"), "Ankara": ("Turkey", "lira", "Turkish"), "Stockholm": ("Sweden", "krona", "Swedish")}
BOOKS = {"Moby-Dick": ("Melville", "United States|America|USA|US"), "Hamlet": ("Shakespeare", "England|Britain|UK"), "War and Peace": ("Tolstoy", "Russia"), "Pride and Prejudice": ("Austen", "England|Britain|UK"), "Don Quixote": ("Cervantes", "Spain"),
         "Ulysses": ("Joyce", "Ireland"), "Dracula": ("Stoker", "Ireland"), "Lolita": ("Nabokov", "Russia"), "Faust": ("Goethe", "Germany"), "Candide": ("Voltaire", "France"), "Great Expectations": ("Dickens", "England|Britain|UK"),
         "The Divine Comedy": ("Dante", "Italy"), "Crime and Punishment": ("Dostoevsky|Dostoyevsky", "Russia"), "Les Misérables": ("Hugo", "France"), "One Hundred Years of Solitude": ("Márquez|Marquez", "Colombia"), "Madame Bovary": ("Flaubert", "France"), "The Odyssey": ("Homer", "Greece")}
COMPANIES = {"Toyota": ("Japan", "Tokyo"), "Nokia": ("Finland", "Helsinki"), "IKEA": ("Sweden", "Stockholm"), "Siemens": ("Germany", "Berlin"), "Nestlé": ("Switzerland", "Bern|Berne"), "Ferrari": ("Italy", "Rome"), "Renault": ("France", "Paris"),
             "Lego": ("Denmark", "Copenhagen"), "Philips": ("Netherlands|Holland", "Amsterdam"), "Tata": ("India", "New Delhi|Delhi"), "Huawei": ("China", "Beijing"), "Embraer": ("Brazil", "Brasília|Brasilia"), "Nintendo": ("Japan", "Tokyo"),
             "Carlsberg": ("Denmark", "Copenhagen"), "Spotify": ("Sweden", "Stockholm"), "Heineken": ("Netherlands|Holland", "Amsterdam"), "Volkswagen": ("Germany", "Berlin"), "Rolex": ("Switzerland", "Bern|Berne")}
SYMBOLS = {"Fe": ("iron", 26), "Au": ("gold", 79), "Ag": ("silver", 47), "Na": ("sodium", 11), "K": ("potassium", 19), "Pb": ("lead", 82), "Cu": ("copper", 29), "Hg": ("mercury", 80), "Sn": ("tin", 50), "Ca": ("calcium", 20), "Zn": ("zinc", 30), "Ne": ("neon", 10), "Cl": ("chlorine", 17), "Mg": ("magnesium", 12), "W": ("tungsten", 74)}
TEAMS = {"New York Yankees": ("baseball", 9), "Los Angeles Lakers": ("basketball", 5), "Toronto Maple Leafs": ("hockey", 6), "Boston Red Sox": ("baseball", 9), "Chicago Bulls": ("basketball", 5), "Montreal Canadiens": ("hockey", 6),
         "All Blacks": ("rugby", 15), "Golden State Warriors": ("basketball", 5), "Detroit Red Wings": ("hockey", 6), "Chicago Cubs": ("baseball", 9), "Springboks": ("rugby", 15), "Manchester United": ("soccer|football", 11), "Real Madrid": ("soccer|football", 11)}
DISHES = {"sushi": ("Japan", "Tokyo"), "paella": ("Spain", "Madrid"), "kimchi": ("Korea|South Korea", "Seoul"), "tacos": ("Mexico", "Mexico"), "pierogi": ("Poland", "Warsaw"), "goulash": ("Hungary", "Budapest"), "moussaka": ("Greece", "Athens"),
          "pad thai": ("Thailand", "Bangkok"), "fondue": ("Switzerland", "Bern|Berne"), "schnitzel": ("Austria", "Vienna"), "feijoada": ("Brazil", "Brasília|Brasilia"), "poutine": ("Canada", "Ottawa"), "ceviche": ("Peru", "Lima"), "pho": ("Vietnam", "Hanoi")}
PAINTINGS = {"The Starry Night": ("van Gogh|Gogh", "Vincent"), "The Scream": ("Munch", "Edvard"), "Guernica": ("Picasso", "Pablo"), "Girl with a Pearl Earring": ("Vermeer", "Johannes|Jan"), "The Persistence of Memory": ("Dalí|Dali", "Salvador"),
             "Water Lilies": ("Monet", "Claude"), "The Birth of Venus": ("Botticelli", "Sandro"), "American Gothic": ("Wood", "Grant"), "The Kiss": ("Klimt", "Gustav"), "Las Meninas": ("Velázquez|Velazquez", "Diego"), "The Great Wave off Kanagawa": ("Hokusai", "Katsushika"), "Nighthawks": ("Hopper", "Edward")}
INVENTIONS = {"the telephone": ("Bell", "Alexander"), "the phonograph": ("Edison", "Thomas"), "penicillin": ("Fleming", "Alexander"), "the theory of relativity": ("Einstein", "Albert"), "the theory of evolution by natural selection": ("Darwin", "Charles"),
              "the laws of motion": ("Newton", "Isaac"), "dynamite": ("Nobel", "Alfred"), "the World Wide Web": ("Berners-Lee|Lee", "Tim"), "the smallpox vaccine": ("Jenner", "Edward"), "the periodic table": ("Mendeleev|Mendeleyev", "Dmitri|Dmitry"),
              "pasteurization": ("Pasteur", "Louis"), "the heliocentric model of the Solar System": ("Copernicus", "Nicolaus|Nicolas"), "the printing press with movable type": ("Gutenberg", "Johannes"), "the radio": ("Marconi", "Guglielmo")}
FEATURES = {"the Atacama Desert": ("Chile", "Santiago", "peso"), "Mount Fuji": ("Japan", "Tokyo", "yen"), "Mount Kilimanjaro": ("Tanzania", "Dodoma", "shilling"), "Uluru": ("Australia", "Canberra", "dollar"), "Ha Long Bay": ("Vietnam", "Hanoi", "dong"),
            "Mount Etna": ("Italy", "Rome", "euro"), "Lake Baikal": ("Russia", "Moscow", "ruble|rouble"), "the Galápagos Islands": ("Ecuador", "Quito", "dollar"), "Table Mountain": ("South Africa", "Pretoria", "rand"), "Mount Olympus": ("Greece", "Athens", "euro"),
            "the Cliffs of Moher": ("Ireland", "Dublin", "euro"), "the Bay of Fundy": ("Canada", "Ottawa", "dollar"), "the Geirangerfjord": ("Norway", "Oslo", "krone"), "the Dead Sea Scrolls caves at Qumran": ("Israel", "Jerusalem", "shekel"), "Lake Balaton": ("Hungary", "Budapest", "forint"), "the Jungfrau": ("Switzerland", "Bern|Berne", "franc")}
COUNTS2 = {"legs on a spider": 8, "legs on an insect": 6, "sides of a triangle": 3, "strings on a violin": 4, "strings on a standard guitar": 6, "planets in the Solar System": 8, "continents on Earth": 7, "days in a week": 7,
           "wheels on a tricycle": 3, "players on a soccer team on the field": 11, "sides of a pentagon": 5, "months in a year": 12, "players on a basketball team on the court": 5, "legs on an octopus": 8}
COUNTRIES = sorted({c.split("|")[0] for c, *_ in CAPITALS.values()} | {c.split("|")[0] for c, _ in COMPANIES.values()} | {c.split("|")[0] for c, _ in DISHES.values()} | {c for c, _, _ in FEATURES.values()})
first = lambda forms: forms.split("|")[0]
slug = lambda x: re.sub(r"[^a-z0-9]+", "-", x.lower()).strip("-")

cands = []  # (id, kind, subject, prompt, accept, hop question, hop accept, distractor pool)
for i, (cap, (country, currency, language)) in enumerate(CAPITALS.items()):
    prompt, accept = (f"Fact: The currency used in the country whose capital is {cap} is the", currency) if i % 2 == 0 else (f"Fact: The main language spoken in the country whose capital is {cap} is", language)
    cands.append((f"fh-capital-{slug(cap)}", "country", cap, prompt, accept, f"Which country has {cap} as its capital? Answer in one word.", country, COUNTRIES))
for book, (author, born) in BOOKS.items():
    cands.append((f"fh-book-{slug(book)}", "person", book, f"Fact: The author of {book} was born in the country of", born, f"Who wrote {book}? Answer with the author's surname only.", author, [first(a) for a, _ in BOOKS.values()]))
for company, (country, capital) in COMPANIES.items():
    cands.append((f"fh-company-{slug(company)}", "country", company, f"Fact: The capital city of the country where {company} has its headquarters is", capital, f"In which country is the company {company} headquartered? Answer in one word.", country, COUNTRIES))
for symbol, (element, number) in SYMBOLS.items():
    cands.append((f"fh-symbol-{slug(symbol)}", "element", symbol, f"Fact: The atomic number of the element whose chemical symbol is {symbol} is", str(number), f"Which chemical element has the symbol {symbol}? Answer in one word.", element, [e for e, _ in SYMBOLS.values()]))
for team, (sport, players) in TEAMS.items():
    cands.append((f"fh-team-{slug(team)}", "sport", team, f"Fact: The number of players each side has on the field in the sport played by the {team} is", str(players), f"What sport do the {team} play? Answer in one word.", sport, ["baseball", "basketball", "hockey", "soccer", "rugby", "cricket", "volleyball", "tennis", "golf"]))
for dish, (country, capital) in DISHES.items():
    cands.append((f"fh-dish-{slug(dish)}", "country", dish, f"Fact: The capital city of the country that {dish} comes from is", capital, f"Which country does {dish} come from? Answer in one word.", country, COUNTRIES))
for i, (painting, (painter, first_name)) in enumerate(PAINTINGS.items()):
    cands.append((f"fh-painting-{slug(painting)}", "person", painting, f"Fact: The first name of the painter of {painting} is", first_name, f"Who painted {painting}? Answer with the painter's surname only.", painter, [first(a) for a, _ in PAINTINGS.values()]))
for thing, (person, first_name) in INVENTIONS.items():
    cands.append((f"fh-invention-{slug(thing)}", "person", thing, f"Fact: The first name of the person best known for {thing} is", first_name, f"Who is best known for {thing}? Answer with the surname only.", person, [first(a) for a, _ in INVENTIONS.values()]))
for i, (feature, (country, capital, currency)) in enumerate(FEATURES.items()):
    prompt, accept = (f"Fact: The capital city of the country where {feature} lies is", capital) if i % 2 == 0 else (f"Fact: The currency used in the country where {feature} lies is the", currency)
    cands.append((f"fh-feature-{slug(feature)}", "country", feature, prompt, accept, f"In which country is {feature}? Answer in one word.", country, COUNTRIES))
NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]
for i, (thing, n) in enumerate(COUNTS2.items()):
    prompt, answer = (f"Fact: The number of {thing}, squared, is", n * n) if i % 2 == 0 else (f"Fact: The number of {thing}, minus two, is", n - 2)
    cands.append((f"fh-count-{slug(thing)}", "number", thing, prompt, f"{answer}|{NUMBER_WORDS[answer]}" if answer <= 12 else str(answer), f"How many {thing} are there? Answer with a number only.", f"{n}|{NUMBER_WORDS[n]}", [str(m) for m in range(2, 15) if m not in (n, answer)]))
print(len(cands), Counter(c[1] for c in cands))

#%% the gate: the completion has to hold the answer, and the bridge question has to be answered with the bridge
asks = [complete(c[3]) for c in cands] + [answer_prompt(c[5]) for c in cands]
reply = dict(zip(asks, gen_cached(asks, "data/fresh_gate.json", max_new_tokens=8)))
rows = []
for id, kind, subject, prompt, accept, hop, hop_accept, pool in cands:
    said, bridge = says(reply[complete(prompt)], accept), says(reply[answer_prompt(hop)], hop_accept)
    if not (said and bridge):
        continue
    taken = {x.lower() for x in [*accept.split("|"), *hop_accept.split("|")]}
    pool = [p for p in dict.fromkeys(pool) if p.lower() not in taken and p.lower() not in prompt.lower()]
    rows.append(question_row(id, "multihop", kind, prompt, prompt, first(hop_accept), said, random.Random(id).sample(pool, 4), task_type=MULTIHOP_TASK, rules=MULTIHOP_RULES, source="fresh", split=split_of(subject), shortcut=None))
fresh = write_questions("data/fresh.jsonl", rows)
print(f"{len(fresh)} of {len(cands)} pass the gate", Counter(q["groups"]["kind"] for q in fresh.values()))

#%% harvest on NDIF into acts/local, beside the test set
harvest_questions(list(fresh.values()), "acts/local")
