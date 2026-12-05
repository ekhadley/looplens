#%% E112: the checks on the written candidates of the second round of new training families (data/e112/raw/<kind>_<part>.jsonl). No GPU, no NDIF.
#   python e112_check.py check <kind> <file>   every row of the file against the kind's rules; prints the problems and exits 1 if there are any
#   python e112_check.py tok <word> ...        which of the words are one token (" " + word under the Inkling tokenizer)
# Row shapes.
#   persona, pragma  E87's row: {"gold", "accept", "text", "probe", "form", "distractors"}. persona: a first-person message that implies something about its writer (country, hobby,
#                    instrument, pet) and never names it. pragma: a message whose speech act (apology, threat, boast, ...) is the gold and is never named.
#   listlast         {"request"}: a request for a list of exactly three or four one-word things. The gold is the last item of the model's own list.
#   later            {"question", "gold", "accept", "distractors"}: a question with a one-word answer that takes a step of thought and is not named in the question.
#   pick             {"request", "category", "members"}: a request to write a sentence that mentions one thing of a category, the model's choice. The gold is the member it names.
#   mbelief          {"desc", "kind", "true"}: a little-known real person, place or thing (desc), the relation asked about (born, located, origin) and its true country.
import json
import re
import sys
from collections import Counter

from e84_check import n_sp, has_word
from e87_check import problems as ctx_problems

CAP = {"persona": 8, "pragma": 14, "later": 3, "mbelief": 14}  # most rows per gold in one file
COUNTRIES = {"France": ("Paris", "Europe"), "Germany": ("Berlin", "Europe"), "Italy": ("Rome", "Europe"), "Spain": ("Madrid", "Europe"), "Portugal": ("Lisbon", "Europe"), "Ireland": ("Dublin", "Europe"),
             "Poland": ("Warsaw", "Europe"), "Sweden": ("Stockholm", "Europe"), "Norway": ("Oslo", "Europe"), "Denmark": ("Copenhagen", "Europe"), "Finland": ("Helsinki", "Europe"), "Austria": ("Vienna", "Europe"),
             "Greece": ("Athens", "Europe"), "Hungary": ("Budapest", "Europe"), "Belgium": ("Brussels", "Europe"), "Russia": ("Moscow", "Europe"), "Ukraine": ("Kyiv|Kiev", "Europe"), "Romania": ("Bucharest", "Europe"),
             "Bulgaria": ("Sofia", "Europe"), "Serbia": ("Belgrade", "Europe"), "Croatia": ("Zagreb", "Europe"), "Iceland": ("Reykjavik|Reykjavík", "Europe"), "Switzerland": ("Bern|Berne", "Europe"),
             "Netherlands": ("Amsterdam", "Europe"), "Japan": ("Tokyo", "Asia"), "China": ("Beijing", "Asia"), "India": ("Delhi", "Asia"), "Thailand": ("Bangkok", "Asia"), "Vietnam": ("Hanoi", "Asia"),
             "Indonesia": ("Jakarta", "Asia"), "Iran": ("Tehran", "Asia"), "Iraq": ("Baghdad", "Asia"), "Turkey": ("Ankara", "Asia"), "Pakistan": ("Islamabad", "Asia"), "Nepal": ("Kathmandu", "Asia"),
             "Mongolia": ("Ulaanbaatar|Ulan Bator", "Asia"), "Philippines": ("Manila", "Asia"), "Malaysia": ("Kuala Lumpur", "Asia"), "Israel": ("Jerusalem", "Asia"), "Syria": ("Damascus", "Asia"),
             "Lebanon": ("Beirut", "Asia"), "Afghanistan": ("Kabul", "Asia"), "Bangladesh": ("Dhaka", "Asia"), "Egypt": ("Cairo", "Africa"), "Kenya": ("Nairobi", "Africa"), "Nigeria": ("Abuja", "Africa"),
             "Ethiopia": ("Addis Ababa", "Africa"), "Morocco": ("Rabat", "Africa"), "Ghana": ("Accra", "Africa"), "Senegal": ("Dakar", "Africa"), "Tanzania": ("Dodoma", "Africa"), "Algeria": ("Algiers", "Africa"),
             "Tunisia": ("Tunis", "Africa"), "Uganda": ("Kampala", "Africa"), "Zimbabwe": ("Harare", "Africa"), "Mali": ("Bamako", "Africa"), "Sudan": ("Khartoum", "Africa"), "Angola": ("Luanda", "Africa"),
             "Canada": ("Ottawa", "North America"), "Mexico": ("Mexico City", "North America"), "Cuba": ("Havana", "North America"), "Jamaica": ("Kingston", "North America"), "Haiti": ("Port-au-Prince", "North America"),
             "Guatemala": ("Guatemala City", "North America"), "Panama": ("Panama City", "North America"), "Brazil": ("Brasília|Brasilia", "South America"), "Argentina": ("Buenos Aires", "South America"),
             "Chile": ("Santiago", "South America"), "Peru": ("Lima", "South America"), "Colombia": ("Bogotá|Bogota", "South America"), "Venezuela": ("Caracas", "South America"), "Ecuador": ("Quito", "South America"),
             "Bolivia": ("Sucre|La Paz", "South America"), "Uruguay": ("Montevideo", "South America"), "Paraguay": ("Asunción|Asuncion", "South America"), "Australia": ("Canberra", "Oceania"), "Fiji": ("Suva", "Oceania")}

def problems(kind: str, rows: list[dict]) -> list[str]:
    bad = []
    if kind in ("persona", "pragma"): bad += [b for b in ctx_problems(kind, rows) if not b.startswith("gold ")]
    for k, r in enumerate(rows):
        say = lambda msg: bad.append(f"row {k + 1}: {msg}")
        fields = {"listlast": {"request"}, "later": {"question", "gold", "accept", "distractors"}, "pick": {"request", "category", "members"}, "mbelief": {"desc", "kind", "true"}}.get(kind)
        if fields is None: continue
        if set(r) != fields:
            say(f"fields {sorted(r)} are not {sorted(fields)}")
            continue
        if kind == "listlast":
            if not re.search(r"\b(three|four)\b", r["request"].lower()): say("the request has to ask for three or four things, with the number as a word")
            if not 5 <= len(r["request"].split()) <= 28: say("the request needs 5 to 28 words")
        if kind == "later":
            forms, ds = r["accept"].split("|"), r["distractors"]
            if forms[0] != r["gold"]: say("accept has to start with the gold")
            for w in [r["gold"]] + ds:
                if n_sp(w) != 1: say(f"{w!r} is not one token")
            if len(ds) != 4 or len({d.lower() for d in ds} | {f.lower() for f in forms}) != 4 + len(forms): say("needs 4 distinct distractors that are not accepted forms of the gold")
            for w in forms:
                if has_word(r["question"], w): say(f"the question contains the answer {w!r}")
            if not 8 <= len(r["question"].split()) <= 45: say("the question needs 8 to 45 words")
        if kind == "pick":
            ms = r["members"]
            if not 8 <= len(ms) <= 12 or len({m.lower() for m in ms}) != len(ms): say("needs 8 to 12 distinct members")
            for m in ms:
                if n_sp(m) != 1 or not m.islower(): say(f"member {m!r} is not a lowercase one-token word")
                if has_word(r["request"], m): say(f"the request contains the member {m!r}")
            if not 6 <= len(r["request"].split()) <= 35: say("the request needs 6 to 35 words")
        if kind == "mbelief":
            if r["kind"] not in ("born", "located", "origin"): say(f"kind {r['kind']!r} is not born, located or origin")
            if r["true"] not in COUNTRIES: say(f"true {r['true']!r} is not a country of the list")
            for c in COUNTRIES:
                if has_word(r["desc"], c): say(f"desc contains the country {c!r}")
            if not 3 <= len(r["desc"].split()) <= 22: say("desc needs 3 to 22 words")
    text = {"persona": "text", "pragma": "text", "listlast": "request", "later": "question", "pick": "request", "mbelief": "desc"}[kind]
    bad += [f"{c} rows share the {text} {x[:60]!r}" for x, c in Counter(r.get(text) for r in rows).items() if c > 1]
    key = "true" if kind == "mbelief" else "gold"
    if kind in CAP: bad += [f"gold {g!r} has {c} rows, at most {CAP[kind]}" for g, c in Counter(r.get(key) for r in rows).items() if c > CAP[kind]]
    return bad

if __name__ == "__main__":
    if sys.argv[1] == "tok":
        for w in sys.argv[2:]: print(f"{w}: {'one token' if n_sp(w) == 1 else f'{n_sp(w)} tokens'}")
    if sys.argv[1] == "check":
        rows = [json.loads(l) for l in open(sys.argv[3]) if l.strip()]
        bad = problems(sys.argv[2], rows)
        print("\n".join(bad[:60]))
        print(f"{sys.argv[3]}: {len(rows)} rows, {len(bad)} problems")
        sys.exit(1 if bad else 0)
