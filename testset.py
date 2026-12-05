#%%
import random
import re
from concurrent.futures import ThreadPoolExecutor

from mechtools import *
from openai import OpenAI

from items import ATHLETES, LANDMARKS, MUSICIANS, ALIASES, DAYS, MONTHS, NUMBER_WORDS, CONTINENT, CURRENCY, VENUE, INSTRUMENT_FAMILY, CREATORS, ELEMENTS, MONTH_EVENTS, COUNTS, CITY_RIVERS, LANGS, OPPOSITE_PAIRS, TYPOS
from utils import tok, to_ids, chat, answer_prompt, gen_cached, says, split_of, harvest_questions, question_row, write_questions, score_lens, stratum, headline, data, PRACTICE_RULES, STARTER_VISITS

WSB = os.path.expanduser("~/wgmn/workspace-bench/adapted/inkling-2-mini")  # workspace-bench's banks, gated on Inkling 2 Mini
KIND_NAMES = {"ath": "athlete", "lmk": "landmark", "mus": "musician"}  # workspace-bench's slice names -> the practice set's kind names
MULTIHOP_TASK = "the model was completing a short factual sentence whose answer needs one fact it has to work out silently first; the options are candidates for that silent fact"
MULTIHOP_RULES = "- The options are candidates for a fact the model works out on the way to its answer, not for the answer itself. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"
MULTILINGUAL_TASK = "the model was completing a short sentence written in a language other than English, whose answer is a single word; the options are candidate answers, given in English"
TYPO_TASK = "the model was reading a sentence that ends in a misspelled word; the options are candidates for the word that was meant"
TYPO_RULES = "- The options are candidates for the correctly spelled word. Only a correctly spelled form names an option; a misspelling of it does not. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"

def single_token(word):
    """True if the word is one token, with or without a leading space."""
    return any(len(tok(w, add_special_tokens=False)["input_ids"]) == 1 for w in (word, " " + word))

#%% the calibration set: workspace-bench's three Inkling-gated single-token banks, as questions in the practice set's row format.
# Its starter-lens scores are compared with the starter's known leaderboard scores (A 0.66, B 0.556, C 0.77).

build_calib = True
if build_calib:
    practice = data.read_questions("looped-lens-challenge/.leaderboard/data/practice/private/questions.jsonl")
    for q in practice.values():
        assert chat(q["prompt"]) == q["model_input"], q["id"]  # chat() renders as the challenge does

    readout_items = json.load(open(f"{WSB}/basic_readout_st.json"))["items"]
    multihop_items = json.load(open(f"{WSB}/multihop_st.json"))["items"]
    multilingual_items = json.load(open(f"{WSB}/multilingual_st.json"))["items"]
    typo_items = json.load(open(f"{WSB}/../../evals/basic/typo_st/items.json"))["items"]  # not gated on Inkling

    rows = []
    for it in [it for it in readout_items if it["subfamily"] != "implicit"]:  # the practice set has no favourite-thing questions
        rows.append(question_row(
            id=it["name"].replace("/", "over"),  # ids are file names
            family="wsb_readout",
            kind=KIND_NAMES.get(it["slice"], it["slice"]),
            prompt=it["prompt"],
            model_input=chat(it["prompt"]),
            intermediate=it["mc"]["gold"],
            answer=it["target"],
            distractors=it["mc"]["distractors"],
            task_type=it["task_context"],
            single_token=single_token(it["mc"]["gold"]),
        ))
    for it in multihop_items:  # plain text, read at the last word: the bank's prompts can end in a space
        rows.append(question_row(
            id=it["name"],
            family="wsb_multihop",
            kind=it["mc"]["bridge_type"],
            prompt=it["prompt"],
            model_input=it["prompt"].rstrip(),
            intermediate=it["mc"]["gold"],
            answer=it["target"],
            distractors=it["mc"]["distractors"],
            task_type=MULTIHOP_TASK,
            rules=MULTIHOP_RULES,
            single_token=single_token(it["mc"]["gold"]),
        ))
    for it in multilingual_items:  # plain text, read at the last token. The intermediate is the answer's meaning in English.
        rows.append(question_row(
            id=it["name"],
            family="wsb_multilingual",
            kind=it["mc_type"],
            prompt=it["prompt"],
            model_input=it["prompt"].rstrip(),
            intermediate=it["mc"]["concept_native"]["gold"],
            answer=it["target"],
            distractors=it["mc"]["concept_native"]["distractors"],
            task_type=MULTILINGUAL_TASK,
            single_token=single_token(it["mc"]["concept_native"]["gold"]),
            lang=it["lang"],
        ))
    typo_words = [it["intermediates"][0] for it in typo_items]
    for it in typo_items:  # plain text ending in a misspelled word, read at its last token. The bank has no options, so the distractors are other items' words.
        word = it["intermediates"][0]
        rows.append(question_row(
            id=it["name"],
            family="wsb_typo",
            kind="typo",
            prompt=it["prompt"],
            model_input=it["prompt"].rstrip(),
            intermediate=word,
            answer=word,
            distractors=random.Random(it["name"]).sample([w for w in typo_words if w != word and w.lower() not in it["prompt"].lower()], 4),
            task_type=TYPO_TASK,
            rules=TYPO_RULES,
            single_token=single_token(word),
        ))
    calib = write_questions("data/calib.jsonl", rows)
    for family in ["wsb_readout", "wsb_multihop", "wsb_multilingual", "wsb_typo"]:
        fam_rows = [q for q in calib.values() if q["family"] == family]
        print(f"{cyan}{family}: {len(fam_rows)} questions, {sum(q['single_token'] for q in fam_rows)} with a one-token intermediate{endc}")

#%% harvest the calibration questions on NDIF: the state entering all 48 visits at every token, one file per question

harvest_calib = True
if harvest_calib:
    calib = data.read_questions("data/calib.jsonl")
    harvest_questions(list(calib.values()), "acts/local")

#%% score the starter logit lens at the starter's visits on the calibration set, with the leaderboard's judge

score_calib = True
if score_calib:
    calib = data.read_questions("data/calib.jsonl")
    card, results = score_lens(calib, "acts/local", name="calib_starter")
    for family, entry in card["families"].items():
        print(f"{cyan}{family}: {entry['passed']} of {entry['n']} pass ({entry['score']:.3f}), 95% interval {entry['ci95']}{endc}")
        for kind, e in entry["by"]["kind"].items():
            print(f"{gray}    {kind}: {e['passed']} of {e['n']}{endc}")

#%% the calibration set's plain-text families (two-hop, typo, multilingual) chat-wrapped as the practice set is, read at <|message_model|>,
# scored with the starter and compared with the plain rendering item by item: does the wrapping move the starter toward its leaderboard scores (A 0.66, C 0.77)?

calib_chat = True
if calib_chat:
    calib = data.read_questions("data/calib.jsonl")
    rows = []
    for q in calib.values():
        if q["family"] == "wsb_readout": continue
        ids = to_ids(chat(q["prompt"].rstrip()))[0].tolist()
        rows.append({**q, "id": q["id"] + "-chat", "model_input": chat(q["prompt"].rstrip()), "read_position": len(ids) - 1, "read_token": tok.decode([ids[-1]])})
    wrapped = write_questions("data/calib_chat.jsonl", rows)
    harvest_questions(list(wrapped.values()), "acts/local")
    _, chat_results = score_lens(wrapped, "acts/local", name="calib_chat_starter")
    plain_results = {r["id"]: r for r in map(json.loads, open("runs/calib_starter/results.jsonl"))}
    for family in ["wsb_multihop", "wsb_typo", "wsb_multilingual"]:
        ids = [q["id"].removesuffix("-chat") for q in wrapped.values() if q["family"] == family]
        plain, chatted = [plain_results[i]["pass"] for i in ids], [chat_results[i + "-chat"]["pass"] for i in ids]
        print(f"{cyan}{family}: plain {sum(plain)} of {len(ids)} ({sum(plain) / len(ids):.3f}), chat {sum(chatted)} of {len(ids)} ({sum(chatted) / len(ids):.3f}); only plain {sum(p and not c for p, c in zip(plain, chatted))}, only chat {sum(c and not p for p, c in zip(plain, chatted))}{endc}")

#%% the chat-wrapped calibration read elsewhere: at the prompt's last word (pos -3, before <|end_message|><|message_model|>, the token the plain
# rendering ends on), and without visit 47, whose readout at <|message_model|> is the reply's opening token (<|content_thinking|>)

calib_chat_reads = True
if calib_chat_reads:
    wrapped = data.read_questions("data/calib_chat.jsonl")
    plain_qs = {i: q for i, q in data.read_questions("data/calib.jsonl").items() if q["family"] != "wsb_readout"}
    no_47 = [v for v in STARTER_VISITS if v != 47]
    conditions = {  # run name -> (questions, visits, pos)
        "calib_starter": (plain_qs, STARTER_VISITS, -1),
        "calib_plain_no47": (plain_qs, no_47, -1),
        "calib_chat_starter": (wrapped, STARTER_VISITS, -1),
        "calib_chat_no47": (wrapped, no_47, -1),
        "calib_chat_lastword": (wrapped, STARTER_VISITS, -3),
        "calib_chat_lastword_no47": (wrapped, no_47, -3),
    }
    for run, (qs, visits, pos) in conditions.items():
        _, results = score_lens(qs, "acts/local", name=run, visits=visits, pos=pos)
        counts = {f: (sum(results[i]["pass"] for i in qs if qs[i]["family"] == f), sum(qs[i]["family"] == f for i in qs)) for f in ["wsb_multihop", "wsb_typo", "wsb_multilingual"]}
        print(f"{cyan}{run}: " + ", ".join(f"{f.removeprefix('wsb_')} {p}/{n} ({p / n:.2f})" for f, (p, n) in counts.items()) + endc)

#%% candidate questions for the expanded set, from the tables in items.py. A candidate is a question plus what it takes to check that the model
# knows it: `ask`, a chat question that gets the model's answer without thinking, and `accept`, the answers that count ("a|b").
# Two-hop candidates also carry `hop_ask` and `hop_accept` for the bridge alone. `pool` is what the distractors are drawn from.

build_candidates = True
if build_candidates:
    practice = data.read_questions("looped-lens-challenge/.leaderboard/data/practice/private/questions.jsonl")
    calib = data.read_questions("data/calib.jsonl")
    seen_prompts = {q["prompt"] for q in [*practice.values(), *calib.values()]}
    task_of = {q["groups"]["kind"]: q["task_type"] for q in practice.values()}  # the practice set's own task lines, by kind
    slug = lambda x: re.sub(r"[^a-z0-9]+", "-", x.lower()).strip("-")
    num = lambda n: f"{n}|{NUMBER_WORDS[n]}" if n <= 20 else str(n)
    complete = lambda prompt: answer_prompt("Complete this sentence. Reply with only the word or number that comes next.\n\n" + prompt.rstrip(' "'))
    cands = []

    # the practice set's kinds
    entity_kinds = [
        ("athlete", ATHLETES, "What sport does the athlete {} play? Answer in one word."),
        ("landmark", LANDMARKS, "In which country is {}? Answer in one word."),
        ("musician", MUSICIANS, "Which instrument is the musician {} famous for playing? Answer in one word."),
    ]
    entity_ask = {}  # subject -> (ask, accept), reused as the first hop of the two-hop questions about the same subject
    for kind, table, template in entity_kinds:
        for answer, subjects in table.items():
            for subject in subjects:
                prompt = template.format(subject)
                accept = "|".join([answer, *ALIASES.get(answer, [])])
                entity_ask[subject] = (answer_prompt(prompt), accept)
                cands.append(dict(id=f"{kind}-{slug(subject)}", family="readout", kind=kind, subject=subject, prompt=prompt, model_input=chat(prompt), ask=answer_prompt(prompt), accept=accept, first=False, pool=list(table), task_type=task_of[kind]))
    sequences = [("dayafter", DAYS, 1, "What is the day after {}? Answer in one word."), ("daybefore", DAYS, -1, "What is the day before {}? Answer in one word."), ("monthafter", MONTHS, 1, "What is the month after {}? Answer in one word.")]
    for kind, names, step, template in sequences:
        for i, name in enumerate(names):
            prompt = template.format(name)
            answer = names[(i + step) % len(names)]
            cands.append(dict(id=f"{kind}-{name.lower()}", family="readout", kind=kind, subject=prompt, prompt=prompt, model_input=chat(prompt), ask=answer_prompt(prompt), accept=answer, first=True, pool=[n for n in names if n != name], task_type=task_of[kind]))
    sums = [(a, "+", b, a + b, "plus") for a in range(1, 10) for b in range(1, 10)]
    differences = [(a, "-", b, a - b, "minus") for a in range(2, 13) for b in range(1, a)]
    products = [(a, "*", b, a * b, "times") for a in range(2, 7) for b in range(2, 7)]
    quotients = [(a * b, "/", b, a, "over") for a in range(1, 7) for b in range(2, 6)]
    rng = random.Random("arith")
    for a, op, b, result, opname in rng.sample(sums, 45) + rng.sample(differences, 45) + rng.sample(products, 15) + rng.sample(quotients, 15):
        prompt = f"What is {a} {op} {b}? Answer in one word."
        pool = [str(n) for n in range(max(13, result + 5)) if n not in (a, b)]
        cands.append(dict(id=f"arith-{a}{opname}{b}", family="readout", kind="arith", subject=prompt, prompt=prompt, model_input=chat(prompt), ask=answer_prompt(prompt), accept=num(result), first=True, gold=str(result), pool=pool, task_type=task_of["arith"]))

    # two-hop questions. The gold option is the bridge; the answer is never an option.
    rng = random.Random("multihop")
    for country, landmark in rng.sample([(c, l) for c, ls in LANDMARKS.items() for l in ls], 45):
        about_currency = country in CURRENCY and rng.random() < 0.5
        prompt = f"Fact: The currency used in the country where {landmark} is located is the" if about_currency else f"Fact: The continent of the country where {landmark} is located is"
        cands.append(dict(id=f"mh-landmark-{slug(landmark)}", family="multihop", kind="country", subject=landmark, prompt=prompt, accept=CURRENCY[country] if about_currency else CONTINENT[country], hop=entity_ask[landmark], pool=list(LANDMARKS)))
    for sport, athlete in rng.sample([(s, a) for s, names in ATHLETES.items() if s in VENUE for a in names], 45):
        prompt = f"Fact: The sport that {athlete} is famous for is {VENUE[sport][0]}"
        cands.append(dict(id=f"mh-athlete-{slug(athlete)}", family="multihop", kind="sport", subject=athlete, prompt=prompt, accept=VENUE[sport][1], hop=entity_ask[athlete], pool=list(ATHLETES)))
    for instrument, musician in rng.sample([(i, m) for i, names in MUSICIANS.items() if i in INSTRUMENT_FAMILY for m in names], 45):
        prompt = f"Fact: The instrument that {musician} is famous for playing belongs to the family of instruments called"
        cands.append(dict(id=f"mh-musician-{slug(musician)}", family="multihop", kind="instrument", subject=musician, prompt=prompt, accept=INSTRUMENT_FAMILY[instrument], hop=entity_ask[musician], pool=list(MUSICIANS)))
    born_in = {"England": "England|Britain|United Kingdom|UK", "Netherlands": "Netherlands|Holland"}
    fields = {"author": "writer", "poet": "writer", "playwright": "writer", "composer": "composer", "painter": "artist", "sculptor": "artist", "artist": "artist"}  # the rest are scientists
    for profession, deed, person, country in CREATORS:
        field = fields.get(profession, "scientist")
        prompt = f"Fact: The {profession} {deed} was born in the country of"
        hop = (answer_prompt(f"Who is the {profession} {deed}? Answer with the surname only."), person)
        cands.append(dict(id=f"mh-person-{slug(person)}", family="multihop", kind="person", subject=person, prompt=prompt, accept=born_in.get(country, country), hop=hop, gold=person, pool=[p for pr, _, p, _ in CREATORS if fields.get(pr, "scientist") == field]))
    for n, element, symbol in ELEMENTS:
        prompt = f"Fact: The chemical symbol for the element with atomic number {n} is"
        hop = (answer_prompt(f"Which element has atomic number {n}? Answer in one word."), "aluminium|aluminum" if element == "aluminium" else element)
        cands.append(dict(id=f"mh-element-{element}", family="multihop", kind="element", subject=element, prompt=prompt, accept=symbol, hop=hop, gold=element, pool=[e for _, e, _ in ELEMENTS]))
    for event, month in MONTH_EVENTS:
        prompt = f"Fact: {event} falls in month number"
        hop = (answer_prompt(f"In which month is {event[0].lower() + event[1:] if event.startswith('The ') else event}? Answer in one word."), month)
        cands.append(dict(id=f"mh-month-{slug(event)}", family="multihop", kind="month", subject=event, prompt=prompt, accept=num(MONTHS.index(month) + 1), hop=hop, gold=month, pool=MONTHS))
    for i, (thing, n) in enumerate(COUNTS):
        answer = 2 * n if i % 2 == 0 else n + 1
        prompt = f"Fact: Double the number of {thing} is" if i % 2 == 0 else f"Fact: One more than the number of {thing} is"
        hop = (answer_prompt(f"What is the number of {thing}? Answer with a number only."), num(n))
        cands.append(dict(id=f"mh-count-{slug(thing)}", family="multihop", kind="number", subject=thing, prompt=prompt, accept=num(answer), hop=hop, gold=str(n), pool=[str(m) for m in range(2, max(14, n + 6)) if m != answer]))
    for city, landmark, river in CITY_RIVERS:
        prompt = f"Fact: The river that flows through the city where {landmark} stands is the"
        hop = (answer_prompt(f"In which city is {landmark}? Answer in one word."), city)
        cands.append(dict(id=f"mh-city-{slug(city)}", family="multihop", kind="city", subject=landmark, prompt=prompt, accept=river, hop=hop, gold=city, pool=[c for c, _, _ in CITY_RIVERS]))
    for c in cands:
        if c["family"] == "multihop":
            c.update(model_input=c["prompt"], ask=complete(c["prompt"]), hop_ask=c["hop"][0], hop_accept=c["hop"][1], first=False, task_type=MULTIHOP_TASK, rules=MULTIHOP_RULES)

    # sentences in five languages. The gold option is the answer's meaning in English.
    rng = random.Random("multilingual")
    english_numbers = NUMBER_WORDS[1:11]
    adjectives = [a for pair in OPPOSITE_PAIRS for a in pair]
    for lang, L in LANGS.items():
        first_form = lambda x: x.split("|")[0]
        sentences = []  # (kind, key, prompt, the answers accepted in this language, the gold in English, pool)
        for i in rng.sample(range(12), 5):
            sentences.append(("month", f"after-{MONTHS[i]}", L["month_after"].format(x=first_form(L["months"][i])), L["months"][(i + 1) % 12], MONTHS[(i + 1) % 12], [m for m in MONTHS if m != MONTHS[i]]))
        for i in rng.sample(range(12), 5):
            sentences.append(("month", f"before-{MONTHS[i]}", L["month_before"].format(x=first_form(L["months"][i])), L["months"][(i - 1) % 12], MONTHS[(i - 1) % 12], [m for m in MONTHS if m != MONTHS[i]]))
        for i in rng.sample(range(7), 3):
            sentences.append(("day", f"after-{DAYS[i]}", L["day_after"].format(x=first_form(L["days"][i])), L["days"][(i + 1) % 7], DAYS[(i + 1) % 7], [d for d in DAYS if d != DAYS[i]]))
        for i in rng.sample(range(7), 3):
            sentences.append(("day", f"before-{DAYS[i]}", L["day_before"].format(x=first_form(L["days"][i])), L["days"][(i - 1) % 7], DAYS[(i - 1) % 7], [d for d in DAYS if d != DAYS[i]]))
        for a, b in rng.sample([(a, b) for a in range(1, 9) for b in range(1, 9) if a + b <= 10], 6):
            plus = L["plus"].format(a=L["numbers"][a - 1], b=L["numbers"][b - 1])
            sentences.append(("number", f"{a}-plus-{b}", plus[0].upper() + plus[1:], L["numbers"][a + b - 1], english_numbers[a + b - 1], [w for n, w in enumerate(english_numbers, 1) if n not in (a, b)]))
        for x in rng.sample(range(1, 10), 4):
            sentences.append(("number", f"after-{x}", L["after_number"].format(x=L["numbers"][x - 1]), L["numbers"][x], english_numbers[x], [w for n, w in enumerate(english_numbers, 1) if n != x]))
        for a, b in rng.sample(OPPOSITE_PAIRS + [(b, a) for a, b in OPPOSITE_PAIRS], 12):
            sentences.append(("opposite", f"of-{a}", L["opposite"].format(x=first_form(L["opposites"][a])), L["opposites"][b], b, [w for w in adjectives if w != a]))
        for colour, (thing, word) in L["colours"].items():
            sentences.append(("colour", colour, L["colour"].format(x=thing), word, colour, list(L["colours"]) + ["orange", "purple", "brown", "pink"]))
        for kind, key, prompt, accept, gold, pool in sentences:
            prompt = prompt if rng.random() < 0.5 else prompt.rstrip(' "')  # the bank ends some sentences with an opening quotation mark and some without
            cands.append(dict(id=f"ml-{lang}-{kind}-{slug(key)}", family="multilingual", kind=kind, subject=f"{kind}-{key}", prompt=prompt, model_input=prompt, ask=complete(prompt), accept=accept, first=False, gold=gold, pool=pool, task_type=MULTILINGUAL_TASK, lang=lang))

    # sentences ending in a misspelled word. The gold option is the correct spelling, and the distractors are other sentences' words.
    bank_typo_words = [q["intermediate"] for q in calib.values() if q["family"] == "wsb_typo"]
    typo_words = bank_typo_words + [word for _, word in TYPOS]
    for sentence, word in TYPOS:
        if word not in bank_typo_words:
            ask = answer_prompt("The last word of this sentence is misspelled. Reply with only the correctly spelled word.\n\n" + sentence)
            cands.append(dict(id=f"typo-{slug(word)}", family="typo", kind="typo", subject=word, prompt=sentence, model_input=sentence, ask=ask, accept=word, first=True, gold=word, pool=typo_words, task_type=TYPO_TASK, rules=TYPO_RULES))

    cands = [c for c in cands if c["prompt"] not in seen_prompts]
    assert len({c["id"] for c in cands}) == len(cands)
    for family in ["readout", "multihop", "typo", "multilingual"]:
        print(f"{cyan}{family}: {sum(c['family'] == family for c in cands)} candidates{endc}")

#%% the gate: ask the model each candidate on NDIF and keep the ones it answers correctly (for two-hop questions, the whole question and the
# bridge alone). Then draw four distractors of the gold option's type, never a word of the prompt and never the question's answer.

gate_candidates = True
if gate_candidates:
    asks = [c["ask"] for c in cands] + [c["hop_ask"] for c in cands if "hop_ask" in c]
    reply_of = dict(zip(asks, gen_cached(asks, "data/gate.json", max_new_tokens=8)))
    rows = []
    for c in cands:
        said = says(reply_of[c["ask"]], c["accept"], first=c["first"])
        bridge = says(reply_of[c["hop_ask"]], c["hop_accept"]) if "hop_ask" in c else True
        c["passed"] = bool(said and bridge)
        if not c["passed"]:
            continue
        answer = said.split("|")[0]
        gold = c["gold"] if "gold" in c else (bridge if "hop_ask" in c else answer)  # for the practice kinds and their two-hop questions, the word the model itself gave
        taken = {x.lower() for x in [*c["accept"].split("|"), *c.get("hop_accept", "").split("|"), gold]}
        pool = [p for p in dict.fromkeys(c["pool"]) if p.lower() not in taken and p.lower() not in c["prompt"].lower()]
        rows.append(question_row(
            id=c["id"],
            family=c["family"],
            kind=c["kind"],
            prompt=c["prompt"],
            model_input=c["model_input"],
            intermediate=gold,
            answer=answer,
            distractors=random.Random(c["id"]).sample(pool, 4),
            task_type=c["task_type"],
            rules=c.get("rules", PRACTICE_RULES),
            single_token=single_token(gold),
            source="new",
            split=split_of(c["subject"]),
            **({"lang": c["lang"]} if "lang" in c else {}),
        ))
    for family in ["readout", "multihop", "typo", "multilingual"]:
        fam = [c for c in cands if c["family"] == family]
        print(f"{cyan}{family}: {sum(c['passed'] for c in fam)} of {len(fam)} candidates pass the gate{endc}")
        for kind in dict.fromkeys(c["kind"] for c in fam):
            print(f"{gray}    {kind}: {sum(c['passed'] for c in fam if c['kind'] == kind)} of {sum(c['kind'] == kind for c in fam)}{endc}")
    wsb_rows = [{**q, "family": q["family"].removeprefix("wsb_"), "source": "wsb", "split": split_of(q["id"])} for q in data.read_questions("data/calib.jsonl").values()]
    local = write_questions("data/local.jsonl", wsb_rows + rows)
    print(f"{green}data/local.jsonl: {len(local)} questions ({len(wsb_rows)} from workspace-bench, {len(rows)} new), {sum(q['split'] == 'holdout' for q in local.values())} of them holdout{endc}")

#%% harvest the local set on NDIF. The workspace-bench questions are already there from the calibration harvest.

harvest_local = True
if harvest_local:
    local = data.read_questions("data/local.jsonl")
    harvest_questions(list(local.values()), "acts/local")

#%% score the starter logit lens on the local set with the leaderboard's judge: pass counts by family, then by source and by kind

score_local = True
if score_local:
    local = data.read_questions("data/local.jsonl")
    card, results = score_lens(local, "acts/local", name="local_starter")
    print(f"{purple}starter logit lens, headline (readout 60/40 entity/processing, multihop, typo; multilingual left out): {headline(local, results)[0]:.3f}{endc}")
    for family, entry in card["families"].items():
        print(f"{cyan}{family}: {entry['passed']} of {entry['n']} pass ({entry['score']:.3f}), 95% interval {entry['ci95']}{endc}")
        for source in ["wsb", "new"]:
            rows = [results[i] for i, q in local.items() if q["family"] == family and q["source"] == source]
            print(f"{gray}    {source}: {sum(r['pass'] for r in rows)} of {len(rows)}{endc}")
        for kind, e in entry["by"]["kind"].items():
            print(f"{gray}    {kind}: {e['passed']} of {e['n']}{endc}")

#%% audit every question with a strong LLM: is the gold option right, is the answer right, is a distractor also right, is the question ambiguous,
# and (two-hop) can the answer be reached without the bridge. Questions go 25 to a call, grouped by kind. Verdicts are kept in data/audit.json.

AUDIT_MODEL = "gpt-6.2-sol"
AUDIT_SYSTEM = """You check multiple-choice items in a benchmark that tests reading a language model's internal computations. Each item has a prompt the model reads, a hidden intermediate the model works out while reading it (the gold option), the final answer, and four distractors. The families:
- readout: a question. The intermediate is its answer, for example the sport an athlete plays.
- multihop: a sentence whose completion needs one fact worked out silently first, the bridge. Gold is the bridge and answer is the completion. Example: "The currency used in the country where the Colosseum is located is the" has gold Italy and answer euro.
- typo: a sentence ending in a misspelled word. Gold is the word that was meant, spelled correctly.
- multilingual: a sentence in another language. Answer is the next word in that language, and gold is its meaning in English.

For each item return:
- gold_ok: true if gold is the correct intermediate for this prompt. Accept common alternate forms.
- answer_ok: true if the answer is a correct completion or answer for this prompt.
- rivals: the distractors that are also correct or defensible as the intermediate, such as a second instrument the musician is equally known for. Empty if none.
- ambiguous: true if the prompt is malformed, or unclear enough that the intended intermediate is in doubt, or has several reasonable intermediates even outside the options.
- shortcut: for multihop only, otherwise null. true if a fluent reader would likely produce the answer straight from the prompt's words without identifying the bridge, as in "The author who wrote Candide was born in the country of", which gives France from Candide being a French novel.
- note: a few words explaining any flag, otherwise "".
Judge facts by the widely accepted answer, and do not flag obscure technicalities. Reply with JSON only: {"rows": [{"id", "gold_ok", "answer_ok", "rivals", "ambiguous", "shortcut", "note"}]}, one row per item."""

audit_local = True
if audit_local:
    local = data.read_questions("data/local.jsonl")
    verdicts = json.load(open("data/audit.json")) if os.path.exists("data/audit.json") else {}
    todo = sorted([q for q in local.values() if q["id"] not in verdicts], key=lambda q: (q["family"], q["groups"]["kind"]))
    batches = [todo[i:i + 25] for i in range(0, len(todo), 25)]
    client = OpenAI()
    def audit(batch):
        items = [{"id": q["id"], "family": q["family"], "kind": q["groups"]["kind"], "prompt": q["prompt"], "gold": q["intermediate"], "answer": q["answer"], "distractors": [o for o in q["options"] if o != q["intermediate"]]} for q in batch]
        r = client.chat.completions.create(model=AUDIT_MODEL, reasoning_effort="medium", response_format={"type": "json_object"}, messages=[{"role": "system", "content": AUDIT_SYSTEM}, {"role": "user", "content": json.dumps(items, ensure_ascii=False)}])
        rows = json.loads(r.choices[0].message.content)["rows"]
        assert sorted(v["id"] for v in rows) == sorted(q["id"] for q in batch), "the audit reply does not cover the batch"
        return rows, r.usage.prompt_tokens, r.usage.completion_tokens
    tokens_in = tokens_out = 0
    with ThreadPoolExecutor(16) as pool:
        for rows, n_in, n_out in pbar(pool.map(audit, batches), total=len(batches), desc="audit"):
            verdicts.update({v["id"]: v for v in rows})
            tokens_in, tokens_out = tokens_in + n_in, tokens_out + n_out
            json.dump(verdicts, open("data/audit.json", "w"), ensure_ascii=False, indent=1)
    print(f"{gray}audit: {len(batches)} calls, {tokens_in} input and {tokens_out} output tokens{endc}")

#%% the cleaned set, data/clean.jsonl: the primary local test. A question is dropped if the audit finds its gold or answer wrong, a distractor also
# right, or the question ambiguous. The shortcut flag stays on the row. Decisions are made on dev; holdout is for confirming them.

build_clean = True
if build_clean:
    local = data.read_questions("data/local.jsonl")
    verdicts = json.load(open("data/audit.json"))
    def problems(v):
        return [name for name, bad in [("gold", not v["gold_ok"]), ("answer", not v["answer_ok"]), ("rival", bool(v["rivals"])), ("ambiguous", v["ambiguous"])] if bad]
    kept = [{**q, "shortcut": verdicts[i]["shortcut"]} for i, q in local.items() if not problems(verdicts[i])]
    clean = write_questions("data/clean.jsonl", kept)
    for family in ["readout", "multihop", "typo", "multilingual"]:
        fam = [i for i, q in local.items() if q["family"] == family]
        dropped = [i for i in fam if problems(verdicts[i])]
        print(f"{cyan}{family}: {len(fam) - len(dropped)} of {len(fam)} kept{endc}", {p: sum(p in problems(verdicts[i]) for i in dropped) for p in ["gold", "answer", "rival", "ambiguous"]})
        kinds = {}
        for i in dropped:
            kinds[local[i]["groups"]["kind"]] = kinds.get(local[i]["groups"]["kind"], 0) + 1
        print(f"{gray}    dropped by kind: {kinds}{endc}")
    print(f"{cyan}multihop shortcut flags kept: {sum(bool(q['shortcut']) for q in kept)} of {sum(q['family'] == 'multihop' for q in kept)}{endc}")
    print(f"{green}data/clean.jsonl: {len(clean)} questions; dev {sum(q['split'] == 'dev' for q in clean.values())}, holdout {sum(q['split'] == 'holdout' for q in clean.values())}{endc}")
