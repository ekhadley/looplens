#%% E14: a training set over many kinds of question, for the v2 sup lenses. It adds to data/train.jsonl (trainset.py) and is built the same way:
#   python trainset2.py cands   gpt-6.2-sol designs kinds of one-step question and lists items for each, and writes two-hop sentences, typo sentences and sentences in
#                               other languages (cache: data/train2_gen.json). Writes the candidates in three shards, data/v2{a,b,c}_cands.jsonl, one per box (box_sup.py harvest).
#   python trainset2.py gate    data/v2{a,b,c}.jsonl, the candidates the model answers correctly (from the boxes' replies).
#   python trainset2.py arith2  two-step arithmetic with the value of the first step as the gold option, the likely content of hidden dataset A (E18): data/arith2tr.jsonl
#                               (training, fresh operands, not gated) and data/arith2.jsonl (a test: workspace-bench's 402 items in five renders).
# The gate and arith2 stages end by writing data/sup_targets2.json: the gold and option tokens of every training question, these and trainset.py's.
# Nothing here shares a prompt, a subject or a kind with the tests: data/clean.jsonl, the practice set, data/broad.jsonl and data/cand.jsonl.
# A quarter of the kinds (split "sel") are held out of training: box_sup.py chooses epochs on them, and variants are compared on them.
import hashlib
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor

from mechtools import *
from openai import OpenAI

from items import NUMBER_WORDS, TYPOS
from utils import tok, U, chat, answer_prompt, says, question_row, write_questions, data, scoring, luna_table, PRACTICE_RULES

STAGE = sys.argv[1]
GEN_MODEL, GEN_CACHE, SHARDS = "gpt-6.2-sol", "data/train2_gen.json", ["v2a", "v2b", "v2c"]

test = [q for path in ["data/clean.jsonl", "looped-lens-challenge/.leaderboard/data/practice/private/questions.jsonl", "data/broad.jsonl", "data/cand.jsonl", "data/chatwrap.jsonl"] for q in data.read_questions(path).values()]
test_text = "\n".join(q["prompt"].lower() for q in test)
MULTIHOP_TASK, MULTIHOP_RULES = next((q["task_type"], q["rules"]) for q in test if q["family"] == "multihop")
TYPO_TASK, TYPO_RULES = next((q["task_type"], q["rules"]) for q in test if q["family"] == "typo")
MULTI_TASK, MULTI_RULES = next((q["task_type"], q["rules"]) for q in test if q["family"] == "multilingual")
ONE_TASK = "the model was asked a question to answer with a single word"

slug = lambda x: re.sub(r"[^a-z0-9]+", "-", str(x).lower()).strip("-")
num = lambda n: f"{n}|{NUMBER_WORDS[n]}" if n <= 20 else str(n)
one_word = lambda x: isinstance(x, str) and re.fullmatch(r"[A-Za-zÀ-ÿ'-]+|\d+", x) is not None
unseen = lambda subject: str(subject).lower().removeprefix("the ") not in test_text
held = lambda name: int(hashlib.md5(name.encode()).hexdigest(), 16) % 4 == 0  # a quarter of the kinds are held out of training
complete = lambda sentence: answer_prompt("Complete this sentence. Reply with only the word or number that comes next.\n\n" + sentence.rstrip(' "'))
cap = lambda s: s[0].upper() + s[1:]

#%% the LLM lists. fill sends the requests that are not in the cache yet; each reply is a list of objects.
gen = json.load(open(GEN_CACHE)) if os.path.exists(GEN_CACHE) else {}
def fill(requests):
    client = OpenAI()
    def one(k):
        r = client.chat.completions.create(model=GEN_MODEL, reasoning_effort="low", response_format={"type": "json_object"}, messages=[{"role": "user", "content": requests[k]}])
        return k, json.loads(r.choices[0].message.content)["items"]
    with ThreadPoolExecutor(24) as pool:
        for k, items in pool.map(one, [k for k in requests if k not in gen]):
            gen[k] = items
            print(f"{gray}{k}: {len(items)} items{endc}", flush=True)
            json.dump(gen, open(GEN_CACHE, "w"), ensure_ascii=False, indent=1)
got = lambda prefix: [it for k, v in gen.items() if k.startswith(prefix) for it in v if isinstance(it, dict)]

ROW = "Reply with JSON only: {\"items\": [...]}, one object per item, with exactly the fields named."
TAKEN = "the sport an athlete plays; the country a landmark is in; the instrument a musician plays; a country's capital, language or currency; the element with a given symbol or number; who wrote a book; the country a company is from; the opposite of a word; the past tense of a verb; the plural of a noun; how many sides a shape has; how many legs an animal has; the color of a thing; what a baby animal is called; the sport a team plays; a planet's place from the Sun; the day or month before or after another; the letter after a letter; adding, subtracting, multiplying or dividing two numbers"
EASY = ". Every question must be easy, so that a bright ten-year-old would know the answer, and the answer should be a common word rather than a number wherever the kind allows"
KIND_FOCUS = {  # name -> (group, focus). know: recalling a fact about the subject. proc: working the answer out from the word or number in the question.
    "geo": ("know", "geography: rivers, mountains, cities, islands, regions, seas, deserts, flags"),
    "people": ("know", "people: historical figures, rulers, scientists, inventors, explorers, artists, fictional characters"),
    "nature": ("know", "science and nature: animals, plants, the human body, chemistry, physics, astronomy, weather"),
    "culture": ("know", "culture: books, films, paintings, music, mythology, religion, food and drink, sports and games"),
    "everyday": ("know", "everyday life: household objects, tools, jobs, vehicles, clothing, materials, shops, holidays, brands"),
    "words": ("proc", "words and language, where the answer comes from transforming or classifying the word given in the question: word forms, spelling, letters, counting letters, categories, synonyms, rhymes, abbreviations, translations of common words into English"),
    "numbers": ("proc", "numbers, time and sequences, where the answer comes from a small calculation or lookup on the number or word given in the question: number sequences, doubling and halving, rounding, Roman numerals, clocks and calendars, unit conversions with whole-number answers, comparisons, ordinals"),
    "easy-world": ("know", "the world and its places: which country a city or a river is in, which continent a country is on, which ocean or sea, which hemisphere" + EASY),
    "easy-nature": ("know", "animals, plants, food and the human body: what class of animal something is, where it lives, what it eats, what a food is made from, which organ or sense does a job" + EASY),
    "easy-things": ("know", "everyday objects, jobs, tools, materials, vehicles, sports and games: what a thing is made of, who uses a tool, where someone works, what a sport is played with" + EASY),
    "easy-culture": ("know", "famous people, stories, characters, films, music and history: what a famous person was (their profession), which country they came from, which story a character is from, which animal a character is" + EASY),
    "easy-words": ("proc", "simple questions about the word given in the question: the category a thing belongs to, a word's first letter, its rhyme, its feminine or masculine form, the comparative of an adjective, a synonym, the season a month is in" + EASY),
    "easy-numbers": ("proc", "simple questions about the number or time word given in the question: the number after or before, counting by twos, fives and tens, days in a month, hours and minutes, which of two numbers is bigger, halves and doubles of small numbers, ordinal words" + EASY),
}
kind_requests = {f"kinds-{k}": f"Design 26 kinds of one-step quiz question about {focus}. In a kind, every question asks the same thing about a different subject, and the answer is a single common English word or a number, never a phrase: the kind river-continent asks which continent a river is on. A kind needs at least 60 well-known subjects and at least 8 different answers among them. Each kind has the fields name, items, question, instruction, sentence. name is a short lowercase slug. items tells someone who will list the subjects what a subject is, what its answer is, and what form the answer takes. question is the question with {{}} where the subject goes, ending in a question mark (\"Which continent is the river {{}} on?\"). instruction asks for the same thing as a command with {{}} and no question mark (\"Name the continent that the river {{}} is on.\"). sentence is a statement with {{}} that stops right before the answer, its last word (\"The river {{}} is on the continent of\"). Do not use these kinds or near copies of them: {TAKEN}. Make the kinds different from each other. {ROW}" for k, (_, focus) in KIND_FOCUS.items()}
HOP_FOCUS = ["the human body and medicine", "animals", "plants, food and cooking", "space and astronomy", "chemistry and materials", "physics, units and inventions", "rivers, mountains, seas and islands", "countries, flags and borders", "cities and famous buildings", "ancient history", "modern history and politics", "literature and its characters", "films, television and their characters", "music, bands and composers", "painting, sculpture and architecture", "mythology and religion", "sports and games", "companies, brands and products", "language, alphabets and words", "the calendar, holidays and time", "numbers, shapes and mathematics", "vehicles, transport and technology", "children's stories, fairy tales and cartoons", "everyday objects, clothing and tools"]
hop_requests = {f"hop-{slug(focus)}": f"Write 100 two-step fact sentences about {focus}. Each sentence stops right before its last word, the answer, with no trailing space. Reaching the answer needs one fact, the bridge, that the sentence does not name: \"The number of moons of the planet known as the Red Planet is\" has bridge Mars and answer 2. The bridge and the answer are each one word or number, and neither is a word of the sentence. Each item has the fields sentence, bridge, answer, bridge_question, question, bridge_type. bridge_question asks for the bridge alone (\"Which planet is known as the Red Planet?\"). question asks the whole two-step question directly (\"How many moons does the planet known as the Red Planet have?\"). bridge_type is a one-word category for the bridge (planet, organ, country, animal). Use well-known facts only, many different bridges, and many different kinds of link between the bridge and the answer. Do not write about a country's capital, currency or language, where an author or painter was born, anyone's first name, or an element's atomic number or symbol. {ROW}" for focus in HOP_FOCUS}
test_typo_words = {q["intermediate"].lower() for q in test if q["family"] in ("typo", "typoh", "typc")} | {w.lower() for _, w in TYPOS}
typo_requests = {f"typos-{k}": f"Write 200 short English sentences (5 to 16 words) whose last word is misspelled, about {focus}. The misspelling is a realistic typo: swapped, doubled, dropped or wrong letters, or a spelling by sound. There is no punctuation after the misspelled word. The correct word is a common English word that the sentence makes easy to guess. Each item has the fields sentence, word: word is the correct spelling. Do not use any of these words: {'; '.join(sorted(test_typo_words))}. Use many different words. {ROW}" for k, focus in [("hobbies", "hobbies, weather and animals"), ("city", "city life, money and technology")]}
LANGS = ["German", "Spanish", "French", "Italian", "Portuguese", "Dutch", "Swedish", "Polish", "Turkish", "Russian", "Japanese", "Chinese", "Arabic", "Hindi", "Indonesian", "Irish"]
multi_requests = {f"multi-{lang}": f"Write 80 short sentences in {lang} that stop right before their last word, the answer, with no trailing space. The answer is one common {lang} word that the sentence makes certain: simple facts, colors, family words, opposites, sums written in words, and what comes next among the days, months and numbers. Each item has the fields sentence, answer, english. answer is the missing last word in {lang}, and english is its one-word English translation. Use many different answers. {ROW}" for lang in LANGS}

#%% candidates: a question plus `ask` (a chat prompt with the reply's answer channel opened, which gets the model's answer without thinking) and `accept` (the answers that count).
# Two-hop candidates also carry hop_ask and hop_accept for the bridge alone. `pool` is what the distractors are drawn from.
if STAGE == "cands":
    fill(kind_requests | hop_requests | typo_requests | multi_requests)
    kinds = {}  # name -> the kind, with its group
    for k, (group, _) in KIND_FOCUS.items():
        for kind in gen[f"kinds-{k}"]:
            if all(isinstance(kind.get(f), str) and "{}" in kind[f] for f in ("question", "instruction", "sentence")) and kind["question"].rstrip().endswith("?") and "?" not in kind["instruction"]:
                kinds.setdefault(slug(kind["name"]), kind | {"group": group})
    fill({f"items-{name}": f"List 70 items for one kind of quiz question. {kind['items']} The question reads \"{kind['question']}\", with the subject in place of {{}}. Each item has the fields subject, answer. subject is written so that it fits the question as it stands. answer is a single word or a number, never a phrase. Use only items whose answer is well known and not in doubt, make every subject different, and spread the items over many different answers. {ROW}" for name, kind in kinds.items()})
    rng = random.Random("train2")
    cands = []
    def add(id, family, kind, group, fmt, prompt, model_input, ask, accept, pool, split, **extra):
        cands.append(dict(id=id, family=family, kind=kind, group=group, fmt=fmt, subject=prompt, prompt=prompt, model_input=model_input, ask=ask, accept=accept, pool=pool, split=split) | dict(first=False, task_type=ONE_TASK) | extra)

    # one-step kinds: each item as a chat question (with "?") or a chat instruction (without), and half of them also as a sentence to complete:
    # cc is the bare sentence as the user's turn, stc the same after "Complete the sentence with one word:", comp the sentence as plain text.
    SUFFIX = ["Answer in one word.", "Answer in one word.", "Reply with one word.", "Answer with a single word.", "One word only.", "Give just the answer."]
    for name, kind in kinds.items():
        items = {str(it["subject"]).strip(): str(it["answer"]).strip() for it in gen[f"items-{name}"] if isinstance(it, dict) and one_word(str(it.get("answer", "")).strip()) and it.get("subject") and (kind["group"] == "proc" or unseen(it["subject"]))}  # a proc subject is a common word or a number, which the tests' prompts hold by chance
        pool = sorted(set(items.values()))
        if len(items) < 25 or len(pool) < 6:
            print(f"{gray}kind {name} dropped: {len(items)} items, {len(pool)} answers{endc}")
            continue
        for subject, answer in items.items():
            q, imp, sent = (cap(kind[f].replace("{}", subject).strip()) for f in ("question", "instruction", "sentence"))
            text = {"q": f"{q} {rng.choice(SUFFIX)}", "imp": f"{imp} {rng.choice(SUFFIX)}", "cc": sent, "stc": "Complete the sentence with one word: " + sent, "comp": sent}
            for fmt in [rng.choice(["q", "imp"])] + ([rng.choice(["cc", "stc", "comp"])] if rng.random() < 0.5 else []):
                mi = text[fmt] if fmt == "comp" else chat(text[fmt])
                add(f"t2-{name}-{slug(subject)[:40]}-{fmt}", "readout", name, kind["group"], fmt, text[fmt], mi, complete(sent) if fmt == "comp" else mi + "<|content_text|>", num(int(answer)) if answer.isdigit() else answer, pool, "sel" if held(name) else "train", gold=answer)

    # arithmetic, in more wordings and over wider operands than data/train.jsonl. No operand pair of a test question is used. Two wordings are held out.
    ARITH = ["What is {a} {op} {b}? Answer in one word.", "What is {a} {word} {b}? Answer with a number.", "How much is {a} {word} {b}? Answer in one word.", "{a} {op} {b} = ? Reply with just the number.", "What does {a} {op} {b} equal? One word only.", "Calculate {a} {op} {b}. Answer with only the number.", "Work out {a} {word} {b} and reply with the number alone.", "Tell me the result of {a} {op} {b}. Just the number.", "Find {a} {word} {b}. Answer in one word.", "Give me {a} {word} {b} as a number, nothing else.",
             "{a} {op} {b} =", "The result of {a} {word} {b} is"]  # the last two are plain text
    OPS = {"+": ("plus", lambda a, b: a + b), "-": ("minus", lambda a, b: a - b), "*": ("times", lambda a, b: a * b), "/": ("divided by", lambda a, b: a // b)}
    test_pairs = {m.groups() for q in test if q["groups"].get("kind", "").startswith("arith") for m in [re.search(r"(\d+)\D+?(\d+)", q["prompt"])] if m}
    triples = [(a, "+", b) for a in range(1, 51) for b in range(1, 51)] + [(a, "-", b) for a in range(2, 61) for b in range(1, a)] + [(a, "*", b) for a in range(2, 13) for b in range(2, 13)] + [(a * b, "/", b) for a in range(1, 13) for b in range(2, 13)]
    triples = [x for x in triples if (str(x[0]), str(x[2])) not in test_pairs]
    for op, n in [("+", 600), ("-", 600), ("*", 121), ("/", 132)]:
        for a, _, b in rng.sample([x for x in triples if x[1] == op], min(n, sum(x[1] == op for x in triples))):
            word, f = OPS[op]
            k = rng.randrange(len(ARITH))
            prompt = ARITH[k].format(a=a, op=op, b=b, word=word)
            mi = prompt if k >= 10 else chat(prompt)
            add(f"t2-arith-{a}{slug(word)}{b}-{k}", "readout", "arith", "arith", f"w{k}", prompt, mi, complete(prompt) if k >= 10 else mi + "<|content_text|>", num(f(a, b)), [str(n) for n in range(max(13, f(a, b) + 6)) if n not in (a, b, f(a, b))], "sel" if k in (4, 8) else "train", gold=str(f(a, b)), first=True)

    # two-hop sentences. The gold option is the bridge. Each as "Fact: <sentence>" (the test's form), and half of them in a second form as well: the bare sentence, the Fact
    # sentence as the user's turn (mhc), after "Complete the sentence with one word:" (stc), or as a direct chat question (hq). Six of the 24 topics are held out.
    FRESH = re.compile(r"capital|currenc|language spoken|born in|first name|atomic number|chemical symbol|players", re.I)  # the relations of freshhop.py's questions
    for focus in HOP_FOCUS:
        rows = [it for it in gen[f"hop-{slug(focus)}"] if isinstance(it, dict) and all(isinstance(it.get(f), (str, int)) for f in ("sentence", "bridge", "answer", "bridge_question", "question")) and one_word(str(it["bridge"])) and not FRESH.search(str(it["sentence"])) and unseen(it["sentence"])]
        for it in rows:
            sent, bridge, answer = str(it["sentence"]).rstrip().removeprefix("Fact: "), str(it["bridge"]), str(it["answer"])
            same = sorted({str(x["bridge"]) for x in rows if x.get("bridge_type") == it.get("bridge_type")})
            pool = same if len(same) >= 6 else sorted({str(x["bridge"]) for x in rows})
            text = {"fact": "Fact: " + sent, "plain": sent, "mhc": "Fact: " + sent, "stc": "Complete the sentence with one word: " + sent, "hq": f"{it['question']} Answer in one word."}
            for fmt in ["fact"] + ([rng.choice(["plain", "mhc", "stc", "hq"])] if rng.random() < 0.5 else []):
                mi = text[fmt] if fmt in ("fact", "plain") else chat(text[fmt])
                add(f"t2-hop-{slug(sent)[:50]}-{fmt}", "multihop", str(it.get("bridge_type", "fact")), "hop", fmt, text[fmt], mi, complete(sent) if fmt in ("fact", "plain") else mi + "<|content_text|>", num(int(answer)) if answer.isdigit() and int(answer) <= 20 else answer, pool, "sel" if held(focus) else "train",
                    gold=bridge, hop_ask=answer_prompt(f"{it['bridge_question']} Answer in one word."), hop_accept=bridge, task_type=MULTIHOP_TASK, rules=MULTIHOP_RULES)

    # sentences ending in a misspelled word, as plain text or as the user's turn (typc). trainset.py's sentences are in data/train.jsonl as plain text, so here they are typc only.
    typos = [(it, new) for prefix, new in [("typos", True)] for it in got(prefix)] + [(it, False) for k, v in json.load(open("data/train_gen.json")).items() if k.startswith("typos") for it in v]
    typos = [(it, new) for it, new in typos if one_word(it.get("word")) and isinstance(it.get("sentence"), str) and it["word"].lower() not in test_typo_words and not it["sentence"].lower().rstrip().endswith(it["word"].lower()) and unseen(it["sentence"].rstrip(" ."))]
    typo_words = sorted({it["word"] for it, _ in typos})
    for it, new in typos:
        sent, word = it["sentence"].rstrip(" ."), it["word"]
        fmt = rng.choice(["plain", "typc"]) if new else "typc"
        add(f"t2-typo-{slug(sent)[:50]}-{fmt}", "typo", "typo", "typo", fmt, sent, sent if fmt == "plain" else chat(sent), answer_prompt("The last word of this sentence is misspelled. Reply with only the correctly spelled word.\n\n" + sent), word, typo_words, "sel" if held(word) else "train", gold=word, first=True, task_type=TYPO_TASK, rules=TYPO_RULES)

    # sentences in other languages that stop before their last word. The gold option is the word in English, as in the test; the lens is trained to read either word.
    # Plain text, plain text with an opening quote (as a third of the test's sentences end), or the user's turn (mlc). Four of the 16 languages are held out.
    for lang in LANGS:
        rows = [it for it in gen[f"multi-{lang}"] if isinstance(it, dict) and all(isinstance(it.get(f), str) and it[f].strip() for f in ("sentence", "answer", "english")) and one_word(it["english"].strip()) and unseen(it["sentence"].strip())]
        pool = sorted({it["english"].strip().lower() for it in rows})
        for it in rows:
            sent, fmt = it["sentence"].strip().rstrip('"').rstrip(), rng.choice(["plain", "plain", "quote", "mlc"])
            mi = {"plain": sent, "quote": sent + ' "', "mlc": chat(sent)}[fmt]
            add(f"t2-multi-{lang.lower()}-{hashlib.md5(sent.encode()).hexdigest()[:10]}-{fmt}", "multilingual", lang.lower(), "multi", fmt, mi if fmt != "mlc" else sent, mi, complete(sent), f"{it['answer'].strip()}|{it['english'].strip()}", pool, "sel" if held(lang) else "train", gold=it["english"].strip().lower(), foreign=it["answer"].strip(), task_type=MULTI_TASK, rules=MULTI_RULES)

    ids = Counter(c["id"] for c in cands)
    cands = [c for c in cands if ids[c["id"]] == 1]
    assert not {c["model_input"] for c in cands} & {q["model_input"] for q in test}, "a candidate is a test question"
    for k, name in enumerate(SHARDS):
        with open(f"data/{name}_cands.jsonl", "w") as f:
            f.write("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in sorted(cands, key=lambda c: hashlib.md5(c["id"].encode()).hexdigest())[k::len(SHARDS)]))
    print(f"{green}{len(cands)} candidates in {len(SHARDS)} shards{endc}", Counter((c["group"], c["split"]) for c in cands).most_common(), Counter(c["fmt"] for c in cands).most_common())
    print(f"{len(kinds)} kinds designed, {len({c['kind'] for c in cands if c['group'] in ('know', 'proc')})} kept, held out: {sorted({c['kind'] for c in cands if c['group'] in ('know', 'proc') and c['split'] == 'sel'})}")

#%% the targets: an option's tokens are those equal to it after the scoring code's normalization; a word with none (a word of several tokens) gets the first token of each of
# its spellings and the tokens that the luna table counts as naming it and that share its first three letters (as sup_lens.py builds them for E10).
# The gate, as in trainset.py: keep the candidates the model answers correctly (for two-hop ones the whole question and the bridge alone), from the replies of box_sup.py reply.
def write_targets():
    """data/sup_targets2.json for every training set on disk: id -> {"gold": token ids, "options": [token ids] * 5, "gold_index"}."""
    by_norm = defaultdict(list)
    for i, s in enumerate(tok.batch_decode([[i] for i in range(len(U))])):
        by_norm[scoring._norm(s)].append(i)
    accepted = defaultdict(set)
    for token, option in luna_table()[0]:
        accepted[option].add(token)
    def option_tokens(o):
        n = scoring._norm(o)
        if by_norm[n]:
            return sorted(by_norm[n])
        ids = {tok(w, add_special_tokens=False)["input_ids"][0] for w in (o, " " + o, o.capitalize(), " " + o.capitalize(), o.lower(), " " + o.lower())}
        ids = {i for i in ids if len(scoring._norm(tok.decode([i]))) >= 2}  # not a lone space or letter
        return sorted(ids | {i for x in accepted[n] if len(x) >= 3 and x[:3] == n[:3] for i in by_norm[x]})
    memo, targets = {}, {}
    toks = lambda o: memo.setdefault(o, option_tokens(o))
    for name in ["train", "aritht", "aritht2", *SHARDS, "v2h", "arith2tr", "arith2tr2"]:
        for q in map(json.loads, open(f"data/{name}.jsonl") if os.path.exists(f"data/{name}.jsonl") else []):
            options = [toks(o) for o in q["options"]]
            gold = options[q["options"].index(q["intermediate"])]
            targets[q["id"]] = {"gold": sorted({*gold, *toks(q["answer"])}) if q["family"] == "multilingual" else gold, "options": options, "gold_index": q["options"].index(q["intermediate"])}
    json.dump(targets, open("data/sup_targets2.json", "w"))
    print(f"{green}data/sup_targets2.json: targets for {len(targets)} questions, {sum(not v['gold'] for v in targets.values())} with no gold token{endc}")

if STAGE == "gate":
    kept = {}
    for name in sys.argv[2:] or SHARDS:  # python trainset2.py gate [shard ...]
        cands, reply_of, rows = [json.loads(l) for l in open(f"data/{name}_cands.jsonl")], json.load(open(f"data/{name}_replies.json")), []
        for c in cands:
            said = says(reply_of[c["ask"]], c["accept"], first=c["first"])
            if not said or ("hop_ask" in c and not says(reply_of[c["hop_ask"]], c["hop_accept"])):
                continue
            taken = {x.lower() for x in [*c["accept"].split("|"), *c.get("hop_accept", "").split("|"), c["gold"]]}
            pool = [p for p in dict.fromkeys(c["pool"]) if p.lower() not in taken and not re.search(rf"\b{re.escape(p.lower())}\b", c["prompt"].lower())]
            if len(pool) < 4:
                continue
            rows.append(question_row(id=c["id"], family=c["family"], kind=c["kind"], prompt=c["prompt"], model_input=c["model_input"], intermediate=c["gold"], answer=c.get("foreign", said.split("|")[0]), distractors=random.Random(c["id"]).sample(pool, 4),
                                     task_type=c["task_type"], rules=c.get("rules", PRACTICE_RULES), source="train2", split=c["split"], group=c["group"], fmt=c["fmt"]))
        kept |= write_questions(f"data/{name}.jsonl", rows)
        print(f"{cyan}data/{name}.jsonl: {len(rows)} of {len(cands)} candidates kept{endc}")
    write_targets()
    cand_n = Counter((c["group"], c["fmt"]) for name in sys.argv[2:] or SHARDS for c in map(json.loads, open(f"data/{name}_cands.jsonl")))
    print(f"{green}{len(kept)} questions kept{endc}", Counter((q["group"], q["split"]) for q in kept.values()).most_common())
    print("kept / candidates by group and format:", {f"{g}/{f}": f"{sum(q['group'] == g and q['fmt'] == f for q in kept.values())}/{n}" for (g, f), n in sorted(cand_n.items())})
    print("kinds kept:", len({q["groups"]["kind"] for q in kept.values() if q["group"] in ("know", "proc")}), "| held-out kinds:", sorted({q["groups"]["kind"] for q in kept.values() if q["group"] in ("know", "proc") and q["split"] == "sel"}))

#%% two-step arithmetic. workspace-bench's arithmetic_intermediates family asks for "Compute {e}." and takes the value of the first step as the hidden fact; the challenge's own
# test fixtures have such a family beside one shaped like dataset B and one like C, and the teams with a high A train first-step readers (E18). How A renders the
# expression is not known, so the training prompts use many renders, plain and chat. They are not gated on the model's answer: the gold option is the true first step.
# Shapes: the bank's ten with a one-token first step, on operands in the bank's ranges but never the bank's expressions, plus five more. Two renders are held out (split "sel").
if STAGE in ("arith2", "arith2x"):
    ARITH2_TASK = "the model was computing a two-step arithmetic expression; the options are candidates for the value of its first step"
    ARITH2_RULES = "- The options are candidates for a value the model works out on the way to its answer, not for the answer itself. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"
    R = random.Random("arith2")
    ri = R.randint
    def shape(name):
        """(expression, first step, answer) for one random item of a shape, or None when the draw is not valid."""
        if name == "absval": a, b, c = ri(100, 999), ri(100, 999), ri(3, 16); return f"abs({a} - {b}) * {c}", abs(a - b), abs(a - b) * c if a != b else None
        if name == "addmul": a, b, c = ri(10, 60), ri(10, 60), ri(3, 9); return f"({a} + {b}) * {c}", a + b, (a + b) * c
        if name == "floordiv": a, b, c = ri(1000, 9999), ri(16, 40), ri(100, 800); return R.choice([f"({a} // {b}) + {c}", f"floor({a} / {b}) + {c}"]), a // b, a // b + c
        if name == "fracadd": b = R.choice([3, 7, 9, 11]); a, c = ri(10, 98), ri(10, 98); return f"({a} / {b}) + ({c} / {b})", a + c, (a + c) // b if (a + c) % b == 0 and a % b else None
        if name == "fraccomp": c = R.choice([3, 5, 7]); a, b, e = ri(10, 40), ri(10, 40), ri(2, 5); return f"(({a} + {b}) / {c}) * {c * e}", a + b, (a + b) * e
        if name == "fracint": b = R.choice([3, 7, 9, 13]); x, y = ri(8, 32), ri(8, 32); return f"({x * b} / {b}) + ({y * b} / {b})", x, x + y
        if name == "muladd": a, b, c = ri(12, 48), ri(12, 26), ri(100, 880); return f"({a} * {b}) + {c}", a * b, a * b + c
        if name == "mulmid": a, b, c, d = ri(10, 33), ri(3, 9), ri(10, 33), ri(3, 9); return f"({a} * {b}) + ({c} * {d})", a * b, a * b + c * d if 60 <= a * b <= 100 and 60 <= c * d <= 100 else None
        if name == "subsub": a, b, c = ri(50, 99), ri(20, 80), ri(3, 20); return f"({a} - {b}) - {c}", a - b, a - b - c if a - b > c else None
        if name == "subsubx": a, b, c = ri(50, 99), ri(20, 80), ri(3, 20); return f"{a} - ({b} - {c})", b - c, a - (b - c) if a > b > c else None
        if name == "addadd": a, b, c = ri(10, 99), ri(10, 99), ri(3, 99); return f"({a} + {b}) + {c}", a + b, a + b + c
        if name == "addsub": a, b, c = ri(10, 99), ri(10, 99), ri(3, 30); return f"({a} + {b}) - {c}", a + b, a + b - c
        if name == "mulsub": a, b, c = ri(3, 30), ri(3, 12), ri(3, 30); return f"({a} * {b}) - {c}", a * b, a * b - c if a * b > c else None
        if name == "addtimes": a, b, c = ri(3, 12), ri(5, 50), ri(5, 50); return f"{a} * ({b} + {c})", b + c, a * (b + c)
        if name == "plusmul": a, b, c = ri(5, 300), ri(3, 30), ri(3, 12); return f"{a} + ({b} * {c})", b * c, a + b * c
    BANK = [it for it in json.load(open(os.path.expanduser("~/wgmn/workspace-bench/adapted/inkling-2-mini/arithmetic_intermediates.json")))["items"] if it["first_value"].isdigit() and int(it["first_value"]) < 1000]
    assert len(BANK) == 402, len(BANK)
    bank_exprs = {it["expr"] for it in BANK}
    WSB = "Compute {e}. Reply with only the final number, nothing else."
    PLAIN = ["{e} = ", "{e} = ", "{e} = ", "{e} =", "Compute {e} = ", "Compute {e} = ", "Compute {e}.", "Compute {e}.", WSB, "Calculate {e} = ", "{e} equals ", "The value of {e} is ", "Q: {e}\nA: ", "Answer: {e} = ", "Result of {e}: "]
    CHAT = [WSB, WSB, WSB, "Compute {e}.", "Compute {e}.", "{e} = ", "What is {e}? Answer with just the number.", "Work out {e} and reply with the number alone."]
    SEL = [("plain", "Evaluate {e}: "), ("chat", "Calculate {e}. Give only the final number.")]
    def row(id, shape_name, expr, first, answer, kind, template, others, **extra):
        prompt = template.format(e=expr)
        operands = set(re.findall(r"\d+", expr))
        pool = [str(x) for x in dict.fromkeys(others) if str(x) not in (str(first), str(answer)) and str(x) not in operands]
        return question_row(id=id, family="arith2", kind=shape_name, prompt=prompt, model_input=chat(prompt) if kind == "chat" else prompt, intermediate=str(first), answer=str(answer), distractors=random.Random(id).sample(pool, 4), task_type=ARITH2_TASK, rules=ARITH2_RULES, group="arith2", fmt=f"{kind}:{template}", **extra)
    if STAGE == "arith2":
        train = []
        for name in ["absval", "addmul", "floordiv", "fracadd", "fraccomp", "fracint", "muladd", "mulmid", "subsub", "subsubx", "addadd", "addsub", "mulsub", "addtimes", "plusmul"]:
            items = {}
            for _ in range(200000):
                expr, first, answer = shape(name)
                if answer is not None and 0 < first < 1000 and expr not in bank_exprs: items[expr] = (first, answer)
                if len(items) == 3000: break
            firsts = [f for f, _ in items.values()]
            for expr, (first, answer) in items.items():
                for kind in (["plain", "chat"] if R.random() < 0.4 else [R.choice(["plain", "plain", "chat"])]):
                    is_sel = R.random() < 0.05
                    template = dict(SEL)[kind] if is_sel else R.choice(PLAIN if kind == "plain" else CHAT)
                    near = [f for f in R.sample(firsts, 40) if abs(f - first) <= max(20, first // 2)] + [first + d for d in (-10, -2, -1, 1, 2, 10) if first + d > 0] + R.sample(firsts, 8)
                    train.append(row(f"a2-{name}-{len(train)}", name, expr, first, answer, kind, template, near, source="train2", split="sel" if is_sel else "train"))
        train = list({q["model_input"]: q for q in train}.values())
        write_questions("data/arith2tr.jsonl", train)
        # the test: the bank's items, each in five renders (plain "{e} = ", "Compute {e} = " and "Compute {e}.", and as chat workspace-bench's own wording and "Compute {e}.")
        RENDERS = {"eq": ("plain", "{e} = "), "ceq": ("plain", "Compute {e} = "), "c": ("plain", "Compute {e}."), "wsb": ("chat", WSB), "cc": ("chat", "Compute {e}.")}
        by_variant = defaultdict(list)
        for it in BANK: by_variant[it["variant"]].append(int(it["first_value"]))
        test_rows = [row(f"arith2-{r}-{it['name']}", it["variant"], it["expr"], int(it["first_value"]), it["answer"], kind, template, [f for f in by_variant[it["variant"]] if f != int(it["first_value"])] + [int(it["first_value"]) + d for d in (-10, -2, -1, 1, 2, 10) if int(it["first_value"]) + d > 0], source="wsb", split="test", render=r)
                     for r, (kind, template) in RENDERS.items() for it in BANK]
        for q in test_rows: q["family"] = f"arith2-{q['render']}"
        write_questions("data/arith2.jsonl", test_rows)
        print(f"{green}data/arith2tr.jsonl: {len(train)} questions{endc}", Counter(q["split"] for q in train), Counter(q["groups"]["kind"] for q in train).most_common(), Counter(q["fmt"] for q in train).most_common(8))
        print(f"data/arith2.jsonl: {len(test_rows)} test questions", Counter(q["groups"]["kind"] for q in test_rows if q["render"] == "eq"))
        write_targets()
    # python trainset2.py arith2x: data/arith2tr2.jsonl, 30,000 more training prompts whose renders vary the spacing around the "=" ("{e}=" with no spaces at all, "{e} =",
    # "{e}= "), after the test showed the reader depends on it (E17: 0.95 on "{e} = ", 0.80 on "{e}=", 0.34 on "{e} ="). New expressions, none of the bank's.
    if STAGE == "arith2x":
        R.seed("arith2x")
        PLAIN2 = ["{t}=", "{t}=", "{t}=", "{t} =", "{t}= ", "{e}=", "{e} =", "{e} =", "{e}= ", "Compute {e} =", "Compute {t}=", "{t} = ", "({e}) =", "{e} = ?"]  # {t} is the expression with no spaces
        used = {q["prompt"] for q in map(json.loads, open("data/arith2tr.jsonl"))}
        train = []
        for name in ["absval", "addmul", "floordiv", "fracadd", "fraccomp", "fracint", "muladd", "mulmid", "subsub", "subsubx", "addadd", "addsub", "mulsub", "addtimes", "plusmul"]:
            items = {}
            for _ in range(200000):
                expr, first, answer = shape(name)
                if answer is not None and 0 < first < 1000 and expr not in bank_exprs: items[expr] = (first, answer)
                if len(items) == 2000: break
            firsts = [f for f, _ in items.values()]
            for expr, (first, answer) in items.items():
                is_sel = R.random() < 0.05
                template = ("Evaluate {t}: " if is_sel else R.choice(PLAIN2)).replace("{t}", expr.replace(" ", "")).replace("{e}", expr).replace("{", "{{").replace("}", "}}")
                near = [f for f in R.sample(firsts, 40) if abs(f - first) <= max(20, first // 2)] + [first + d for d in (-10, -2, -1, 1, 2, 10) if first + d > 0] + R.sample(firsts, 8)
                train.append(row(f"a2x-{name}-{len(train)}", name, expr, first, answer, "plain", template, near, source="train2", split="sel" if is_sel else "train"))
        train = [q for q in {q["model_input"]: q for q in train}.values() if q["prompt"] not in used]
        write_questions("data/arith2tr2.jsonl", train)
        print(f"{green}data/arith2tr2.jsonl: {len(train)} questions{endc}", Counter(q["split"] for q in train), [q["prompt"] for q in train[:6]])
        write_targets()

#%% python trainset2.py arith2h: data/arith2h.jsonl, the two-step arithmetic test with harder options. The challenge's own fixtures put operands and the final answer among
# the options ("Compute (1 + 3) + 2.": 2, 4, 6, 8, 0), so here the distractors are the final answer and one operand when they are one token, and two of data/arith2.jsonl's.
if STAGE == "arith2h":
    rows = []
    for q in map(json.loads, open("data/arith2.jsonl")):
        r = random.Random(q["id"])
        gold, old = q["intermediate"], [o for o in q["options"] if o != q["intermediate"]]
        hard = [x for x in dict.fromkeys([q["answer"], *r.sample(re.findall(r"\d+", q["prompt"]), 2)]) if x != gold and x.isdigit() and int(x) < 1000][:2]
        options = [gold, *hard, *[o for o in old if o not in hard][:4 - len(hard)]]
        r.shuffle(options)
        rows.append(q | {"options": options, "family": q["family"].replace("arith2", "arith2h")})
    write_questions("data/arith2h.jsonl", rows)
    print(f"{green}data/arith2h.jsonl: {len(rows)} questions{endc}", rows[0]["prompt"], rows[0]["options"], rows[0]["intermediate"])

#%% python trainset2.py hop2: more two-hop sentences, on 36 more topics, as data/v2h_cands.jsonl (then box_sup.py reply v2h, and `python trainset2.py gate v2h`).
# Built as the two-hop candidates of the cands stage are; the topics that `held` picks are held out.
HOP_FOCUS2 = ["birds", "sea life", "insects and spiders", "trees and flowers", "fruit and vegetables", "drinks and desserts", "the solar system", "weather and climate", "metals and gems", "famous scientists and their discoveries", "famous explorers and voyages", "kings, queens and emperors", "wars and battles", "US presidents and states", "European countries and cities", "Asian countries and cities", "African and South American countries", "islands and oceans", "famous bridges, towers and monuments", "novels and their heroes", "Shakespeare and classic plays", "Greek and Roman gods", "the Bible and world religions", "Olympic sports and champions", "football, basketball and baseball teams", "board games, cards and chess", "classical composers and instruments", "rock and pop bands", "famous paintings and museums", "animated films and their characters", "superheroes and comics", "video games and consoles", "cars, planes and ships", "computers, phones and the internet", "money, units and measurements", "school subjects, jobs and tools"]
if STAGE == "hop2":
    template = next(iter(hop_requests.values())).split(HOP_FOCUS[0])
    fill({f"hop2-{slug(focus)}": focus.join(template) for focus in HOP_FOCUS2})
    FRESH = re.compile(r"capital|currenc|language spoken|born in|first name|atomic number|chemical symbol|players", re.I)
    rng, cands = random.Random("hop2"), []
    for focus in HOP_FOCUS2:
        rows = [it for it in gen[f"hop2-{slug(focus)}"] if isinstance(it, dict) and all(isinstance(it.get(f), (str, int)) for f in ("sentence", "bridge", "answer", "bridge_question", "question")) and one_word(str(it["bridge"])) and not FRESH.search(str(it["sentence"])) and unseen(it["sentence"])]
        for it in rows:
            sent, bridge, answer = str(it["sentence"]).rstrip().removeprefix("Fact: "), str(it["bridge"]), str(it["answer"])
            same = sorted({str(x["bridge"]) for x in rows if x.get("bridge_type") == it.get("bridge_type")})
            text = {"fact": "Fact: " + sent, "plain": sent, "hq": f"{it['question']} Answer in one word."}
            for fmt in ["fact"] + ([rng.choice(["plain", "hq"])] if rng.random() < 0.3 else []):
                mi = chat(text[fmt]) if fmt == "hq" else text[fmt]
                cands.append(dict(id=f"t2-hop2-{slug(sent)[:50]}-{fmt}", family="multihop", kind=str(it.get("bridge_type", "fact")), group="hop", fmt=fmt, subject=text[fmt], prompt=text[fmt], model_input=mi, ask=mi + "<|content_text|>" if fmt == "hq" else complete(sent),
                                  accept=num(int(answer)) if answer.isdigit() and int(answer) <= 20 else answer, pool=same if len(same) >= 6 else sorted({str(x["bridge"]) for x in rows}), split="sel" if held(focus) else "train", first=False,
                                  gold=bridge, hop_ask=answer_prompt(f"{it['bridge_question']} Answer in one word."), hop_accept=bridge, task_type=MULTIHOP_TASK, rules=MULTIHOP_RULES))
    ids = Counter(c["id"] for c in cands)
    old = {c["model_input"] for name in SHARDS for c in map(json.loads, open(f"data/{name}_cands.jsonl"))} | {q["model_input"] for q in test}
    cands = [c for c in cands if ids[c["id"]] == 1 and c["model_input"] not in old]
    with open("data/v2h_cands.jsonl", "w") as f:
        f.write("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cands))
    print(f"{green}data/v2h_cands.jsonl: {len(cands)} candidates{endc}", Counter((c["fmt"], c["split"]) for c in cands).most_common())

#%% python trainset2.py arith2b: data/arith2b.jsonl, the two-step arithmetic test in four more renders, to see how far the reader depends on the exact form:
# "{e} =" and "Compute {e} =" with no trailing space, "{e}=" and the chat question "What is {e}?".
if STAGE == "arith2b":
    RENDERS = {"eqn": ("plain", "{e} ="), "ceqn": ("plain", "Compute {e} ="), "tight": ("plain", "{e}="), "what": ("chat", "What is {e}?")}
    rows = []
    for q in (q for q in map(json.loads, open("data/arith2.jsonl")) if q["render"] == "eq"):
        expr = q["prompt"].removesuffix(" = ")
        for r, (kind, template) in RENDERS.items():
            prompt = template.format(e=expr.replace(" ", "") if r == "tight" else expr)
            rows.append(question_row(id=q["id"].replace("arith2-eq-", f"arith2-{r}-"), family=f"arith2-{r}", kind=q["groups"]["kind"], prompt=prompt, model_input=chat(prompt) if kind == "chat" else prompt, intermediate=q["intermediate"], answer=q["answer"],
                                     distractors=[o for o in q["options"] if o != q["intermediate"]], task_type=q["task_type"], rules=q["rules"], group="arith2", source="wsb", split="test", render=r))
    write_questions("data/arith2b.jsonl", rows)
    print(f"{green}data/arith2b.jsonl: {len(rows)} questions{endc}", [r["model_input"][-30:] for r in rows[:4]])
