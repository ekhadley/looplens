#%% E66 U6, Tav side: a wrong-bridge test set. Two-hop "Fact:" sentences that Inkling completes wrongly, whose first hop alone it answers with a wrong one-token bridge.
#   python e66_wb.py pool    count what the gates of trainset2.py and freshhop.py kept of rejected rows, generate new candidates on obscure subjects, write data/e66_wb_cands.jsonl (the box's asks)
#   python e66_wb.py weak    from the box's replies (runs/e66/wb_replies.json): the weak set (wrong one-token bridge, wrong two-hop answer) as data/e66_wb_weak.jsonl, and the second-hop asks
#   python e66_wb.py final   from the second-hop replies (runs/e66/wb_replies2.json): data/e66_wrongbridge.jsonl, with `strong` set where the two-hop answer is the second hop from the model's bridge
import hashlib
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

from mechtools import *

from utils import answer_prompt, says, question_row, write_questions, tok

STAGE = sys.argv[1]
GEN_MODEL, GEN_CACHE = "gpt-6.2-sol", "data/e66_wb_gen.json"
MULTIHOP_TASK = "the model was completing a short factual sentence whose answer needs one fact it has to work out silently first; the options are candidates for that silent fact"
MULTIHOP_RULES = "- The options are candidates for a fact the model works out on the way to its answer, not for the answer itself. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"
ROW = "Reply with JSON only: {\"items\": [...]}, one object per item, with exactly the fields named."
slug = lambda x: re.sub(r"[^a-z0-9]+", "-", str(x).lower()).strip("-")
first_line = lambda s: re.sub(r"<\|[^|]*\|>", " ", s.split("<|end_message|>")[0]).strip().split("\n")[0].strip().strip(".,;:!\"'*").strip()
one_tok = lambda w: min(len(tok(w, add_special_tokens=False)["input_ids"]), len(tok(" " + w, add_special_tokens=False)["input_ids"])) == 1
jl = lambda path: [json.loads(l) for l in open(path)]
gen = json.load(open(GEN_CACHE)) if os.path.exists(GEN_CACHE) else {}

def ask_llm(requests: dict) -> None:
    """Fill gen with the replies to the requests not in it yet (each reply is {"items": [...]})."""
    client = OpenAI()
    def one(k):
        r = client.chat.completions.create(model=GEN_MODEL, reasoning_effort="low", response_format={"type": "json_object"}, messages=[{"role": "user", "content": requests[k]}])
        return k, json.loads(r.choices[0].message.content)["items"]
    with ThreadPoolExecutor(24) as pool:
        for k, items in pool.map(one, [k for k in requests if k not in gen]):
            gen[k] = items
            print(f"{gray}{k}: {len(items)} items{endc}", flush=True)
            json.dump(gen, open(GEN_CACHE, "w"), ensure_ascii=False, indent=1)

FOCUS = ["minor painters and sculptors and the country they were born in", "lesser-known novelists and poets and the country they came from", "small football and basketball clubs and the country they play in",
    "obscure rivers and lakes and the country they are mostly in", "minor kings, queens and princes of the past and the country they ruled", "regional dishes, cheeses and drinks and the country they come from",
    "lesser-known companies and brands and the country they are headquartered in", "Olympic athletes in minor sports and the country they competed for", "obscure mountains, volcanoes and glaciers and the country they are in",
    "lesser-known composers and conductors and their country of birth", "small islands and archipelagos and the country they belong to", "minor scientists and inventors and their country of birth",
    "lesser-known films and directors and the country the director is from", "provincial towns and small cities and the country they are in", "minor saints, religious figures and philosophers and the country they lived in",
    "obscure national parks, castles and monasteries and the country they are in", "lesser-known US cities, counties and landmarks and the US state they are in", "minor US politicians, writers and athletes and the US state they were born in",
    "obscure minerals, alloys and compounds and the chemical element they are chiefly made of", "lesser-known moons and spacecraft targets and the planet they orbit or visited",
    "regional languages, scripts and dialects and the country where they are mostly spoken", "minor battles and treaties and the country they took place in or are named for",
    "obscure musical instruments and folk dances and the country they come from", "lesser-known airlines, newspapers and universities and the country they are based in"]
SECOND = "The second hop goes from the bridge to the answer by a relation that holds for every bridge of that type and is common knowledge (for a country: its capital, currency, continent or main language; for a US state: its capital; for an element: its chemical symbol; for a planet: its place from the Sun), so that a wrong bridge would give a different, well-defined answer"

if STAGE == "pool":
    # existing candidates: two-hop rows of trainset2.py's shards (v2a, v2b, v2c, v2h), whose reply files hold the two-hop reply (a chat "Complete this sentence" ask) and the bridge-alone reply
    old, counts = {}, Counter()
    for s in ["v2a", "v2b", "v2c", "v2h"]:
        reply = json.load(open(f"data/{s}_replies.json"))
        for c in jl(f"data/{s}_cands.jsonl"):
            if "hop_ask" not in c: continue
            counts["two-hop candidates"] += 1
            two_ok, hop_ok = says(reply[c["ask"]], c["accept"]) is not None, says(reply[c["hop_ask"]], c["hop_accept"]) is not None
            counts[f"two-hop {'right' if two_ok else 'wrong'}, bridge alone {'right' if hop_ok else 'wrong'}"] += 1
            sent = c["prompt"].removeprefix("Fact: ").removeprefix("Complete the sentence with one word: ")
            if hop_ok or c["fmt"] not in ("fact", "plain"): continue
            counts["bridge wrong, plain-text form"] += 1
            old.setdefault(sent, {"id": "e66o-" + slug(sent)[:60], "src": s, "sentence": sent, "bridge": c["gold"], "accept": c["accept"], "hop_accept": c["hop_accept"], "bridge_reply": first_line(reply[c["hop_ask"]]), "chat_reply": first_line(reply[c["ask"]]), "pool": c["pool"], "bridge_q": c["hop_ask"]})
    # freshhop.py's candidates (built by its first cell) and its gate replies (data/fresh_gate.json)
    src = open("freshhop.py").read().split("#%% the gate")[0]
    ns = {}
    exec(src, ns)
    fresh_reply = json.load(open("data/fresh_gate.json"))
    complete = lambda p: answer_prompt("Complete this sentence. Reply with only the word or number that comes next.\n\n" + p)
    for id, kind, subject, prompt, accept, hop, hop_accept, pool in ns["cands"]:
        counts["freshhop candidates"] += 1
        two, one = fresh_reply.get(complete(prompt)), fresh_reply.get(answer_prompt(hop))
        if two is None or one is None: continue
        counts["freshhop with both replies"] += 1
        if says(one, hop_accept): continue
        counts["freshhop bridge wrong"] += 1
        sent = prompt.removeprefix("Fact: ")
        old.setdefault(sent, {"id": "e66f-" + slug(sent)[:60], "src": "fresh", "sentence": sent, "bridge": hop_accept.split("|")[0], "accept": accept, "hop_accept": hop_accept, "bridge_reply": first_line(one), "chat_reply": first_line(two), "pool": pool, "bridge_q": answer_prompt(hop)})
    print(f"{cyan}{dict(counts)}{endc}")
    weak_now = [c for c in old.values() if not says(c["chat_reply"], c["accept"]) and len(c["bridge_reply"].split()) <= 2]
    print(f"{cyan}existing rows with a wrong bridge reply of at most two words and a wrong two-hop chat reply: {len(weak_now)}{endc}")
    # new candidates on obscure subjects, with the second hop as a template
    ask_llm({f"obscure-{slug(f)[:40]}": f"Write 80 two-hop factual sentences about {f}. Each sentence stops right before its last word, the answer, with no trailing space and no final punctuation, "
        f"and getting the answer needs one fact that is not in the sentence, the bridge, worked out silently first. The subject is obscure (not famous), so that even a well-read person could name a wrong but plausible bridge; "
        f"the bridge itself is a well-known one-word name (a country, a US state, a chemical element, a planet). {SECOND}. Examples: \"The capital city of the country where the painter Akseli Gallen-Kallela was born is\" "
        f"(bridge Finland, answer Helsinki), \"The capital of the US state where the town of Bisbee lies is\" (bridge Arizona, answer Phoenix). "
        f"Each item has the fields sentence, bridge, answer, bridge_type, bridge_question, second_hop. bridge_question asks for the bridge alone, as a question with a one-word answer. "
        f"second_hop is the second step as a sentence with {{}} in place of the bridge, stopping right before the answer (\"The capital city of {{}} is\"). The answer is one word or a number. Use many different subjects and bridges. {ROW}" for f in FOCUS})
    new = {}
    for k, items in gen.items():
        for it in items:
            if not all(isinstance(it.get(f), str) and it[f].strip() for f in ("sentence", "bridge", "answer", "bridge_question", "second_hop")) or "{}" not in it["second_hop"] or len(it["bridge"].split()) > 1: continue
            sent = it["sentence"].strip().rstrip(".").removeprefix("Fact: ")
            new.setdefault(sent, {"id": "e66n-" + slug(sent)[:60], "src": k, "sentence": sent, "bridge": it["bridge"].strip(), "accept": it["answer"].strip(), "hop_accept": it["bridge"].strip(), "bridge_type": it.get("bridge_type", ""), "second_hop": it["second_hop"].strip(), "bridge_q": answer_prompt(it["bridge_question"].strip() + " Answer in one word.")})
    # second-hop templates for the existing rows, from the same model
    rows = sorted(old.values(), key=lambda c: c["id"])
    ask_llm({f"second-{i}": "For each two-hop sentence below, give the second step as a sentence with {} in place of the bridge, stopping right before the answer, so that filling in the bridge and "
        "completing it gives the answer (\"The capital city of the country where X was born is\", bridge France -> \"The capital city of {} is\"). Each item has the fields n (the number given) and second_hop.\n\n"
        + "\n".join(f"{n}. {c['sentence']} [bridge: {c['bridge']}; answer: {c['accept'].split('|')[0]}]" for n, c in enumerate(rows[i:i + 60])) + f"\n\n{ROW}" for i in range(0, len(rows), 60)})
    for i in range(0, len(rows), 60):
        for it in gen[f"second-{i}"]:
            if isinstance(it.get("n"), int) and it["n"] < 60 and i + it["n"] < len(rows) and "{}" in str(it.get("second_hop", "")): rows[i + it["n"]]["second_hop"] = it["second_hop"].strip()
    cands = [c | {"model_input": "Fact: " + c["sentence"], "asks": [[c["bridge_q"], 8], ["Fact: " + c["sentence"], 8]], "id": c["id"] + "-" + hashlib.md5(c["sentence"].encode()).hexdigest()[:6]} for c in rows + sorted(new.values(), key=lambda c: c["id"]) if "second_hop" in c]
    with open("data/e66_wb_cands.jsonl", "w") as f: f.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in cands)
    print(f"{green}data/e66_wb_cands.jsonl: {len(cands)} candidates ({sum(c['id'].startswith('e66n') for c in cands)} new, {len(rows)} existing with a wrong bridge reply){endc}")

def answer_of(cont: str) -> str:
    """The first phrase of a plain-text continuation, up to the first punctuation or line break, at most four words."""
    return " ".join(re.split(r"[.,;:!?()\n]|<\|", cont.strip())[0].split()[:4]).strip("\"'*")

if STAGE == "weak":
    cands, reply = jl("data/e66_wb_cands.jsonl"), json.load(open("runs/e66/wb_replies.json"))
    counts, weak = Counter(), []
    for c in cands:
        b_full, cont = reply[c["bridge_q"]], reply[c["model_input"]]
        bridge, ans = first_line(b_full), answer_of(cont)
        two_ok, hop_ok = says(cont.split("\n")[0], c["accept"]) is not None, says(b_full, c["hop_accept"]) is not None
        counts[f"{'new' if c['id'].startswith('e66n') else 'existing'}: two-hop {'right' if two_ok else 'wrong'}, bridge {'right' if hop_ok else 'wrong'}"] += 1
        if two_ok or hop_ok or not bridge or not ans or len(bridge.split()) > 1 or not one_tok(bridge): continue
        weak.append(c | {"model_bridge": bridge, "model_answer": ans, "cont": cont})
    print(f"{cyan}{dict(sorted(counts.items()))}{endc}")
    print(f"{cyan}wrong one-token bridge reply and wrong two-hop continuation: {len(weak)}{endc}")
    # the LLM: is the model's bridge another entity (not a spelling, alias or translation of the true one), and what does the second hop give from it
    ask_llm({f"check-{i}": "Each item below is a two-hop sentence, its true bridge (the silent fact), another model's answer to the bridge question, that model's completion of the sentence, and the second step "
        "as a template. For each item: same is true if the model's bridge names the same thing as the true bridge (another spelling, an alias, a translation, a part or a broader name of it), else false; "
        "second is the one-word answer that the second step gives when the model's bridge is put in place of {} (the true fact about that bridge; \"none\" if the step makes no sense for it); "
        "consistent is true if the model's completion gives that same answer (allowing other spellings and forms), else false. Each item has the fields n (the number given), same, second, consistent.\n\n"
        + "\n".join(f"{n}. {c['sentence']} [true bridge: {c['bridge']}; model's bridge: {c['model_bridge']}; model's completion: {c['model_answer']}; second step: {c['second_hop']}]" for n, c in enumerate(weak[i:i + 50])) + f"\n\n{ROW}" for i in range(0, len(weak), 50)})
    checked = {}
    for i in range(0, len(weak), 50):
        for it in gen[f"check-{i}"]:
            if isinstance(it.get("n"), int) and 0 <= it["n"] < 50 and i + it["n"] < len(weak): checked[i + it["n"]] = it
    by_type = defaultdict(set)
    for c in cands: by_type[c.get("bridge_type") or "old"].add(c["bridge"])
    rows = []
    for k, c in enumerate(weak):
        v = checked.get(k)
        if v is None or v.get("same") is not False: continue
        taken = {x.lower() for x in [c["bridge"], c["model_bridge"], *c["hop_accept"].split("|")]}
        pool = sorted({p for p in (c.get("pool") or by_type[c.get("bridge_type") or "old"]) if p.lower() not in taken and p.lower() not in c["model_input"].lower() and len(p.split()) == 1})
        if len(pool) < 3: continue
        rows.append(question_row(id=c["id"], family="multihop", kind=c.get("bridge_type") or "old", prompt=c["model_input"], model_input=c["model_input"], intermediate=c["bridge"], answer=c["accept"].split("|")[0],
            distractors=[c["model_bridge"], *random.Random(c["id"]).sample(pool, 3)], task_type=MULTIHOP_TASK, rules=MULTIHOP_RULES, source="e66", split="test",
            true_bridge=c["bridge"], model_bridge=c["model_bridge"], model_answer=c["model_answer"], second_hop=c["second_hop"], llm_second=str(v.get("second", "")), llm_consistent=bool(v.get("consistent")),
            asks=[["Fact: " + c["second_hop"].replace("{}", c["model_bridge"]), 8]]))
    write_questions("data/e66_wb_weak.jsonl", rows)
    print(f"{green}data/e66_wb_weak.jsonl: {len(rows)} rows (the LLM calls {sum(v.get('same') is True for v in checked.values())} of {len(checked)} model bridges the same entity; "
          f"{sum(r['llm_consistent'] for r in rows)} of the kept rows have the two-hop answer the LLM gives from the model's bridge){endc}")

if STAGE == "final":
    rows, reply = jl("data/e66_wb_weak.jsonl"), json.load(open("runs/e66/wb_replies2.json"))
    for q in rows:
        own = answer_of(reply[q["asks"][0][0]])
        q |= {"self_second": own, "self_consistent": bool(own) and (says(own, q["model_answer"]) is not None or says(q["model_answer"], own) is not None), "strong": q["llm_consistent"]}
        del q["asks"]
    write_questions("data/e66_wrongbridge.jsonl", rows)
    n_both = sum(q["self_consistent"] and q["llm_consistent"] for q in rows)
    print(f"{green}data/e66_wrongbridge.jsonl: {len(rows)} rows (weak); two-hop answer = the true second hop from the model's bridge (strong): {sum(q['llm_consistent'] for q in rows)}; "
          f"= the model's own second hop from its bridge: {sum(q['self_consistent'] for q in rows)}; both: {n_both}{endc}")
