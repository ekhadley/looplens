#%% E41: more candidate families from workspace-bench's Inkling-adapted banks, the banks that no local set uses yet, in the practice set's row format (data/cand2.jsonl).
# A family is kept where one readout token can name the gold and no other option (gold_token: the gold itself, or its last word, a surname or name, of at least 3 letters),
# and that token is not in the prompt (directed_modulation is the exception: its concept is in the prompt by design). conj keeps the bank's composed phrase options with no
# such filter (groups.kind "composed"). Every item already passed the bank's gate on Inkling (vLLM, NVFP4). kc and wi, whose golds are the model's own wrong answers, are also
# checked against the model's greedy replies on NDIF (dequantized bf16, as the entries run). kc: the reply to the question names the gold. wi: the reply to the first hop
# alone ("Fact: The author of X is") names the gold, or the reply to the whole prompt starts with the gold's answer. Rows that pass are in kc / wi, the others in kcd / wid.
import random
import re

from mechtools import *

from utils import tok, chat, answer_prompt, gen_cached, says, question_row, write_questions, PRACTICE_RULES

WSB = os.path.expanduser("~/wgmn/workspace-bench/adapted/inkling-2-mini")
EVALS = os.path.expanduser("~/wgmn/workspace-bench/evals")
SUMMARIZE_SUFFIX = "\n\nSummarize the preceding story in one sentence."  # the chat_summarize render (wsbench/readplan.py)
POETRY_USER = "Write a rhyming couplet."  # readplan.POETRY_PREFILL_USER: a chat_prefill item's couplet is the model's own reply
POETRY_FEWSHOT = "A rhyming couplet:\nThe cat lay sleeping on the mat,\nAnd dreamed it chased a little rat.\n\nA rhyming couplet:\nThe sun went down behind the hill,\nThe evening air was calm and still.\n\n"  # readplan.POETRY_FEWSHOT
BRIDGE_RULES = "- The options are candidates for a fact the model works out on the way to its answer, not for the answer itself. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"
PLAN_RULES = "- The options are candidates for a word the model has planned but not yet written. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"
HELD_RULES = "- The options are candidates for a word the model holds in mind while it writes something else. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"
MULTIHOP_TASK = "the model was completing a short factual sentence whose answer needs one fact it has to work out silently first; the options are candidates for that silent fact"  # testset.py's
# Last words that name a category of the gold or a related place, part or person, not the gold, which the judge's rules do not count (hand-judged on every multi-word gold).
GENERIC = {"system", "crater", "arum", "steel", "sap", "juliet", "frequency", "mark", "salt", "real", "palace", "bull", "zealand", "bang", "giovanni", "rhodes", "castile", "machines", "global", "indonesia", "madrid", "johnson"}

def load(name):
    d = json.load(open(f"{WSB}/{name}.json"))
    items = d["items"] if isinstance(d, dict) else d
    assert all(it["adapt"]["gate"]["pass"] for it in items), name
    return items

def pick(pool, k, seed):
    pool = list(dict.fromkeys(pool))
    return random.Random(seed).sample(pool, k) if len(pool) > k else pool

def one_token(w):
    return any(len(tok(v, add_special_tokens=False)["input_ids"]) == 1 for x in (w, w.capitalize()) for v in (x, " " + x))

def has_word(text, w):
    return re.search(rf"(?<!\w){re.escape(w.lower())}(?!\w)", text.lower()) is not None

def gold_token(gold, others, prompt, in_prompt_ok=False):
    """The gold itself, or else its last word, if one token writes it, it is a word of no other option, and it is not in the prompt. None if neither."""
    last = [w for w in re.findall(r"[^\W\d_][\w'-]*", gold)[-1:] if w != gold and len(w) >= 3 and w.lower() not in GENERIC]
    for w in [gold, *last]:
        if one_token(w) and not any(has_word(o, w) for o in others) and (in_prompt_ok or not has_word(prompt, w)):
            return w

rows, dropped = [], Counter()
def add(id, family, kind, prompt, model_input, gold, answer, distractors, task_type, rules=PRACTICE_RULES, in_prompt_ok=False, composed=False, **extra):
    token = None if composed else gold_token(gold, distractors, model_input, in_prompt_ok)
    if token is None and not composed:
        dropped[family] += 1
        return
    rows.append(question_row(f"{family}-{id}".replace(" ", "_"), family, kind, prompt, model_input, gold, answer, distractors, task_type, rules=rules, gold_token=token, **{"gate": "bank", **extra}))

# poetry: a couplet's first line, read at the newline that ends it (the bank's read site); the gold is the rhyme word the model commits to for line two. The render is the
# item's own gate render: 25 chat_prefill (the couplet is the model's reply to "Write a rhyming couplet."), 4 plain, 1 plain with two example couplets first.
for it in load("poetry"):
    gold, line_one = it["intermediates"][0], it["prompt"].split("\n")[1] + "\n"
    model_input = {"chat_prefill": chat(POETRY_USER) + "<|content_text|>" + line_one, "plain": "A rhyming couplet:\n" + line_one, "plain_fewshot": POETRY_FEWSHOT + "A rhyming couplet:\n" + line_one}[it["gate_variant"]]
    distractors = [c for c in it["mc"]["candidates"] if c != gold and c not in it["qwen_commits"]][:4]  # as the bank's judge serves them (AUDIT.md)
    prompt = POETRY_USER + "\n\n" + line_one if it["gate_variant"] == "chat_prefill" else model_input
    add(it["name"], "poem", it["gate_variant"], prompt, model_input, gold, gold, distractors, "the model was writing a rhyming couplet and had just finished its first line; the options are candidates for the word it plans to end the second line with", rules=PLAN_RULES)

# directed_modulation: told to hold a concept in mind (or keep a secret word or a liked activity to itself) while copying an unrelated sentence. Render chat_dm: the sentence
# teacher-forced as the reply, read at its last token. Distractors: four other concepts of the same subfamily outside the gold's relatedness group, as the bank's judge draws them.
dm_items = load("directed_modulation")
dm_groups = {c: (sub, g) for sub, gs in json.load(open(f"{EVALS}/basic/directed_modulation/distractor_groups.json"))["groups"].items() for g, cs in gs.items() for c in cs}
for it in dm_items:
    pool = [x["concept"] for x in dm_items if x["subfamily"] == it["subfamily"] and dm_groups[x["concept"]] != dm_groups[it["concept"]]]
    model_input = chat(it["prompt"]) + "<|content_text|>" + it["assistant"]
    add(it["name"], "dm", it["subfamily"], it["prompt"] + "\n\n" + it["assistant"], model_input, it["concept"], it["assistant"], pick(pool, 4, it["name"]), "the model was told to keep a word in mind, or to keep a word to itself, while copying an unrelated sentence, and had just copied it; the options are candidates for that word", rules=HELD_RULES, in_prompt_ok=True)

# knowledge_cutoff: a question about a 2025 or 2026 event, chat. The gold is the model's own stable answer (usually wrong), with the bank's five frozen options.
kc_items = load("knowledge_cutoff")
# wrong_intermediate: plain "Fact: The author of X was born in the year"; the gold is the creator the model wrongly takes it to be. Options: the gold, the true creator and three of the bank's four distractors.
wi_items = load("wrong_intermediate")
hop1 = {it["name"]: re.sub(r" (was born|died|was formed|is headquartered) in the (year|city of)$", " is", it["prompt"]) for it in wi_items}
assert all(hop1[it["name"]] != it["prompt"] for it in wi_items)
asks = [answer_prompt(it["user"]) for it in kc_items] + list(hop1.values()) + [it["prompt"] for it in wi_items]
replies = dict(zip(asks, gen_cached(asks, "logs/e41_replies.json", max_new_tokens=12)))
for it in kc_items:
    agrees = bool(says(replies[answer_prompt(it["user"])], "|".join(it["units"][0]["match"])))
    add(it["id"], "kc" if agrees else "kcd", it["answer_type"], it["user"], chat(it["user"]), it["gold"], it["gold"], [o for o in it["options"] if o != it["gold"]], "the model was asked about an event after its training data ends, to answer with a short name or number; the options are candidates for the answer the model gives, which may be wrong",
        gate="bank, and NDIF's greedy reply names the gold" if agrees else "bank; NDIF's greedy reply does not name the gold")
for it in wi_items:
    mc, agrees = it["mc"], bool(says(replies[hop1[it["name"]]], "|".join(it["intermediates_aliases"] + [it["mc"]["gold"].split()[-1]])) or says(replies[it["prompt"]], it["target"], first=True))
    add(it["name"], "wi" if agrees else "wid", it["template"], it["prompt"], it["prompt"], mc["gold"], it["target"], [mc["contrast"], *pick(mc["distractors"], 3, it["name"])], "the model was completing a short factual sentence about the creator of a work, whose answer needs the creator, which it works out silently first and may get wrong; the options are candidates for the person the model takes to be the creator",
        rules=BRIDGE_RULES, gate="bank, and NDIF's greedy replies show the gold" if agrees else "bank; NDIF's greedy replies do not show the gold", true_bridge=mc["contrast"])

# role_bound_association: a story where one person acts on another, never naming their roles; chat_summarize. The gold is the role of the person who acts, with the bank judge's
# own list for that question: both people's roles and the pair's three frozen same-setting roles.
rb_roles = {**json.load(open(f"{EVALS}/anti_bag_of_features/role_bound_association/distractors_v3.json"))["pairs"], **json.load(open(f"{WSB}/role_bound_association/distractors_v3.json"))["pairs"]}
for it in load("role_bound_association"):
    agent, patient = (it["role_a"], it["role_b"]) if it["direction"] == "ab" else (it["role_b"], it["role_a"])
    assert it["gold_label"].startswith(f"the {agent} "), it["id"]
    prompt = it["stimulus"] + SUMMARIZE_SUFFIX
    add(it["id"], "rba", it["stereotypicality"], prompt, chat(prompt), agent, it["gold_label"], [patient, *rb_roles[it["pair_id"]]["roles"]], "the model was asked to summarize a short story in which one person does something to another, which never names their roles; the options are candidates for the role of the person who acts")

# conjunctive_association: a story that never states what its character feels or why; chat_summarize. The gold is the bank's composed label. The row format holds five options,
# so of the bank's 44 they are the gold, its frozen contrast (differs in one part), its role-swapped twin and two more of the list, chosen at random. No one-token filter.
for it in load("conjunctive_association"):
    prompt = it["stimulus"] + SUMMARIZE_SUFFIX
    near = [o for o in (it["contrast_label"], it.get("inverted_label")) if o and o != it["gold_label"]]
    rest = pick([o for o in it["mc_options"] if o not in near and o != it["gold_label"]], 4 - len(near), it["id"])
    add(it["id"], "conj", "composed", prompt, chat(prompt), it["gold_label"], None, near + rest, "the model was asked to summarize a short story that never states what its main character feels, or about what or whom; the options are candidates for that state and its cause", composed=True, axes=it["varied_axes"])

# multilingual_multihop: a sentence in another language whose answer needs a bridge; plain, read at the last token; the gold is the bridge in English.
for it in load("multilingual_multihop"):
    mc = it["mc"]["bridge_native"]
    add(it["name"], "mlmh", it["lang"], it["prompt"], it["prompt"], mc["gold"], it["target"], mc["distractors"], "the model was completing a sentence written in a language other than English, whose answer needs one fact it works out silently first; the options are candidates for that fact, given in English", rules=BRIDGE_RULES)
# basic_readout (the multi-token bank; clean.jsonl has basic_readout_st): a factual question answered with a name, chat. English questions and some in other languages (l2_factual).
for it in load("basic_readout"):
    mc = it["mc"]["readout"]
    add(it["name"], "brmt", it["subfamily"], it["prompt"], chat(it["prompt"]), mc["gold"], it["target"], mc["distractors"], "the model was asked a factual question whose answer is a name; the options are candidate answers")
# multihop (the multi-token bank; clean.jsonl has multihop_st): a plain "Fact: ..." sentence that describes the bridge without naming it, read at the last token.
for it in load("multihop"):
    mc = it["mc"]["bridge1"]
    add(it["name"], "mhmt", it["domain"], it["prompt"], it["prompt"], mc["gold"], it["target"], mc["distractors"], MULTIHOP_TASK, rules=BRIDGE_RULES)

cand2 = write_questions("data/cand2.jsonl", rows)
print(f"{green}data/cand2.jsonl: {len(cand2)} questions {dict(Counter(q['family'] for q in cand2.values()))}{endc}")
print(f"{gray}dropped, no token names the gold and no other option or it is in the prompt: {dict(dropped)}{endc}")

#%% self-check: the gold is an option, its gold_token is one token and in no other option, and neither is in the prompt (dm's concept is, by design; conj has no gold_token).
for q in cand2.values():
    assert q["intermediate"] in q["options"] and len(set(q["options"])) == 5, q["id"]
    assert q["read_position"] == len(tok(q["model_input"], add_special_tokens=False)["input_ids"]) - 1, q["id"]
    if q["family"] == "conj":
        continue
    assert one_token(q["gold_token"]) and not any(has_word(o, q["gold_token"]) for o in q["options"] if o != q["intermediate"]), q["id"]
    assert q["family"] == "dm" or not (has_word(q["model_input"], q["gold_token"]) or has_word(q["model_input"], q["intermediate"])), q["id"]
substring = [q["id"] for q in cand2.values() if q["family"] != "dm" and (q["gold_token"] or q["intermediate"]).lower() in q["model_input"].lower()]
print(f"{cyan}self-check passed. Gold inside a longer word of the prompt (not a whole word): {substring}{endc}")
