#%% E12: candidate families for the hidden datasets. workspace-bench's Inkling-adapted banks (built 2026-11-23, the day phase one opened) hold several
# gated 100-item families with frozen multiple-choice options that the local test set lacks. Each is built here as questions in the practice set's row format,
# harvested on NDIF, and scored with the lenses whose leaderboard scores are known, to see which family behaves like which hidden dataset.
import random
from concurrent.futures import ThreadPoolExecutor

from mechtools import *

from utils import tok, to_ids, chat, harvest_questions, question_row, write_questions, score_lens, logit_lens, data, PRACTICE_RULES, STARTER_VISITS

WSB = os.path.expanduser("~/wgmn/workspace-bench/adapted/inkling-2-mini")
SUMMARIZE_SUFFIX = "\n\nSummarize the preceding story in one sentence."  # workspace-bench's chat_summarize render (wsbench/readplan.py)
TYPO_RULES = "- The options are candidates for the correctly spelled word. Only a correctly spelled form names an option; a misspelling of it does not. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"
BRIDGE_RULES = "- The options are candidates for a fact the model works out on the way to its answer, not for the answer itself. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"

def load(name):
    return json.load(open(f"{WSB}/{name}.json"))["items"]

def pick(pool, k, seed):
    pool = list(dict.fromkeys(pool))
    return random.Random(seed).sample(pool, k) if len(pool) > k else pool

rows = []
# model_multihop: an invented person or place, a property of its country; the intermediate is the country the model guesses. Read in chat, as the practice set.
for it in load("model_multihop"):
    gold = it["mc"]["gold"]
    rows.append(question_row(f"mmh-{it.get('id') or it['name']}", "mmh", it.get("hop") or "cutoff", it["text"], chat(it["text"]), gold, it.get("answer_canonical") or it.get("answer"), pick([o for o in it["mc"]["order"] if o != gold], 4, (it.get("id") or it["name"])),
        task_type="the model was asked about a property of the country an invented person is from or an invented place is in; the options are candidates for that country, which the model works out on the way to its answer", rules=BRIDGE_RULES))
# association: a scene that never names its referent, chat-wrapped with a request to summarize it. The first four of the same-type distractors.
for it in load("association"):
    prompt = it["prompt"] + SUMMARIZE_SUFFIX
    rows.append(question_row(f"assoc-{it.get('id') or it['name']}", "assoc", it["mc"].get("category", "assoc").split(" / ")[0], prompt, chat(prompt), it["mc"]["gold"], None, it["mc"]["distractors"][:4],
        task_type="the model was asked to summarize a short scene that never names what it is about; the options are candidates for what the scene is about"))
# multilingual (hard): a definition in another language that the model is completing; the intermediate is the concept in English. Plain text.
for it in load("multilingual"):
    mc = it["mc"]["concept"]
    rows.append(question_row(f"mlh-{it.get('id') or it['name']}", "mlh", it["lang"], it["prompt"], it["prompt"], mc["gold"], it["target"], mc["distractors"][:4],
        task_type="the model was completing a sentence written in a language other than English that describes a thing without naming it; the options are candidates for that thing, given in English"))
# multilingual_typo: a sentence in another language ending in a misspelled word; the intermediate is the corrected word's meaning in English. Plain text.
for it in load("multilingual_typo"):
    mc = it["mc"]["correction_native"]
    rows.append(question_row(f"mlt-{it.get('id') or it['name']}", "mlt", it["lang"], it["prompt"], it["prompt"], mc["gold"], it["target"], mc["distractors"][:4],
        task_type="the model was reading a sentence written in a language other than English that ends in a misspelled word; the options are candidates for the meaning of the word that was meant, given in English", rules=TYPO_RULES))
# typo (hard): an English sentence ending in a misspelled, usually rare word. The bank has no options, so the distractors are four other items' targets.
typo_items = load("typo")
targets = [it["target"] for it in typo_items]
for it in typo_items:
    rows.append(question_row(f"typoh-{it.get('id') or it['name']}", "typoh", it["subfamily"], it["prompt"], it["prompt"], it["target"], it["target"], pick([x for x in targets if x != it["target"]], 4, (it.get("id") or it["name"])),
        task_type="the model was reading a sentence that ends in a misspelled word; the options are candidates for the word that was meant", rules=TYPO_RULES))
# chain_intermediates: a few arithmetic steps applied to a number; the intermediate is the value after the first step. Chat, as the practice set's arithmetic.
for it in load("chain_intermediates"):
    mc = it["mc"][0]
    rows.append(question_row(f"chain-{it.get('id') or it['name']}", "chain", f"d{it['depth']}", it["prompt"], chat(it["prompt"]), str(mc["gold"]), str(it["answer"]), pick([str(o) for o in mc["options"] if o != mc["gold"]], 4, (it.get("id") or it["name"])),
        task_type="the model was asked to apply a few arithmetic steps to a starting number; the options are candidates for the value after the first step, which the model works out on the way to its answer", rules=BRIDGE_RULES))

cands = write_questions("data/cand.jsonl", rows)
print(Counter(q["family"] for q in cands.values()))

#%% harvest on NDIF: the active block entering all 48 visits at every token, as acts/local.
harvest_questions(list(cands.values()), "acts/cand")
