#%% E100, Tav side: generation prompts for the box, then future-word training rows for restart readers.
#   python e100_data.py gen     -> data/e100_gen.jsonl: FineWeb prefixes (documents 1000 to 3999 of sample-10BT with at least 128 tokens, the first 48 tokens) and chat requests for prose
#                                  on E95's topics (data/e95_topics.txt; a paragraph, a story or a description; no poems, sayings or riddles), each row {id, src, chat, ids}
#   python e100_data.py rows    -> data/e100_tr_end.jsonl, data/e100_tr_next.jsonl, data/e100_targets.json, data/e100_fw_tr.jsonl (see the rows cell)
import glob
import random
import re
import sys
from collections import Counter, defaultdict

from datasets import load_dataset
from transformers import AutoTokenizer

from mechtools import *

STAGE = sys.argv[1]
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
CHAT = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>{}<|end_message|><|message_model|><|content_text|>"
ASKS = ["Write a short paragraph about {}.", "Tell me a short story about {}.", "Describe {} in a few sentences."]

if STAGE == "gen":
    out = []
    n = 0
    for doc in load_dataset("HuggingFaceFW/fineweb", "sample-10BT", split="train", streaming=True):
        ids = tok(doc["text"], add_special_tokens=False)["input_ids"]
        if len(ids) < 128: continue
        n += 1
        if n <= 1000: continue
        out.append({"id": f"e100-fw-{n:05d}", "src": "fw", "chat": False, "ids": ids[:48]})
        if n == 3999: break
    topics = [l.strip() for l in open("data/e95_topics.txt") if l.strip()]
    for k, tp in enumerate(topics):
        for a, ask in enumerate(ASKS):
            out.append({"id": f"e100-ask-{k:03d}-{a}", "src": "ask", "chat": True, "ids": tok(CHAT.format(ask.format(tp)), add_special_tokens=False)["input_ids"]})
    with open("data/e100_gen.jsonl", "w") as f: f.writelines(json.dumps(q) + "\n" for q in out)
    print(f"{len(out)} prompts: {Counter(q['src'] for q in out)}; lengths {Counter(len(q['ids']) for q in out).most_common(5)}")

#%% rows: one row per read position inside the model's own text (E97's answer-first chat replies and plain continuations, and the box's continuations of data/e100_gen.jsonl)
# model_input = the prompt plus the continuation up to and including the read token, kept only if it tokenizes back to those ids. A target is a one-token word (the next token does not go
# on with letters), word-initial, alphabetic with 3 or more letters, not a stopword, and not a word (or its plural) of the text up to the read token; its delay is its index less the
# read token's (1 = the next token), at least 3.
#   END: read at a boundary token (one that ends in a newline or . , ; : ! ?); the target is the last word of the next line, sentence or clause (up to the next token with . ! ? ; : or
#        a newline), if that word is a target; delay at most 40.
#   NEXT: read at a boundary token or at a random token; the target is the first target word with delay 3 to 16.
# Each target word is capped at CAP rows per arm, each continuation at PER rows per arm. Split sel by prompt (id hash, 8%). Options: the gold and 4 other golds of the arm that are not
# words of the text. -> data/e100_tr_end.jsonl, data/e100_tr_next.jsonl (e55kind fut-<src>), data/e100_targets.json
STOP = set("""a about above after again against all also am an and any are aren't as at be because been before being below between both but by can cannot could did do does doing
down during each few for from further had has have having he her here hers herself him himself his how i if in into is it its itself just let me more most my myself no nor not now of off
on once only or other ought our ours ourselves out over own same she should so some such than that the their theirs them themselves then there these they this those through to too under
until up very was we were what when where which while who whom why will with would you your yours yourself yourselves one two three four five six seven eight nine ten first second last
next new many much may might must shall said says say get got make made like well even still yet ever never always often way back time times thing things really quite rather another
every each upon onto within without around across along among however although though since whether either neither yes okay sure here's there's it's that's let's use used using
can't don't won't isn't wasn't didn't doesn't etc via per""".split())
CAP, PER = 40, 6
if STAGE == "rows":
    sys.path.append("looped-lens-challenge/final-evals")
    from lens_eval import scoring
    import hashlib
    CT = "<|content_text|>"
    R = random.Random(0)
    dec = {}
    def d(i):
        if i not in dec: dec[i] = tok.decode([i])
        return dec[i]
    has_word = lambda text, w: re.search(rf"(?<!\w){re.escape(w.lower())}s?(?!\w)", text.lower()) is not None
    # sources: (id, src, chat, prompt ids, continuation ids cut at the first special token)
    src = []
    P97 = {q["id"]: q for q in map(json.loads, open("data/e97_prompts.jsonl"))}
    C97 = json.load(open("runs/e97/conts.json"))
    for i, c in C97.items():
        q = P97[i]
        key = "ans" if q["chat"] else "nat"
        src.append((i, "e97" + ("c" if q["chat"] else "p"), q["chat"], tok(q["model_input"] + CT * q["chat"], add_special_tokens=False)["input_ids"], c[key]))
    G = {q["id"]: q for q in map(json.loads, open("data/e100_gen.jsonl"))}
    for f in sorted(glob.glob("runs/e100/box/e100_conts_*.json")):
        for i, c in json.load(open(f)).items(): src.append((i, G[i]["src"], G[i]["chat"], G[i]["ids"], c))
    src = [(i, s, ch, p, c[:next((k for k, x in enumerate(c) if d(x).startswith("<|")), len(c))]) for i, s, ch, p, c in src]
    print(f"{len(src)} continuations: {Counter(s for _, s, _, _, _ in src)}")
    special = lambda x: d(x).startswith("<|")
    def word_at(c, j, prev_ok=True):
        """The word if c[j] is a one-token target-shaped word, else None."""
        s = d(c[j])
        w = s.strip()
        initial = s.startswith(" ") or j == 0 or d(c[j - 1]).endswith(("\n", " ", "\t", "(", '"', "“")) or special(c[j - 1])
        if not (initial and w.isalpha() and w.isascii() and len(w) >= 3 and w.lower() not in STOP): return None
        if j + 1 >= len(c) or d(c[j + 1])[:1].isalpha() or d(c[j + 1])[:1] in "'’-": return None
        return w
    is_bound = lambda s: s.rstrip(" ").endswith(("\n", ".", ",", ";", ":", "!", "?"))
    is_end = lambda s: any(x in s for x in ".!?;:\n")
    rows = {"end": [], "next": []}
    for i, s, ch, p, c in pbar(src, desc="rows"):
        text = tok.decode(p)
        before = [text]
        cand = {"end": [], "next": []}
        for k in range(len(c) - 3):
            before.append(d(c[k]))
            sofar = "".join(before)  # the text up to and including c[k]
            bound = is_bound(d(c[k]))
            if bound:
                q = next((j for j in range(k + 1, len(c)) if is_end(d(c[j]))), None)
                if q is not None:
                    js = [j for j in range(k + 1, q) if d(c[j]).strip()]
                    j = js[-1] if js else None
                    if j is not None and j - k >= 3 and j - k <= 40 and (w := word_at(c, j)) and not has_word(sofar, w): cand["end"].append((k, j, w))
            if bound or R.random() < 0.1:
                for j in range(k + 3, min(k + 17, len(c))):
                    w = word_at(c, j)
                    if w and not has_word(sofar, w):
                        cand["next"].append((k, j, w))
                        break
        for arm in cand:
            for k, j, w in R.sample(cand[arm], min(PER, len(cand[arm]))):
                rows[arm].append({"id": f"e100-{arm}-{i}-{k}", "src_id": i, "src": s, "chat": ch, "k": k, "delay": j - k, "gold": w, "ids": p + c[:k + 1], "reply": tok.decode(c[k + 1:j + 1])})
    by_norm = defaultdict(list)
    for j, x in enumerate(tok.batch_decode([[j] for j in range(len(tok))])): by_norm[scoring._norm(x)].append(j)
    targets = {}
    TASK = "the model was in the middle of writing a text; the options are candidates for a word it writes a few tokens later"
    RULES = "- The options are candidates for a word the model has not yet written. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"
    for arm, rs in rows.items():
        R.shuffle(rs)
        n_w, keep = Counter(), []
        for r in rs:
            if n_w[r["gold"].lower()] < CAP: n_w[r["gold"].lower()] += 1; keep.append(r)
        pool = sorted({r["gold"].lower() for r in keep})
        out, bad = [], Counter()
        for r in keep:
            mi = tok.decode(r["ids"])
            if tok(mi, add_special_tokens=False)["input_ids"] != r["ids"]: bad["retokenizes differently"] += 1; continue
            dis = []
            while len(dis) < 4:
                w = R.choice(pool)
                if w != r["gold"].lower() and w not in dis and not has_word(mi, w): dis.append(w)
            opts = [r["gold"].lower()] + dis
            R.shuffle(opts)
            ids = [sorted(by_norm[scoring._norm(o)]) for o in opts]
            assert all(ids), opts
            split = "sel" if int(hashlib.md5(r["src_id"].encode()).hexdigest(), 16) % 100 < 8 else "train"
            q = {"id": r["id"], "family": f"e100{arm}", "prompt": mi, "model_input": mi, "intermediate": r["gold"].lower(), "answer": r["gold"].lower(), "options": opts, "task_type": TASK, "rules": RULES,
                 "split": split, "e55kind": f"fut-{r['src']}", "e55chat": r["chat"], "delay": r["delay"], "reply": r["reply"], "src_id": r["src_id"]}
            out.append(q)
            targets[q["id"]] = {"gold": ids[opts.index(q["intermediate"])], "options": ids, "gold_index": opts.index(q["intermediate"])}
        with open(f"data/e100_tr_{arm}.jsonl", "w") as f: f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in out)
        print(f"{green}{arm}: {len(out)} rows{endc} (of {len(rs)} before the cap; dropped {dict(bad)}); by split {Counter(q['split'] for q in out)}; by kind {Counter(q['e55kind'] for q in out)}")
        print(f"  delays {Counter(min(q['delay'], 11) for q in out)}; {len(pool)} golds; most common {Counter(q['intermediate'] for q in out).most_common(15)}")
    json.dump(targets, open("data/e100_targets.json", "w"))

#%% fw <arm>: the FW arm's rows: 6,000 training rows of v10's reader's own kinds (data/e96_warm_tr.jsonl less ctx and poem, as E96's e96-w), all their sel rows, and 6,000 training rows and
# all sel rows of data/e100_tr_<arm>.jsonl -> data/e100_fw_tr.jsonl, data/e100_fw_targets.json (data/e96_targets.json plus data/e100_targets.json)
if STAGE == "fw":
    R = random.Random(1)
    warm = [q for q in map(json.loads, open("data/e96_warm_tr.jsonl")) if q["e55kind"] not in ("ctx", "poem")]
    fut = [json.loads(l) for l in open(f"data/e100_tr_{sys.argv[2]}.jsonl")]
    pick = lambda rs: R.sample([q for q in rs if q["split"] != "sel"], 6000) + [q for q in rs if q["split"] == "sel"]
    out = pick(warm) + pick(fut)
    R.shuffle(out)
    with open("data/e100_fw_tr.jsonl", "w") as f: f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in out)
    T = json.load(open("data/e96_targets.json")) | json.load(open("data/e100_targets.json"))
    json.dump({q["id"]: T[q["id"]] for q in out}, open("data/e100_fw_targets.json", "w"))
    print(f"{len(out)} rows: {Counter((q['e55kind'], q['split']) for q in out)}")
