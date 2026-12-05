import hashlib
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
import urllib.request
from datetime import date
from glob import glob
from types import SimpleNamespace

import nnsight
from huggingface_hub import hf_hub_download
from nnsight import CONFIG, TransformersModel
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopRMSNorm

from mechtools import *

sys.path.append("looped-lens-challenge/final-evals")  # the leaderboard's own scoring code
from lens_eval import data, prompts, scoring
from lens_eval.run import evaluate

CONFIG.set_default_api_key(os.environ["NDIF_KEY"])
model = TransformersModel("thinkingmachines/Inkling-2-Mini")  # config, tokenizer and module tree only. The weights stay on NDIF.
tok = model.tokenizer

def fetch_tensors(names):
    """Named BF16 tensors from the model's checkpoint on the Hub, by range request. The whole file is 19.5 GB."""
    def get(a, b): return urllib.request.urlopen(urllib.request.Request("https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/model-00001-of-00001.safetensors", headers={"Range": f"bytes={a}-{b - 1}"})).read()
    n = int.from_bytes(get(0, 8), "little")
    header = json.loads(get(8, 8 + n))
    return {k: t.frombuffer(bytearray(get(*(8 + n + o for o in header[k]["data_offsets"]))), dtype=t.bfloat16).reshape(header[k]["shape"]) for k in names}

# The final norm and unembedding, held locally. `local` stands in for the model in lens(model, h), so a lens runs here on harvested vectors.
if not os.path.exists("weights/unembed.safetensors"):
    os.makedirs("weights", exist_ok=True)
    save_file(fetch_tensors(["model.llm.unembed.weight", "model.llm.norm.weight"]), "weights/unembed.safetensors")
W = load_file("weights/unembed.safetensors", device="cuda")
norm = Inkling2LoopRMSNorm(2304)
norm.weight.data = W["model.llm.norm.weight"]
U = W["model.llm.unembed.weight"][:200058]  # the checkpoint pads the vocabulary to 201024 rows
local = SimpleNamespace(lm_head=lambda x: x @ U.T, model=SimpleNamespace(language_model=SimpleNamespace(norm=norm)))

STARTER_VISITS = [12, 24, 34, 35, 36, 43, 44, 45, 46, 47]
PRACTICE_RULES = "- The options are candidate answers to the model's task. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"

def chat(prompt, effort=0):
    """The prompt in the model's chat format with the reply started, as the challenge's questions are. effort is 0 to 0.99, or a name: none, minimal, low, medium, high, xhigh, max."""
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, reasoning_effort=effort) + "<|message_model|>"

def to_ids(text):
    return tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"]

def gen(texts, max_new_tokens=64, per_request=25, **kwargs):
    """Generate on NDIF from raw strings. Returns each completion only, with special tokens shown. A single string gives a single string. kwargs go to the model's generate (do_sample, temperature, ...)."""
    single = isinstance(texts, str)
    all_ids = [to_ids(x) for x in ([texts] if single else texts)]
    outs = []
    for i in pbar(range(0, len(all_ids), per_request), desc="generate", disable=single):
        got = []
        with model.session(remote=True):
            for ids in all_ids[i:i + per_request]:
                with model.generate({"input_ids": ids, "attention_mask": t.ones_like(ids)}, max_new_tokens=max_new_tokens, **kwargs) as tracer:
                    got.append(tracer.result.cpu())
            nnsight.save(got)
        outs += got
    texts_out = [tok.decode(out[0, ids.shape[1]:]) for ids, out in zip(all_ids, outs)]
    return texts_out[0] if single else texts_out

def logit_lens(model, h):
    """The starter lens: the model's final norm and unembedding applied to h ([d_model]). Returns [vocab] scores."""
    return model.lm_head(model.model.language_model.norm(h))

def fitted_jlens(visits, estimator="J_mean"):
    """jlens-final-fw160 (fit_jlens.py), read at these visits: one matrix per visit, from the state entering the visit to the final state that goes into llm.norm.
    The lens takes h as [len(visits), d_model], one row per visit in this order. J_mean is the paper's estimator and J_last the same-position one.
    The file's matrices are in box_utils.run_visits order, where the state entering visit u is source u, or source 6 (the prelude output) for visits 18 and 30."""
    with safe_open(hf_hub_download("eekay/looplens-jlens", "jlens-final-fw160/jlens.safetensors"), "pt") as f:
        Jv = t.stack([f.get_slice(estimator)[6 if u in (18, 30) else u] for u in visits]).cuda().float()
    return lambda model, h: logit_lens(model, t.einsum("vij,vj->vi", Jv, h.float()).to(t.bfloat16))

def visit_address(v):
    """Visit 0-47 -> (layer, pass). Layers 6-17 run three times."""
    return (v, 0) if v < 6 else (6 + (v - 6) % 12, (v - 6) // 12) if v < 42 else (v - 24, 0)

def harvest(text):
    """Run text on NDIF and return the active block entering each of the 48 visits at every token: [visit, seq, d_model]."""
    ids = to_ids(text)
    acts = []
    with model.trace({"input_ids": ids, "attention_mask": t.ones_like(ids)}, remote=True) as tracer:
        for layer, p in map(visit_address, range(48)):
            for _ in tracer.iter[p]:
                acts.append(model.model.language_model.layers[layer].input[0].cpu())
        acts = acts.save()
    return t.stack(acts)

def harvest_questions(questions, out_dir, per_request=32):
    """harvest each question's model_input into out_dir/<id>.pt, several forward passes per NDIF request. Questions already on disk are skipped."""
    os.makedirs(out_dir, exist_ok=True)
    todo = [q for q in questions if not os.path.exists(f"{out_dir}/{q['id']}.pt")]
    for i in pbar(range(0, len(todo), per_request), desc=f"harvest {out_dir}"):
        batch = todo[i:i + per_request]
        acts = []
        with model.session(remote=True):
            for ids in [to_ids(q["model_input"]) for q in batch]:
                with model.trace({"input_ids": ids, "attention_mask": t.ones_like(ids)}) as tracer:
                    per_visit = []
                    for layer, p in map(visit_address, range(48)):
                        for _ in tracer.iter[p]:
                            per_visit.append(model.model.language_model.layers[layer].input[0].cpu())
                acts.append(per_visit)
            nnsight.save(acts)
        for q, per_visit in zip(batch, acts):
            t.save(t.stack(per_visit), f"{out_dir}/{q['id']}.pt")

def read(acts, lens=logit_lens, visits=range(48), pos=-1, k=10):
    """Apply lens(model, h) on this machine to harvested acts at token pos. Returns the top k tokens per visit: {visit: [tokens]}."""
    top = lens(local, acts[list(visits), pos].cuda()).float().topk(k).indices.tolist()
    return {v: [tok.decode([i]) for i in row] for v, row in zip(visits, top)}

def question_row(id, family, kind, prompt, model_input, intermediate, answer, distractors, task_type, rules=PRACTICE_RULES, **extra):
    """One question in the practice set's row format. The options are the intermediate and its distractors in an order seeded by the id."""
    assert "/" not in id, f"{id}: ids are file names"
    ids = to_ids(model_input)[0].tolist()
    options = [intermediate, *distractors]
    assert len(set(options)) == 5, f"{id}: options {options}"
    random.Random(id).shuffle(options)
    return {"id": id, "family": family, "prompt": prompt, "model_input": model_input, "read_position": len(ids) - 1, "read_token": tok.decode([ids[-1]]), "intermediate": intermediate, "answer": answer, "options": options, "task_type": task_type, "rules": rules, "groups": {"kind": kind}, **extra}

def write_questions(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return data.read_questions(path)  # the leaderboard's own loader, as a format check

def parse_judge_prompt(user):
    """A judge call's user message, back as ({line label: [tokens]}, {option letter: option})."""
    readout, options = user.split("\nOPTIONS:")
    lines = {row[1]: row[4:].split(" | ") for row in readout.split("best first):\n", 1)[1].split("\n") if row[:1] == "["}
    return lines, dict(re.findall(r"^([A-E])\. (.*)$", options, re.M))

def luna_table(min_rate=0.5):
    """The (token, option) pairs that the luna judge counts as naming, from every luna judge call kept under runs/. Both are normalized as the scoring code does it.
    A pair is in if luna named the option with the token on at least min_rate of the lines where it could have: lines that hold the token, leaving out those where luna named the option with another token only.
    Also returns {option: every token luna has judged against it}."""
    named, could, judged, seen = Counter(), Counter(), [], defaultdict(set)
    for call in (c for path in glob("runs/*/judge_calls.jsonl") for c in map(json.loads, open(path)) if c["model"] == "gpt-6-luna" and c["parsed"]):
        lines, options = parse_judge_prompt(call["user"])
        lines, options = {k: {scoring._norm(x) for x in v} for k, v in lines.items()}, {k: scoring._norm(o) for k, o in options.items()}
        for option in options.values():
            seen[option].update(*lines.values())
        cites = defaultdict(set)  # (line, option): the tokens luna named the option with on that line
        for ln in call["parsed"]["lines"]:
            label = str(ln.get("line", "")).strip("[] ")
            for e in ln.get("named") or []:
                token, option = scoring._norm(e.get("token", "")), options.get(str(e.get("option", "")).strip().upper()[:1])
                if option and token in lines.get(label, ()):
                    cites[label, option].add(token)
        named.update((token, option) for (_, option), tokens in cites.items() for token in tokens)
        judged.append((lines, options, cites))
    tokens_naming = defaultdict(set)
    for token, option in named:
        tokens_naming[option].add(token)
    for lines, options, cites in judged:
        for label, tokens in lines.items():
            for option in options.values():
                cited = cites.get((label, option), ())
                could.update((token, option) for token in tokens & tokens_naming[option] if token in cited or not cited)
    return {pair for pair, n in named.items() if n / could[pair] >= min_rate}, seen

class TableJudge:
    """A free stand-in for the luna judge with no run-to-run noise: a token names an option if the two are equal after normalizing, or the pair is in luna_table().
    It knows only the tokens that some luna-judged run has shown, so a lens that reads unfamiliar tokens is scored low until one of its runs is judged by luna.
    The model name ends in a hash of the table, so a run's cached verdicts are not reused after the table changes."""
    def __init__(self):
        self.table, self.seen = luna_table()
        self.model = "luna-table-" + hashlib.sha1(str(sorted(self.table)).encode()).hexdigest()[:8]

    def names(self, token, option):
        token, option = scoring._norm(token), scoring._norm(option)
        return token == option or (token, option) in self.table

    def unknown(self, questions, subs):
        """The share of the submissions' tokens that luna has never judged against their question's options, so the table can only say they name nothing.
        It was 3 to 6% for a new visit set of a lens with luna-judged runs and 31% for a new family of lens (E6). When it is high, score the run with gpt-6-luna."""
        known = [all(scoring._norm(x.replace("\n", "\\n")) in self.seen[scoring._norm(o)] for o in questions[s["id"]]["options"]) for s in subs for r in s["readouts"] for x in r["tokens"]]
        return 1 - float(np.mean(known))

    async def map(self, system, user):
        lines, options = parse_judge_prompt(user)
        parsed = {"lines": [{"line": label, "named": [{"option": letter, "token": x} for x in tokens for letter, o in options.items() if self.names(x, o)]} for label, tokens in lines.items()]}
        return {"parsed": parsed, "raw": "", "attempts": 1, "error": None, "cost": 0.0}

def score_lens(questions, acts_dir, name, lens=logit_lens, visits=STARTER_VISITS, pos=-1, judge_model="luna-table", label=None):
    """Read every question's harvested acts with the lens at the given visits and score them with the leaderboard's own evaluate. Judge calls are kept in runs/<name>/ and reused. Returns (score card, {id: result row}).
    pos is one token position for every question, or a dict {id: position}.
    judge_model: "luna-table" is TableJudge, free. It prints the share of tokens luna has never judged (TableJudge.unknown), and a high share calls for a gpt-6-luna run. "gpt-6-luna" is the leaderboard's judge, paid, and its calls extend the table. "string-match" is free: a token names an option only if it equals it.
    label puts the run on the dashboard: it goes to runs/<name>/meta.json, which dashboard.py reads. It is <lens>/<visits>@<position>, as CLAUDE.md describes (say "logit/starter@last")."""
    subs = [{"id": i, "readouts": [{"layer": v, "tokens": toks} for v, toks in read(t.load(f"{acts_dir}/{i}.pt"), lens=lens, visits=visits, pos=pos[i] if isinstance(pos, dict) else pos).items()]} for i in pbar(questions, desc=f"read {name}")]
    judge = TableJudge() if judge_model == "luna-table" else None
    if judge:
        print(f"{name}: luna has never judged {judge.unknown(questions, subs):.1%} of these tokens against their options")
    card = ThreadPoolExecutor().submit(evaluate, subs, name=name, model=judge_model, judge=judge, questions=questions, out_dir=f"runs/{name}").result()  # evaluate starts its own event loop, so it gets its own thread: a kernel already has one running
    results = {r["id"]: r for r in map(json.loads, open(f"runs/{name}/results.jsonl"))}
    if label:
        json.dump({"label": label, "visits": list(visits), "pos": pos, "judge": card["run"]["judge_model"], "date": str(date.today())}, open(f"runs/{name}/meta.json", "w"))
    return card, results

def answer_prompt(prompt):
    """A chat question with the reply's answer channel opened, so that the model answers without thinking first. For checking what the model answers; the test questions themselves stop at <|message_model|>."""
    return chat(prompt) + "<|content_text|>"

def gen_cached(texts, path, per_request=60, **kwargs):
    """gen, with completions kept in a json file at path as {text: completion}. Only texts not yet in the file are run."""
    done = json.load(open(path)) if os.path.exists(path) else {}
    todo = [x for x in dict.fromkeys(texts) if x not in done]
    for i in pbar(range(0, len(todo), per_request), desc=f"generate {path}"):
        chunk = todo[i:i + per_request]
        done.update(zip(chunk, gen(chunk, per_request=per_request, **kwargs)))
        json.dump(done, open(path, "w"), ensure_ascii=False)
    return [done[x] for x in texts]

def says(completion, forms, first=False):
    """The first of the forms ("a|b|c") that the model's reply contains as whole words, ignoring case, punctuation and a plural s, or None. first=True: the reply has to start with it."""
    words = re.sub(r"[^\w\s'-]", " ", re.sub(r"<\|[^|]*\|>", " ", completion.split("<|end_message|>")[0])).lower().split()
    words = words[1:] if words[:1] == ["the"] else words
    singular = [w.removesuffix("s") for w in words]
    for form in forms.split("|"):
        fw = form.lower().split()
        if any(fw in (words[i:i + len(fw)], singular[i:i + len(fw)]) for i in ([0] if first else range(len(words)))):
            return form

def split_of(subject):
    """dev or holdout, by a hash of the question's subject: every question about one subject lands on the same side. A third are holdout."""
    return "holdout" if int(hashlib.md5(subject.encode()).hexdigest(), 16) % 3 == 0 else "dev"

ENTITY_KINDS = ("athlete", "landmark", "musician")
# The headline stands in for the leaderboard's datasets B and C (E12): B by the readout family, entity and processing questions weighted 58/42 (the mix
# that fits the nine calibration entries' B scores best), C by the two-hop family. Hidden dataset A is not identified, so nothing stands in for it. Typo and
# multilingual are scored but left out: neither tracks a hidden dataset. The two-hop half takes workspace-bench's questions and the fresh ones (freshhop.py),
# whose relations and wordings the sup training set does not use; the test set's first two-hop questions (source "new") share their templates with the
# training set and overrate the sup lenses, so they are scored but left out.
WEIGHTS = {"readout-entity": 0.58 / 2, "readout-processing": 0.42 / 2, "multihop": 1 / 2}

def stratum(q):
    """The headline stratum a question belongs to: readout-entity, readout-processing (arithmetic, days, months), multihop (workspace-bench and fresh two-hop questions), or None (the rest)."""
    if q["family"] == "readout":
        return "readout-entity" if q["groups"]["kind"] in ENTITY_KINDS else "readout-processing"
    return "multihop" if q["family"] == "multihop" and q["source"] != "new" else None

def headline(questions, results):
    """The headline score: the WEIGHTS-weighted mean of the strata's pass rates. Also returns (passed, n) per stratum."""
    by = {s: [results[i]["pass"] for i, q in questions.items() if stratum(q) == s] for s in WEIGHTS}
    return float(sum(WEIGHTS[s] * np.mean(v) for s, v in by.items())), {s: (int(sum(v)), len(v)) for s, v in by.items()}

def compare_lenses(questions, results_a, results_b, n_boot=10000):
    """Two lenses scored on the same questions (the result rows from score_lens): each one's headline score, and b minus a with a 95% bootstrap interval. The bootstrap resamples questions within each stratum and keeps the two lenses paired. only_a and only_b count the questions that just one lens passes."""
    rng = np.random.default_rng(0)
    passes = {s: np.array([[results_a[i]["pass"], results_b[i]["pass"]] for i, q in questions.items() if stratum(q) == s], dtype=float) for s in WEIGHTS}
    diffs = sum(WEIGHTS[s] * (p[rng.integers(0, len(p), (n_boot, len(p)))].mean(1) @ [-1, 1]) for s, p in passes.items())
    a, b = (sum(WEIGHTS[s] * p[:, k].mean() for s, p in passes.items()) for k in (0, 1))
    return {"a": float(a), "b": float(b), "diff": float(b - a), "ci95": np.percentile(diffs, [2.5, 97.5]).tolist(), "only_a": {s: int((p[:, 0] > p[:, 1]).sum()) for s, p in passes.items()}, "only_b": {s: int((p[:, 1] > p[:, 0]).sum()) for s, p in passes.items()}}

def load_set(which="dev", path="data/clean.jsonl"):
    """The cleaned local test set, the primary local test, or one split of it: dev (for decisions), holdout (for confirming them), or all."""
    questions = data.read_questions(path)
    return {i: q for i, q in questions.items() if which == "all" or q["split"] == which}
