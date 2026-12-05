#%% E13 votes: every line (lens, visit, rule) of the four E11 lenses judged once with the luna table.
# `python onepos_judge.py clean` judges the four E11 rules on all 1,318 questions of data/clean.jsonl (runs/onepos_votes.json, read by onepos_bench.py).
# `python onepos_judge.py chat` judges the chat-turn rules (CHAT_RULES) on every chat prompt of data/clean.jsonl, data/broad.jsonl, data/cand.jsonl and data/chatwrap.jsonl (runs/onepos_chat_votes_<set>.json, read by onepos_chat.py); `python onepos_judge.py chat clean broad cand` names the sets.
# Each file holds V[question, line]: the voted option's index, or -1.
import json
import sys

from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file
from concurrent.futures import ThreadPoolExecutor

from mechtools import *

from utils import tok, U, norm, local, load_set, logit_lens, fitted_jlens, TableJudge, data
from lens_eval.run import evaluate
from onepos_chat import LINEUPS

VOCAB = tok.batch_decode([[i] for i in range(len(U))])
CHAT_RULES = ["last", "qmark", "content", "stmt", "before_stmt"]

def rule_positions(text):
    """{rule: token index}. The E11 rules, as in search.py and combo.py: the last token, the last '?' (else the last token), the token before it, the second to last token.
    The chat-turn rules, for a prompt that ends in a user turn (else the last token): content, the user turn's last token (before its <|end_message|>); stmt, the last token before content
    that ends a sentence ('.', '?' or '!'), else content; before_stmt, the token before stmt, else content. On "Name the sport that X plays. Answer in one word." stmt is the first '.'."""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    words = [tok.decode([j]) for j in ids]
    qs = [i for i, w in enumerate(words) if "?" in w]
    n = len(ids)
    pos = {"last": n - 1, "qmark": qs[-1] if qs else n - 1, "before_q": qs[-1] - 1 if qs else n - 1, "second_last": n - 2}
    if "<|end_message|>" not in words or not text.endswith("<|message_model|>"):
        return pos | {r: n - 1 for r in ("content", "stmt", "before_stmt")}
    content = max(i for i, w in enumerate(words) if w == "<|end_message|>") - 1
    start = max(i for i, w in enumerate(words) if w == "<|content_text|>")
    ends = [i for i in range(start + 1, content) if words[i].strip()[-1:] in (".", "?", "!")]
    return pos | {"content": content, "stmt": ends[-1] if ends else content, "before_stmt": ends[-1] - 1 if ends else content}

def sup_lens(name="J256o-at"):
    """sup-jlens-tr3271-r256o at all 48 visits, as in combo.py."""
    with safe_open(f"runs/sup/{name}.safetensors", "pt", device="cuda") as f:
        P = {k: f.get_tensor(k).float() for k in ("A", "B", "b", "alpha")}
    with safe_open(hf_hub_download("eekay/looplens-jlens", "jlens-final-fw160/jlens.safetensors"), "pt") as f:
        J = t.stack([f.get_slice("J_mean")[6 if u in (18, 30) else u] for u in range(48)]).cuda().float()
    def lens(model, h):
        h = h.float()
        rms = h * h.pow(2).mean(-1, keepdim=True).rsqrt()
        return model.lm_head((P["alpha"][:, None] * norm(t.einsum("vij,vj->vi", J, h).bfloat16()).float() + t.einsum("vdr,vre,ve->vd", P["B"], P["A"], rms) + P["b"]).bfloat16())
    return lens

def ink_lens():
    """Peter Lu's ink lens v1 at its 5 visits (our numbering 36, 43-46), as in combo.py."""
    w = load_file(hf_hub_download("Peterlurf/ink-lens", "ink_lens.safetensors", revision="21a090e0fa0c3e10e7c4c9d4eb4500b1a573080f"), device="cuda")
    his = sorted({int(k.split(".")[0][1:]) for k in w})
    A, B, b, alpha = (t.stack([w[f"v{v}.{k}"].float() for v in his]) for k in ("A", "B", "b", "alpha"))
    def lens(model, h):
        rms = h.float() * h.float().pow(2).mean(-1, keepdim=True).rsqrt()
        return model.lm_head((alpha[:, None] * norm(h).float() + t.einsum("vdr,vre,ve->vd", B, A, rms) + b).bfloat16())
    return lens, [v + 1 for v in his]

SOURCES = {"sup": (sup_lens(), list(range(48))), "ink": ink_lens(), "jlens": (fitted_jlens(range(48)), list(range(48))), "logit": (logit_lens, list(range(48)))}

def judge(questions, acts_dir, rules, name, out):
    """Judge every line of SOURCES at each rule on questions with the luna table (runs/<name>_<lens>/), and save {"ids", "lines", "V"} to out."""
    ids, lines, votes = list(questions), [(s, v, rule) for s, (_, visits) in SOURCES.items() for v in visits for rule in rules], {}
    for s, (lens, visits) in SOURCES.items():
        subs, where = [], {}
        for i in pbar(ids, desc=s):
            acts, pos = t.load(f"{acts_dir}/{i}.pt", mmap=True), rule_positions(questions[i]["model_input"])
            for p in {pos[r] for r in rules}:
                toks = dict(zip(visits, [[VOCAB[j] for j in row] for row in lens(local, acts[visits, p].cuda()).topk(10).indices.tolist()]))
                for v0 in range(0, len(visits), 10):
                    where[f"{i}@{p}#{v0}"] = i
                    subs.append({"id": f"{i}@{p}#{v0}", "readouts": [{"layer": v, "tokens": toks[v]} for v in visits[v0:v0 + 10]]})
        judge, qs = TableJudge(), {k: questions[i] for k, i in where.items()}
        print(f"{name} {s}: luna has never judged {judge.unknown(qs, subs):.1%} of these tokens against their options")
        ThreadPoolExecutor().submit(evaluate, subs, name=f"{name}_{s}", model="luna-table", judge=judge, questions=qs, out_dir=f"runs/{name}_{s}").result()
        by_key = {r["id"]: r["layer_votes"] for r in map(json.loads, open(f"runs/{name}_{s}/results.jsonl"))}
        for i in ids:
            pos = rule_positions(questions[i]["model_input"])
            for v in visits:
                for rule in rules:
                    o = by_key[f"{i}@{pos[rule]}#{visits.index(v) // 10 * 10}"].get(str(v))
                    votes[s, i, v, rule] = questions[i]["options"].index(o) if o else -1
    json.dump({"ids": ids, "lines": lines, "V": [[votes[s, i, v, rule] for s, v, rule in lines] for i in ids]}, open(out, "w"))

#%% the E11 rules on data/clean.jsonl
if sys.argv[1] == "clean":
    judge(load_set("all"), "acts/local", ["last", "qmark", "before_q", "second_last"], "onepos", "runs/onepos_votes.json")

def chat_set(k):
    """(questions, acts dir) of a set, its chat prompts only."""
    qs, acts_dir = {"clean": lambda: (load_set("all"), "acts/local"), "broad": lambda: (data.read_questions("data/broad.jsonl"), "acts/cand"), "cand": lambda: (data.read_questions("data/cand.jsonl"), "acts/cand"),
                    "chatwrap": lambda: ({r["id"]: r for r in map(json.loads, open("data/chatwrap.jsonl"))}, "acts/cand")}[k]()
    return {i: q for i, q in qs.items() if q["model_input"].endswith("<|message_model|>")}, acts_dir

#%% the chat-turn rules on every chat prompt of the sets named after "chat": clean (the test set's readout questions, acts/local), and broad, cand and chatwrap (acts/cand; chatwrap gated or not).
if sys.argv[1] == "chat":
    for k in sys.argv[2:]:
        qs, acts_dir = chat_set(k)
        judge(qs, acts_dir, CHAT_RULES, f"onepos_chat_{k}", f"runs/onepos_chat_votes_{k}.json")

#%% `python onepos_judge.py luna <set> <lineup>@<rule> ...`: lineups of onepos_chat.LINEUPS read at one rule, as whole submissions judged by gpt-6-luna (runs/onepos_luna_<set>_<lineup>_<rule>/).
if sys.argv[1] == "luna":
    qs, acts_dir = chat_set(sys.argv[2])
    for arg in sys.argv[3:]:
        name, rule = arg.split("@")
        subs = []
        for i, q in pbar(qs.items(), desc=arg):
            acts, p = t.load(f"{acts_dir}/{i}.pt", mmap=True), rule_positions(q["model_input"])[rule]
            top = {s: dict(zip(SOURCES[s][1], SOURCES[s][0](local, acts[SOURCES[s][1], p].cuda()).topk(10).indices.tolist())) for s in {s for s, _ in LINEUPS[name]}}
            subs.append({"id": i, "readouts": [{"layer": v, "tokens": [VOCAB[j] for j in top[s][v]]} for s, v in LINEUPS[name]]})
        run = f"onepos_luna_{sys.argv[2]}_{name.replace(' ', '')}_{rule}"
        card = ThreadPoolExecutor().submit(evaluate, subs, name=run, model="gpt-6-luna", questions=qs, out_dir=f"runs/{run}").result()
        print(f"{run}: cost ${card['run']['judge_cost_usd']}")
