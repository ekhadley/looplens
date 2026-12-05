#%% E12: the entries whose leaderboard scores are known, read on any question set from its harvested acts and scored as submissions.
# An entry is a list of lines (source, visit, rule): a lens, the visit it reads, and the token position rule of search.py. Each entry's per-family pass
# rates are set beside its leaderboard scores on datasets A, B and C, to see which local family behaves like which hidden dataset.
import json
import sys
import math
import re
import string
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file

from mechtools import *

from utils import tok, U, norm, local, logit_lens, fitted_jlens, TableJudge, STARTER_VISITS, data
from lens_eval.run import evaluate

def rule_positions(text):
    """{rule: token index}, as in search.py: the last token, the last '?' (else the last token), the token before it, the second to last token."""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    qs = [i for i, j in enumerate(ids) if "?" in tok.decode([j])]
    n = len(ids)
    return {"last": n - 1, "qmark": qs[-1] if qs else n - 1, "before_q": qs[-1] - 1 if qs else n - 1, "second_last": n - 2}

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
    return lens, list(range(48))

def ink_lens(file="ink_lens.safetensors", revision="21a090e0fa0c3e10e7c4c9d4eb4500b1a573080f"):
    """Peter Lu's ink lens (E8) at its visits, in our numbering (his visit v + 1)."""
    w = load_file(hf_hub_download("Peterlurf/ink-lens", file, revision=revision), device="cuda")
    his = sorted({int(k.split(".")[0][1:]) for k in w if re.fullmatch(r"v\d+", k.split(".")[0])})
    A, B, b, alpha = (t.stack([w[f"v{v}.{k}"].float() for v in his]) for k in ("A", "B", "b", "alpha"))
    def lens(model, h):
        rms = h.float() * h.float().pow(2).mean(-1, keepdim=True).rsqrt()
        return model.lm_head((alpha[:, None] * norm(h).float() + t.einsum("vdr,vre,ve->vd", B, A, rms) + b).bfloat16())
    return lens, [v + 1 for v in his]

SOURCES = {"sup": sup_lens(), "ink": ink_lens(), "jlens": (fitted_jlens(range(48)), list(range(48))), "logit": (logit_lens, list(range(48)))}

# Mohith's entries (github.com/mohi-devhub/looped-lens-challenge): the logit lens with special and punctuation-only tokens set to -inf before the top 10.
VOCAB = tok.batch_decode([[i] for i in range(len(U))])
EXCLUDED = t.tensor(sorted({i for i, s in enumerate(VOCAB) if (s.strip().startswith("<|") and s.strip().endswith("|>")) or all(c.isspace() or c in string.punctuation or unicodedata.category(c).startswith("P") for c in s.strip())} | set(tok.all_special_ids)), device="cuda")
def filtered_logit(model, h):
    scores = logit_lens(model, h).float()
    scores[:, EXCLUDED] = float("-inf")
    return scores

# sQQ's template lens (huggingface.co/serhii-honcharenko/inkling-2-mini-template-lens): for the state h leaving site s, read here as the state entering visit s + 1,
# z = h / scale[s], t = z + z A_s^T + b_s, ranked by 0.5 softmax(lm_head(norm(t))) + 0.5 softmax(lm_head(norm(h))).
TEMPLATE_SITES = [0, 12, 19, 33, 42, 43, 44, 45, 46]
def template_lens():
    w = load_file(hf_hub_download("serhii-honcharenko/inkling-2-mini-template-lens", "template_lens_sites.safetensors"), device="cuda")
    A = t.stack([w[f"A.{s}"].float() for s in TEMPLATE_SITES]); b = t.stack([w[f"b.{s}"].float() for s in TEMPLATE_SITES]); scale = w["scale"][TEMPLATE_SITES].float()
    def lens(model, h):
        h = h.float()
        z = h / scale[:, None]
        tt = z + t.einsum("vij,vj->vi", A, z) + b
        return 0.5 * logit_lens(model, tt.bfloat16()).float().softmax(-1) + 0.5 * logit_lens(model, h.bfloat16()).float().softmax(-1)
    return lens, [s + 1 for s in TEMPLATE_SITES]

SOURCES.update({"filt": (filtered_logit, list(range(48))), "tmpl": template_lens()})

# Pranav B's first entry: at visits 24, 34-36, 40, 41, 43-46, logit_lens(h at the read position) + 1.5 logit_lens(h at an anchor), the last prompt token
# before the read position that is not chat markup or in a list of function words.
ANCHOR_SKIP = {"word", ".", "answer", "in", "one", "the", "what", "is", "after", "before", "month", "day", "?", ",", "a", "an", "of", "to", "and"}
def anchor_position(ids):
    chosen = None
    for i, j in enumerate(ids[:-1]):
        s = tok.decode([j])
        if (s.startswith("<|") and s.endswith("|>")) or not s.strip() or s.strip().lower() in ANCHOR_SKIP:
            continue
        chosen = i
    return chosen if chosen is not None else len(ids) - 1
def pranav_cursor(q, acts):
    visits = [24, 34, 35, 36, 40, 41, 43, 44, 45, 46]
    anchor = anchor_position(tok(q["model_input"], add_special_tokens=False)["input_ids"])
    scores = logit_lens(local, acts[visits, -1].cuda()).float() + 1.5 * logit_lens(local, acts[visits, anchor].cuda()).float()
    return [{"layer": v, "tokens": [tok.decode([j]) for j in row]} for v, row in zip(visits, scores.topk(10).indices.tolist())]

# Entries with their leaderboard scores (A, B, C). An entry is a list of lines or a function (question, acts) -> readouts.
# combo is submission_combo (E11); ink-v1 is Peter Lu's entry of 2026-11-24 19:00 UTC, which read v1 alone (E8). The others are from the calibration sweep (E12).
ENTRIES = {
    "starter": ([("logit", v, "last") for v in STARTER_VISITS], (0.66, 0.5556, 0.77)),
    "ink-v1": ([("ink", v, "last") for v in [36, 43, 44, 45, 46]], (0.67, 0.9222, 0.86)),
    "combo": ([tuple(x) for x in json.load(open("runs/combo_found.json"))["plain|all"]], (0.67, 0.8556, 0.87)),
    "mohith-v0.1": ([("filt", v, "last") for v in [43, 44, 45, 46, 47]], (0.66, 0.5333, 0.73)),
    "mohith-v0.2a": ([("filt", 44, "last")], (0.64, 0.4889, 0.70)),
    "mohith-v0.5": ([("filt", v, "last") for v in STARTER_VISITS], (0.66, 0.60, 0.78)),
    "pranav-v1": ([("logit", 44, "last"), ("logit", 45, "last"), ("logit", 46, "qmark"), ("logit", 47, "last")], (0.66, 0.7667, 0.71)),
    "pranav-cursor": (pranav_cursor, (0.58, 0.6111, 0.79)),
    "sqq-template": ([("tmpl", s + 1, "last") for s in TEMPLATE_SITES], (0.56, 0.6889, 0.79)),
    "sup-e10": ([("sup", v, "last") for v in [4, 20, 24, 37, 43, 44, 45, 46]], None),
}

def entry_readouts(q, acts, lines):
    if callable(lines):
        return lines(q, acts)
    pos, cache, rows = rule_positions(q["model_input"]), {}, []
    for s, v, rule in lines:
        lens, visits = SOURCES[s]
        if (s, rule) not in cache:
            top = lens(local, acts[visits, pos[rule]].cuda()).float().topk(10).indices.tolist()
            cache[s, rule] = {u: [tok.decode([j]) for j in row] for u, row in zip(visits, top)}
        rows.append({"layer": v, "tokens": cache[s, rule][v]})
    return rows

def score_entry(questions, acts_dir, name, lines, judge_model="gpt-6-luna"):
    """Read the entry on every question's acts and score it as one submission. Judge calls are kept in runs/<name>/ and reused. Returns {id: result row}."""
    subs = [{"id": i, "readouts": entry_readouts(q, t.load(f"{acts_dir}/{i}.pt", mmap=True), lines)} for i, q in pbar(questions.items(), desc=name)]
    judge = TableJudge() if judge_model == "luna-table" else None
    if judge:
        print(f"{name}: luna has never judged {judge.unknown(questions, subs):.1%} of these tokens")
    card = ThreadPoolExecutor().submit(evaluate, subs, name=name, model=judge_model, judge=judge, questions=questions, out_dir=f"runs/{name}").result()
    print(f"{name}: judge calls made {card['run']['judge_calls_made']}, reused {card['run']['judge_calls_reused']}, cost ${card['run']['judge_cost_usd']}")
    return {r["id"]: r for r in map(json.loads, open(f"runs/{name}/results.jsonl"))}

def by_family(questions, results, key=lambda q: q["family"]):
    groups = defaultdict(list)
    for i, q in questions.items():
        groups[key(q)].append(results[i]["pass"])
    return {g: (int(sum(v)), len(v)) for g, v in sorted(groups.items())}

#%% every entry on a question set, judged by gpt-6-luna: python calib.py <set> <acts dir>, with <set> a file in data/ (cand, broad, clean)
if __name__ == "__main__":
    which, acts_dir = sys.argv[1], sys.argv[2]
    questions = data.read_questions(f"data/{which}.jsonl")
    key = (lambda q: q["family"]) if which != "broad" else (lambda q: q["groups"]["kind"])
    table = {}
    for entry, (lines, lb) in ENTRIES.items():
        res = score_entry(questions, acts_dir, f"{which}_{entry}", lines)
        table[entry] = by_family(questions, res, key)
    fams = sorted(next(iter(table.values())))
    print(f"{'entry':14s} " + " ".join(f"{f[:7]:>7s}" for f in fams) + "   LB A/B/C")
    for entry, counts in table.items():
        lb = ENTRIES[entry][1]
        print(f"{entry:14s} " + " ".join(f"{counts[f][0] / counts[f][1]:7.2f}" for f in fams) + (f"   {lb[0]:.2f} {lb[1]:.2f} {lb[2]:.2f}" if lb else ""))
    json.dump(table, open(f"runs/calib_table_{which}.json", "w"))
