#%% E5: aggregates for the logit lens, taken over states before the readout or over scores after it. Every variant is a whole submission (at most 10 readouts
# of 10 tokens) built from the starter visits at the last token, and is scored on the local test set with the free luna-table judge (utils.TableJudge).
import json
import re
import textwrap
import urllib.request
from glob import glob
from types import SimpleNamespace

from plotly.subplots import make_subplots
from safetensors.torch import load_file, save_file

from mechtools import *

from utils import load_set, score_lens, headline, compare_lenses, parse_judge_prompt, TableJudge, logit_lens, local, tok, U, norm, scoring, prompts, STARTER_VISITS

S = STARTER_VISITS
CORE, CODA, LATE = [12, 24, 34, 35, 36], [43, 44, 45, 46, 47], list(range(30, 48))
BLOCK_STARTS = [0, 6, 12, 18, 24, 30, 36, 42]  # the state entering one of these visits is the finished sum of the block before it
E3_LINES = [(int(v), rule) for v, rule in (x.split("@") for x in json.load(open("runs/dev_search_mixed/meta.json"))["pos"].split(", "))]
D = U.shape[1]
t.set_grad_enabled(False)  # the norm's weight is a Parameter, so sums over questions would otherwise keep every question's graph

if not os.path.exists("weights/output_query.safetensors"):  # the query of llm.final_input, which weights the blocks in the model's final mix. Float32 in the checkpoint.
    get = lambda a, b: urllib.request.urlopen(urllib.request.Request("https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/model-00001-of-00001.safetensors", headers={"Range": f"bytes={a}-{b - 1}"})).read()
    n = int.from_bytes(get(0, 8), "little")
    a, b = json.loads(get(8, 8 + n))["model.llm.attn_res.output_query"]["data_offsets"]
    save_file({"query": t.frombuffer(bytearray(get(8 + n + a, 8 + n + b)), dtype=t.float32)}, "weights/output_query.safetensors")
QUERY = load_file("weights/output_query.safetensors", device="cuda")["query"]

U32 = U.float()
VOCAB = [tok.decode([i]) for i in pbar(range(U.shape[0]), desc="decode vocabulary")]
WORD = [scoring._norm(s) for s in VOCAB]  # the leaderboard's normal form: lower case, no spaces or punctuation
GROUP = t.tensor(np.unique(WORD, return_inverse=True)[1], device="cuda")  # tokens with the same normal form share a group
JUNK = t.tensor([w == "" or bool(re.fullmatch(r"<\|.*\|>", s)) for s, w in zip(VOCAB, WORD)], device="cuda")  # special tokens, and tokens that are only spaces and punctuation
SHOWN = [s.replace("\n", "\\n") for s in VOCAB]  # a token as the judge's prompt shows it
SHOWN_WORD = [scoring._norm(s) for s in SHOWN]
JUDGE = TableJudge()
SEEN = {scoring._norm(x) for path in glob("runs/*/judge_calls.jsonl") for call in map(json.loads, open(path)) if call["model"] == "gpt-6-luna" and call["parsed"] for line in parse_judge_prompt(call["user"])[0].values() for x in line}  # every token that luna has judged. The table can say nothing about the others.

def lens(h):
    """The logit lens in float32: [..., d_model] -> [..., vocab]."""
    return norm(h) @ U32.T

def rn(x):
    """x at RMS 1, as the model's block mixes normalize a block."""
    return x * t.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)

def passes(q, readouts):
    """The leaderboard's verdict under the luna-table judge: a token names an option if the two are equal after normalizing or the pair is in the judge's table. readouts: lists of token ids, best first."""
    options = [scoring._norm(o) for o in q["options"]]
    names = lambda i: [{"option": prompts.OPTION_LETTERS[k], "token": SHOWN[i]} for k, o in enumerate(options) if SHOWN_WORD[i] == o or (SHOWN_WORD[i], o) in JUDGE.table]
    rows = [{"layer": k, "tokens": [VOCAB[i] for i in ids]} for k, ids in enumerate(readouts)]
    lines = [{"line": prompts.LINE_LABELS[k], "named": [e for i in ids for e in names(i)]} for k, ids in enumerate(readouts)]
    return scoring.score_question(q, rows, {"lines": lines})["pass"]

def completed(v):
    """The visits whose entering state is a completed block while visit v runs: the embedding, the prelude sum, and the sums that this pass's core blocks have finished."""
    if v <= 6:
        return [0][:v]
    if v >= 43:
        return [0, 6, 36, 42]
    start = 6 + 12 * ((v - 7) // 12)  # this pass's first core visit
    return [0, 6] + [start + 6] * (v > start + 6)

def mix(c, v, weights="model", skip=0):
    """The state at visit v mixed as llm.final_input mixes: a weighted sum of the completed blocks and the active block, each at RMS 1. skip leaves out that many of the earliest blocks."""
    X = rn(c.last[(completed(v) + [v])[skip:]])
    w = (X @ QUERY * D ** -0.5).softmax(0) if weights == "model" else t.ones(len(X), device="cuda") / len(X)
    return w @ X

def merge(lp):
    """Scores in which each word's probability is summed over its tokens (GROUP) and carried by its most probable token. The word's other tokens get -inf."""
    p = lp.exp()
    total = t.zeros(len(p), int(GROUP.max()) + 1, device="cuda").index_add_(1, GROUP, p)
    best = t.zeros_like(total).scatter_reduce_(1, GROUP.expand_as(p), p, "amax")
    return t.where(p == best[:, GROUP], total[:, GROUP], -t.inf)

def top50(scores, lp):
    """scores, kept only on each row's 50 most probable tokens under lp."""
    return scores.masked_fill(lp < lp.topk(50).values[:, -1:], -t.inf)

def agreeing(c, least=None, keep=None):
    """The starter readouts that agree with the pooled readout (mean log-probability over the starter visits), by tokens shared between the two top tens: those sharing at least `least`, or the `keep` that share the most."""
    pooled = set(c.lp[S].mean(0).topk(10).indices.tolist())
    shared = t.tensor([len(pooled & set(row)) for row in c.lp[S].topk(10).indices.tolist()])
    rows = shared.topk(keep).indices if keep else (shared >= least).nonzero()[:, 0]
    return c.lp[S][rows if len(rows) else shared.argmax()[None]]

def core_passes(c, f):
    """The starter states, with f(visit) in place of the three pass-3 core states."""
    return t.stack([f(v) if v in (34, 35, 36) else c.last[v] for v in S])

# (idea, name, fn). fn(c) returns [readouts, vocab] scores, and each row's top 10 tokens are one readout. c is one question's context (see context).
VARIANTS = [
    ("0 baselines", "starter visits, last token", lambda c: c.lp[S]),
    ("0 baselines", "starter visits, last '?'", lambda c: lens(c.A[S, c.qmark])),
    ("0 baselines", "E3 lines: 10 (visit, position)", lambda c: c.e3_lp),
    ("1 centering", "state - mean state", lambda c: lens(c.last[S] - c.m.mu[S])),
    ("1 centering", "state - mean state of its prompt format", lambda c: lens(c.last[S] - (c.m.mu_chat if c.chat else c.m.mu_raw)[S])),
    ("1 centering", "mean state's direction projected out", lambda c: lens(c.last[S] - (c.last[S] * rn(c.m.mu[S])).mean(-1, keepdim=True) * rn(c.m.mu[S]))),
    ("1 centering", "coordinate 2027 zeroed", lambda c: lens(c.last[S] * (t.arange(D, device="cuda") != 2027))),
    ("2 block mix", "final mix, model's weights", lambda c: lens(t.stack([mix(c, v) for v in S]))),
    ("2 block mix", "final mix, equal weights", lambda c: lens(t.stack([mix(c, v, "equal") for v in S]))),
    ("2 block mix", "equal weights, no embedding or prelude", lambda c: lens(t.stack([mix(c, v, "equal", skip=2) for v in S]))),
    ("3 layer writes", "last layer's write into each state", lambda c: lens(t.stack([c.last[v] - c.last[v - 1] * (v - 1 not in BLOCK_STARTS) for v in S]))),
    ("4 cross-pass", "34-36: mean over the 3 passes (RMS 1)", lambda c: lens(core_passes(c, lambda v: rn(c.last[[v - 24, v - 12, v]]).mean(0)))),
    ("4 cross-pass", "34-36: pass 3 - pass 2", lambda c: lens(core_passes(c, lambda v: c.last[v] - c.last[v - 12]))),
    ("4 cross-pass", "34-36: pass 3 - pass 2 (RMS 1)", lambda c: lens(core_passes(c, lambda v: rn(c.last[v]) - rn(c.last[v - 12])))),
    ("5 cross-position", "mean state, last 2 tokens", lambda c: lens(c.A[S, -2:].mean(1))),
    ("5 cross-position", "mean state, last 3 tokens", lambda c: lens(c.A[S, -3:].mean(1))),
    ("5 cross-position", "mean state (RMS 1), last 3 tokens", lambda c: lens(rn(c.A[S, -3:]).mean(1))),
    ("5 cross-position", "mean state: last, last '?', second to last", lambda c: lens(c.A[S][:, sorted({c.rule["last"], c.rule["qmark"], c.rule["second_last"]})].mean(1))),
    ("6 own vote", "1 readout: summed states", lambda c: lens(c.last[S].sum(0))[None]),
    ("6 own vote", "1 readout: summed states (RMS 1)", lambda c: lens(rn(c.last[S]).sum(0))[None]),
    ("6 own vote", "each visit + 1x pooled log-prob", lambda c: c.lp[S] + c.lp[S].mean(0)),
    ("6 own vote", "each visit + 3x pooled log-prob", lambda c: c.lp[S] + 3 * c.lp[S].mean(0)),
    ("6 own vote", "3 readouts: core pool, coda pool, all", lambda c: t.stack([c.lp[CORE].mean(0), c.lp[CODA].mean(0), c.lp[S].mean(0)])),
    ("7 pooling, 1 readout", "mean log-prob", lambda c: c.lp[S].mean(0)[None]),
    ("7 pooling, 1 readout", "mean prob", lambda c: c.lp[S].exp().mean(0)[None]),
    ("7 pooling, 1 readout", "max prob", lambda c: c.lp[S].max(0).values[None]),
    ("7 pooling, 1 readout", "reciprocal rank", lambda c: (1 / (60 + c.lp[S].argsort(-1, descending=True).argsort(-1))).sum(0)[None]),
    ("7 pooling, 1 readout", "mean log-prob, visits 30-47", lambda c: c.lp[LATE].mean(0)[None]),
    ("7 pooling, 1 readout", "mean prob, visits 30-47", lambda c: c.lp[LATE].exp().mean(0)[None]),
    ("8 contrast", "log-prob - mean log-prob", lambda c: c.lp[S] - c.m.lp[S]),
    ("8 contrast", "log-prob - mean log-prob, top 50", lambda c: top50(c.lp[S] - c.m.lp[S], c.lp[S])),
    ("8 contrast", "log-prob - visit 6's, top 50", lambda c: top50(c.lp[S] - c.lp[6], c.lp[S])),
    ("8 contrast", "log-prob - half visit 6's, top 50", lambda c: top50(c.lp[S] - 0.5 * c.lp[6], c.lp[S])),
    ("9 token merging", "same-word tokens merged", lambda c: merge(c.lp[S])),
    ("9 token merging", "special and punctuation tokens dropped", lambda c: c.lp[S].masked_fill(JUNK, -t.inf)),
    ("9 token merging", "merged and dropped", lambda c: merge(c.lp[S]).masked_fill(JUNK, -t.inf)),
    ("10 agreement", "visits sharing 1+ tokens with the pool", lambda c: agreeing(c, least=1)),
    ("10 agreement", "visits sharing 2+ tokens with the pool", lambda c: agreeing(c, least=2)),
    ("10 agreement", "the 5 visits closest to the pool", lambda c: agreeing(c, keep=5)),
    ("10 agreement", "the 3 visits closest to the pool", lambda c: agreeing(c, keep=3)),
    ("11 on the E3 lines", "E3: state - mean state", lambda c: lens(c.e3 - c.m.e3)),
    ("11 on the E3 lines", "E3: log-prob - mean log-prob, top 50", lambda c: top50(c.e3_lp - c.m.e3_lp, c.e3_lp)),
    ("11 on the E3 lines", "E3: merged and dropped", lambda c: merge(c.e3_lp).masked_fill(JUNK, -t.inf)),
    ("11 on the E3 lines", "E3: both of those", lambda c: merge(top50(c.e3_lp - c.m.e3_lp, c.e3_lp).log_softmax(-1)).masked_fill(JUNK, -t.inf)),
]
E3_NAME = VARIANTS[2][1]
assert len({name for _, name, _ in VARIANTS}) == len(VARIANTS), "results are keyed by variant name"
base_of = lambda idea: E3_NAME if idea.startswith("11") else VARIANTS[0][1]  # the variant an idea's variants are compared with

def context(i, q, m=None):
    """One question's inputs to a variant: A [48 visits, tokens, d_model], last (A at the last token), lp (the logit lens's log-probabilities there, [48, vocab]),
    the read positions of E3's rules, e3 and e3_lp (the states and log-probabilities at E3's 10 lines), chat (the prompt is in chat format), and m, the statistics of the other split."""
    A = t.load(f"acts/local/{i}.pt").cuda().float()
    qs = [k for k, j in enumerate(tok(q["model_input"], add_special_tokens=False)["input_ids"]) if "?" in VOCAB[j]]
    n = A.shape[1]
    rule = {"last": n - 1, "qmark": qs[-1] if qs else n - 1, "before_q": qs[-1] - 1 if qs else n - 1, "second_last": n - 2}
    e3 = t.stack([A[v, rule[r]] for v, r in E3_LINES])
    return SimpleNamespace(A=A, last=A[:, -1], lp=lens(A[:, -1]).log_softmax(-1), rule=rule, qmark=rule["qmark"], e3=e3, e3_lp=lens(e3).log_softmax(-1), chat=q["read_token"] == "<|message_model|>", m=m)

def split_stats(questions):
    """Means over a split's questions: per visit at the last token, the state (mu, and mu_chat and mu_raw for chat-format and plain prompts) and the logit lens's log-probabilities (lp), and the same two at E3's lines (e3, e3_lp)."""
    states, chat, lp, e3, e3_lp = [], [], 0, 0, 0
    for i, q in pbar(questions.items(), desc="split means"):
        c = context(i, q)
        states.append(c.last.clone())  # a view would keep the question's whole A on the GPU
        chat.append(c.chat)
        lp, e3, e3_lp = lp + c.lp / len(questions), e3 + c.e3 / len(questions), e3_lp + c.e3_lp / len(questions)
    states, chat = t.stack(states), t.tensor(chat, device="cuda")
    return SimpleNamespace(mu=states.mean(0), mu_chat=states[chat].mean(0), mu_raw=states[~chat].mean(0), lp=lp, e3=e3, e3_lp=e3_lp)

#%% check passes() against score_lens's own run of the luna-table judge, on the starter lens in bf16 as score_lens reads it

check_scorer = False
if check_scorer:
    dev = load_set("dev")
    _, official = score_lens(dev, "acts/local", name="check_aggregates_scorer")
    mine = {i: passes(q, logit_lens(local, t.load(f"acts/local/{i}.pt")[S, -1].cuda()).float().topk(10).indices.tolist()) for i, q in pbar(dev.items())}
    assert all(mine[i] == official[i]["pass"] for i in dev), [i for i in dev if mine[i] != official[i]["pass"]]
    print(f"{green}passes() matches score_lens under {JUDGE.model} on all {len(dev)} dev questions: headline {headline(dev, official)[0]:.3f}{endc}")

#%% score every variant on both splits. A split's variants use the means of the other split. runs/aggregates.json gets the passes, {split: {variant: {id: pass}}},
# and unseen, {split: {variant: the share of the variant's readout tokens that luna has never judged}}.

run_sweep = True
if run_sweep:
    sets = {"dev": load_set("dev"), "holdout": load_set("holdout")}
    stats = {"dev": split_stats(sets["holdout"]), "holdout": split_stats(sets["dev"])}  # stats[split] is fit on the other split
    results = {split: {name: {} for _, name, _ in VARIANTS} for split in sets}
    unseen = {split: {name: [] for _, name, _ in VARIANTS} for split in sets}
    for split, questions in sets.items():
        for i, q in pbar(questions.items(), desc=split):
            c = context(i, q, stats[split])
            for _, name, fn in VARIANTS:
                readouts = fn(c).topk(10).indices.tolist()
                results[split][name][i] = passes(q, readouts)
                unseen[split][name] += [SHOWN_WORD[j] not in SEEN for row in readouts for j in row]
    json.dump({"judge": JUDGE.model, "pass": results, "unseen": {split: {name: float(np.mean(v)) for name, v in by.items()} for split, by in unseen.items()}}, open("runs/aggregates.json", "w"))

#%% the table: headline and strata per variant on dev and holdout, and each variant against its baseline (base_of: the starter visits, or the E3 lines for idea 11), by paired bootstrap

saved = json.load(open("runs/aggregates.json"))
results, unseen = saved["pass"], saved["unseen"]
sets = {"dev": load_set("dev"), "holdout": load_set("holdout")}
as_rows = lambda split, name: {i: {"pass": p} for i, p in results[split][name].items()}
for split, questions in sets.items():
    print(f"\n{bold}{split}: {len(questions)} questions, judge {saved['judge']}{endc}")
    for idea, name, _ in VARIANTS:
        h, by = headline(questions, as_rows(split, name))
        cmp = compare_lenses(questions, as_rows(split, base_of(idea)), as_rows(split, name), n_boot=2000)
        multilingual = np.mean([results[split][name][i] for i, q in questions.items() if q["family"] == "multilingual"])
        print(f"{idea:22s} {name:44s} {h:.3f}  {cmp['diff']:+.3f} [{cmp['ci95'][0]:+.3f}, {cmp['ci95'][1]:+.3f}]   " + "  ".join(f"{s.split('-')[-1][:5]} {k}/{n}" for s, (k, n) in by.items()) + f"  multiling {multilingual:.2f}  unseen {unseen[split][name]:.0%}")

#%% the figure, figures/aggregates.html: each variant's headline minus its baseline's on dev and holdout, one panel per idea

ideas = list(dict.fromkeys(idea for idea, _, _ in VARIANTS))
strata_text = lambda split, name: "<br>".join(f"{s}: {k}/{n}" for s, (k, n) in headline(sets[split], as_rows(split, name))[1].items())
fig = make_subplots(rows=6, cols=2, subplot_titles=[re.sub(r"^\d+ ", "", idea) + (" (bars: difference from the E3 lines)" if base_of(idea) == E3_NAME else "") for idea in ideas], vertical_spacing=0.075, horizontal_spacing=0.05)
for k, idea in enumerate(ideas):
    names = [name for i, name, _ in VARIANTS if i == idea and name != base_of(idea)]
    row, col = k // 2 + 1, k % 2 + 1
    for s, (split, color) in enumerate(zip(sets, SERIES)):
        cmps = [compare_lenses(sets[split], as_rows(split, base_of(idea)), as_rows(split, name), n_boot=2000) for name in names]
        d, (lo, hi) = np.array([c["diff"] for c in cmps]), np.array([c["ci95"] for c in cmps]).T
        x = np.arange(len(names)) + 0.21 * (2 * s - 1)
        hover = [f"<b>{name}</b><br>{split}: {c['b']:.3f}, baseline {c['a']:.3f}<br>difference {c['diff']:+.3f}, 95% interval {c['ci95'][0]:+.3f} to {c['ci95'][1]:+.3f}<br>{strata_text(split, name)}<br>tokens luna has never judged: {unseen[split][name]:.0%}" for name, c in zip(names, cmps)]
        fig.add_bar(x=x, y=d, width=0.4, marker_color=color, marker_line_width=0, error_y=dict(type="data", symmetric=False, array=hi - d, arrayminus=d - lo, color="#f0efec", thickness=1.2, width=4), name=split, legendgroup=split, showlegend=k == 0, hovertext=hover, hoverinfo="text", row=row, col=col)
        fig.add_scatter(x=x, y=np.where(d >= 0, hi, lo), text=[f"{v:+.3f}" for v in d], mode="text", textposition=["top center" if v >= 0 else "bottom center" for v in d], textfont=dict(size=10.5, color="#f0efec"), showlegend=False, hoverinfo="skip", row=row, col=col)
    small = max(abs(v) for tr in fig.select_traces(row=row, col=col) if tr.type == "bar" for v in [*(tr.y + tr.error_y.array), *(tr.y - tr.error_y.arrayminus)]) < 0.1  # a panel of small differences gets the fine scale
    fig.update_yaxes(range=[-0.13, 0.13] if small else [-0.62, 0.2], dtick=0.05 if small else 0.1, tickformat="+.2f" if small else "+.1f", row=row, col=col)
    fig.update_xaxes(tickvals=np.arange(len(names)), ticktext=["<br>".join(textwrap.wrap(name, 15)) for name in names], range=[-0.6, max(len(names), 4) - 0.4], tickfont_size=11, row=row, col=col)
fig.update_yaxes(gridcolor="#2b2b29", zerolinecolor="#a3a29c")
fig.update_xaxes(showgrid=False)
fig.update_layout(**DARK, height=1750, width=1500, margin=dict(t=60, l=50, r=20, b=40), legend=dict(orientation="h", y=1.022, x=0), hoverlabel=dict(bgcolor="#1a1a19", font_color="#f0efec"))
scores = {split: {name: headline(sets[split], as_rows(split, name))[0] for name in (VARIANTS[0][1], E3_NAME)} for split in sets}
page = f"""<!doctype html><meta charset="utf-8"><title>looplens: logit-lens aggregates</title>
<style>body {{ background: #0d0d0d; color: #f0efec; font: 14px/1.5 system-ui, sans-serif; margin: 0 auto; max-width: 1500px; padding: 16px; }} h1 {{ font-size: 18px; margin: 0 0 6px; }} p {{ color: #a3a29c; max-width: 1150px; margin: 0 0 8px; }} b {{ color: #f0efec; }}</style>
<h1>Logit-lens aggregates, scored with the luna table (E5)</h1>
<p>Each bar is one way of combining states before the logit-lens readout, or scores after it, into a submission of at most 10 readouts. Its height is the submission's <b>headline score minus the baseline's</b>: the starter's 10 visits read at the last token, which scores <b>{scores['dev'][VARIANTS[0][1]]:.3f} on dev</b> ({len(sets['dev'])} questions) and <b>{scores['holdout'][VARIANTS[0][1]]:.3f} on holdout</b> ({len(sets['holdout'])}). The last panel applies the best aggregates to the E3 lines instead (10 visits, each at its own token; {scores['dev'][E3_NAME]:.3f} on dev, {scores['holdout'][E3_NAME]:.3f} on holdout) and its bars are differences from those. Whiskers are 95% paired bootstrap intervals; a whisker that crosses zero is not a detected difference. Panels use one of two y scales: ±0.13 where every difference is small, and −0.6 to +0.2 elsewhere. Hover a bar for the score and the pass counts per stratum.</p>
<p>The judge is the free luna table ({saved['judge']}): a token names an option if the two are equal, or if gpt-6-luna, the leaderboard's judge, named that pair in an earlier run. The table knows only tokens that luna has been shown, and it has been shown logit-lens and J-lens readouts. A variant that reads other tokens is scored low: the hover gives the share of its readout tokens that luna has never judged ({unseen['dev'][VARIANTS[0][1]]:.0%} for the baseline on dev). Variants that need a mean over questions (centering, contrast with the mean) take it from the other split.</p>
{fig.to_html(full_html=False)}"""
open("figures/aggregates.html", "w").write(page)
