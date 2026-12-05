#%%
import html
import secrets
from huggingface_hub import hf_hub_download
from IPython.display import HTML, display
from safetensors.torch import load_file
from mechtools import *
from utils import model, tok, local, U, chat, gen, logit_lens, visit_address, harvest, read, data, prompts, scoring, STARTER_VISITS
from lens_eval.judge import LLMJudge, StringMatchJudge  # utils puts the leaderboard's scoring code on the path

GREEN, RED = "#4ade80", "#f87171"
TD = "padding:1px 8px;text-align:left;border-bottom:1px solid #8883;white-space:pre"

def tok_table(out, color=lambda i, s: None, cols={}, title=""):
    """Show {visit: [tokens]} with one row per visit. color(row, token) is the css color to highlight a token with, or None. cols is {header: [(text, color) per row]}, shown before the tokens. title is html."""
    td = lambda x, c=None: f"<td style='{TD}" + (f";color:{c};background:{c}22;font-weight:bold" if c else "") + f"'>{html.escape(str(x))}</td>"
    head = "".join(f"<th style='{TD};opacity:0.6'>{h}</th>" for h in ["visit", "layer", "pass", *cols, *range(1, len(next(iter(out.values()))) + 1)])
    body = "".join("<tr>" + "".join(td(x) for x in (v, *visit_address(v))) + "".join(td(*c[i]) for c in cols.values()) + "".join(td(repr(s), color(i, s)) for s in toks) + "</tr>" for i, (v, toks) in enumerate(out.items()))
    display(HTML(f"<table style='font-family:monospace;border-collapse:collapse;margin:6px 0 14px'><caption style='caption-side:top;text-align:left;padding:2px 8px'>{title}</caption><tr>{head}</tr>{body}</table>"))

def readout(acts, gold=None, **kwargs):
    """read, shown as a table with one row per visit. Tokens equal to gold (ignoring case, space and punctuation) are green."""
    out = read(acts, **kwargs)
    tok_table(out, lambda i, s: GREEN if gold and scoring._norm(s) == scoring._norm(gold) else None)
    return out

if not os.path.exists("weights/vocab_clusters.pt"):  # the vocabulary in 1024 clusters: spherical k-means over the mean-centered unembedding rows
    t.save(kmeans(U.float() - U.float().mean(0), 1024, 150)[0], "weights/vocab_clusters.pt")
vocab_clusters = t.load("weights/vocab_clusters.pt")

def visit_name(v): return "v{} L{}p{}".format(v, *visit_address(v))

VISIT_ROWS = ["prelude", "pass 1", "pass 2", "pass 3", "coda"]

def visit_cell(v):
    """Visit 0-47 -> (row, column) in cluster_view's grid of visit tabs: a row per entry of VISIT_ROWS, a column per layer of that block."""
    return (0, v) if v < 6 else (1 + (v - 6) // 12, (v - 6) % 12) if v < 42 else (4, v - 42)

class Gold(str):
    """A token whose repr starts with » : how cluster_view marks a gold token in a table cell."""
    def __repr__(self): return "» " + str.__repr__(self)

def mark_gold(header, rows, color, cols):
    """One of cluster_tables' tables, with the rows of gold tokens in green."""
    golds = [r[0].startswith("»") for r in rows]
    return header, rows, [GREEN if g else c for g, c in zip(golds, color if isinstance(color, list) else [color] * len(rows))] if any(golds) else color, cols

def cluster_view(acts, text, lens=logit_lens, visits=range(48), pos=None, n_clusters=11, n_rows=10, n_cols=4, title=None, gold=None):
    """The lens at every visit and every token of text (the prompt acts were harvested from), or only the positions in pos, as mechtools' cluster tables.
    One tab per visit, in five rows: the prelude, the three passes of the core, the coda. A tab is labelled with its layer, so one layer's three passes line up. Left/right arrows step through the visits in order.
    Click a token in the strip, or use up/down, to change position. The view opens on the first position in pos: the last token when pos is None, which is where the challenge reads. A pane lists the top tokens overall, then the top tokens of each of the strongest vocabulary clusters. title is html.
    gold is a string or a list of strings: a token equal to one of them (ignoring case, space and punctuation) gets a » mark and a row with a green background wherever it is listed."""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    positions = [len(ids) - 1, *range(len(ids) - 1)] if pos is None else list(pos)
    logits = lens(local, acts[list(visits)].cuda())
    golds = {scoring._norm(g) for g in ([gold] if isinstance(gold, str) else gold or [])}
    name = lambda j: Gold(s) if scoring._norm(s := tok.decode([j])) in golds else s
    panes = {str(visit_address(v)[0]) + " " * visit_address(v)[1]: {p: [mark_gold(*tb) for tb in cluster_tables(logits[i, p], vocab_clusters, name, n_clusters, n_rows, True)[0]] for p in positions} for i, v in enumerate(visits)}  # a tab shows its layer number. Trailing spaces, which html does not show, keep the three passes of a layer apart as keys
    # The widget's first bar holds the visit tabs and its second the position tabs. This css lays the visit tabs out as a grid and hides the position tabs, since the token strip picks the position.
    cells, bar = [visit_cell(v) for v in visits], "." + (uid := "v" + secrets.token_hex(4)) + " + .tb"
    css = f"{bar}{{display:grid;grid-template-columns:repeat(12,5ch);gap:2px;justify-content:start;padding-left:9ch}}{bar} + .tb{{display:none}}{bar} button{{position:relative}}"
    css += "".join(f"{bar} button:nth-child({i + 1}){{grid-row:{r + 1};grid-column:{c + 1}}}" for i, (r, c) in enumerate(cells))
    css += "".join(f"{bar} button:nth-child({i + 1})::before{{content:'{VISIT_ROWS[r]}';position:absolute;right:calc(100% + 1ch);color:#888;white-space:nowrap}}" for r, i in {r: i for i, (r, c) in sorted(enumerate(cells), key=lambda x: -x[1][1])}.items())  # a row's name, left of its leftmost tab
    css += f".{uid} ~ .pn tr:is([style*='{GREEN}'],[style*='{', '.join(str(int(GREEN[i:i + 2], 16)) for i in (1, 3, 5))}']){{background:{GREEN}55 !important;font-weight:bold}}"  # a gold row is the one whose color is GREEN, written as hex in the first pane and as rgb in the panes the widget's script builds
    css += f".{uid} ~ .pn td{{line-height:16px;overflow:hidden}}"  # one row height for every script: a token drawn in a tall fallback font (Urdu, Devanagari) is clipped to the row
    head = token_strip([tok.decode([i]) for i in ids], ids, positions) + f"<style>{css}</style><i class='{uid}'></i>"
    display(HTML(readout_html(tabbed(panes, head), title, n_cols=n_cols)))

def show_question(q, acts_dir="acts/local", lens_name="logit lens", **kwargs):
    """cluster_view of one question's harvested acts, titled with the lens's name, the question's id, its intermediate (what a lens is scored on) and the answer the model goes on to write. Tokens equal to the intermediate, or to one of its words, are marked as gold. kwargs go to cluster_view (lens, visits, pos, ...)."""
    cluster_view(t.load(f"{acts_dir}/{q['id']}.pt"), q["model_input"], gold=[q["intermediate"], *q["intermediate"].split()], title=html.escape(f"{lens_name} · {q['id']} · {q['family']} / {q['groups']['kind']} · intermediate: {q['intermediate']} · answer: {q['answer']}"), **kwargs)

def grid_view(acts, text, lens=logit_lens, pos=-1, k=10):
    """The lens at all 48 visits at one token, as a grid of top-k tables with probabilities. Six tables per row, so each row of the grid is one block on one pass."""
    logits = lens(local, acts[:, pos].cuda())
    top_readout({visit_name(v): logits[v] for v in range(48)}, lambda i: tok.decode([i]), k, input_src=tok(text, add_special_tokens=False)["input_ids"], pos=pos, n_cols=6, tokenizer=tok)

async def score(q, acts, judge=LLMJudge(), visits=STARTER_VISITS, **kwargs):
    """Score one question as the leaderboard does and show the working. The judge says which options each visit's tokens name, each visit votes for its best-ranked named option, and the question passes if the gold option has strictly the most votes.
    Tokens naming the gold option are green and tokens naming another option are red. The header gives each option's vote count.
    LLMJudge is the leaderboard's judge (gpt-6-luna at OpenAI, paid with OPENAI_API_KEY): it also accepts inflections, translations and derived words. StringMatchJudge() is free: a token names an option only if it equals it."""
    out = read(acts, visits=visits, **kwargs)
    readouts = [{"layer": v, "tokens": toks} for v, toks in out.items()]
    parsed = (await judge.map(*prompts.build(q, readouts)))["parsed"]
    res = scoring.score_question(q, readouts, parsed)
    hue = lambda o: GREEN if o == q["intermediate"] else RED
    named = {(prompts.LINE_LABELS.index(line["line"].strip("[] ")), scoring._norm(n["token"])): q["options"][prompts.OPTION_LETTERS.index(n["option"])] for line in parsed["lines"] for n in line["named"]}
    votes = [(o, hue(o)) if o else ("", None) for o in (res["layer_votes"].get(str(v), "") for v in out)]
    tally = " &nbsp; ".join(f"<span style='color:{hue(o) if o == q['intermediate'] or res['votes'].get(o) else 'inherit'}'>{html.escape(o)} {res['votes'].get(o, 0)}</span>" for o in q["options"])
    title = f"<b style='color:{GREEN if res['pass'] else RED}'>{'PASS' if res['pass'] else 'FAIL'}</b> &nbsp; <b>{q['id']}</b> &nbsp; {html.escape(q['prompt'])}<br>votes: &nbsp; {tally}"
    tok_table(out, lambda i, s: hue(named[i, scoring._norm(s)]) if (i, scoring._norm(s)) in named else None, {"votes for": votes}, title)
    return res

#%% 

run_example_generations = False
if run_example_generations:
    print(gen("The Eiffel Tower is in the city of", max_new_tokens=10))

    q_toks = chat("What sport does the athlete Sidney Crosby play? Answer in one word.", effort=0)
    show_toks(q_toks, tok)
    q_resp = gen(q_toks)
    show_toks(q_resp, tok)

run_example_generations_cot = True
if run_example_generations_cot:
    q_toks = chat("What is the day after the day after Friday?", effort=0.3)
    show_toks(q_toks, tok)
    q_resp = gen(q_toks, max_new_tokens=300)
    show_toks(q_resp, tok)

#%% harvest once on NDIF, then read locally: starter logit lens at the last token, all 48 visits

run_logit_lens_example = True
if run_logit_lens_example:
    q_toks = chat("In which country is Wawel Castle? Answer in one word.")
    show_toks(q_toks, tok)
    acts = harvest(q_toks)
    r = readout(acts, gold="Poland")

#%% the same acts as a cluster readout: every visit at every token

cluster_view(acts, q_toks)

#%% the same acts as a grid: all 48 visits at the last token

grid_view(acts, q_toks)

#%% other problems, from the local question set. Each cell below is one question's cluster view.

local_qs = data.read_questions("data/local.jsonl")  # acts for the harvested ones are in acts/local/<id>.pt

#%% arithmetic. The starter lens fails this kind on the practice set.

show_question(local_qs["br-proc-arith-10-1"])

#%% the day after a day. Also failed by the starter lens.

show_question(local_qs["br-proc-dayafter-friday"])

#%% the month after a month. Also failed by the starter lens.

show_question(local_qs["br-proc-monthafter-april"])

#%% two-hop, element: the intermediate is iron, the answer is Fe

show_question(local_qs["atomic-26-symbol"])

#%% two-hop, country: the intermediate is France, the answer is euro

show_question(local_qs["bf-eiffel-currency"])

#%% two-hop, sport: the intermediate is ice hockey, the answer is puck

show_question(local_qs["mh-w1-ice-hockey-puck"])

#%% German arithmetic: the intermediate is the English word three, the answer is drei

show_question(local_qs["de-half-six"])

#%% French month: the intermediate is the English word June, the answer is juin

show_question(local_qs["fr-month-after-may"])

#%% typo: the sentence ends in Febuary, the intermediate is February

show_question(local_qs["typo-February"])

#%% the same nine problems through srujun's J-lens (huggingface.co/srujun/inkling2-jlens-v42).
# It is one matrix, fitted for the state leaving the loop: the active block entering visit 42, the first tab of the coda row. Each view opens on that tab. On every other tab the matrix is used at a visit it was not fitted for.

J = load_file(hf_hub_download("srujun/inkling2-jlens-v42", "jlens_v42_bf16.safetensors"), device="cuda")["J_active_42"]

def j_lens(model, h):
    """srujun's J-lens. Its model card says J maps the state into post-norm unembedding space, so J h goes to the unembedding without the final norm."""
    return model.lm_head(h @ J.T)

for i in ["br-proc-arith-10-1", "br-proc-dayafter-friday", "br-proc-monthafter-april", "atomic-26-symbol", "bf-eiffel-currency", "mh-w1-ice-hockey-puck", "de-half-six", "fr-month-after-may", "typo-February"]:
    show_question(local_qs[i], lens_name="J-lens", lens=j_lens, visits=[*range(42, 48), *range(42)])  # all 48 visits, with visit 42 first so that the view opens on it

#%% how the practice questions are scored, with the starter lens at the starter's 10 visits

practice = data.read_questions("looped-lens-challenge/.leaderboard/data/practice/private/questions.jsonl")
if not os.path.exists("acts/practice.pt"):  # one NDIF call per question, kept on disk
    os.makedirs("acts", exist_ok=True)
    t.save({i: harvest(q["model_input"]) for i, q in practice.items()}, "acts/practice.pt")
practice_acts = t.load("acts/practice.pt")

#%% what the judge is sent for one question: the task type, one line of tokens per visit, and five options. It is not sent the question or the gold option.

q = practice["landmark-13"]
print(prompts.build(q, [{"layer": v, "tokens": toks} for v, toks in read(practice_acts[q["id"]], visits=STARTER_VISITS).items()])[1])

#%% every practice question: tokens that name an option are marked with it, and each visit's vote is in the second column

results = {i: await score(q, practice_acts[i]) for i, q in practice.items()}
print(f"passed {sum(r['pass'] for r in results.values())} of {len(results)}")

#%% srujun's J-lens (huggingface.co/srujun/inkling2-jlens-v42): one matrix J for the active block entering visit 42, read as the final norm and unembedding of J h.
# Each practice question at the last token, logit lens then J-lens. Tokens equal to the gold answer are green.

show_srujun_jlens = True
if show_srujun_jlens:
    # visits = [42]
    visits = [36, 41, 42, 43]
    J = load_file(hf_hub_download("srujun/inkling2-jlens-v42", "jlens_v42_bf16.safetensors"), device="cuda")["J_active_42"]
    for i, q in practice.items():
        is_gold = lambda _, s: GREEN if scoring._norm(s) == scoring._norm(q["intermediate"]) else None
        tok_table(
            read(practice_acts[i], lens=logit_lens, visits=visits),
            is_gold,
            title=f"<b>{i}</b> &nbsp; {html.escape(q['prompt'])} &nbsp; gold: {q['intermediate']}<br>logit lens",
        )
        tok_table(
            read(practice_acts[i], lens=lambda model, h: logit_lens(model, h @ J.T), visits=visits),
            is_gold,
            title="J-lens",
        )

#%%
