#%%
import asyncio
import itertools

from huggingface_hub import hf_hub_download
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from safetensors.torch import load_file

from mechtools import *

from utils import logit_lens, visit_address, read, data, prompts, scoring
from lens_eval.judge import LLMJudge  # utils puts the leaderboard's scoring code on the path

practice = data.read_questions("looped-lens-challenge/.leaderboard/data/practice/private/questions.jsonl")
practice_acts = t.load("acts/practice.pt")  # {question id: [visit, seq, d_model]}, written by play.py
J = load_file(hf_hub_download("srujun/inkling2-jlens-v42", "jlens_v42_bf16.safetensors"), device="cuda")["J_active_42"]
lens_fns = {"logit": logit_lens, "jlens": lambda model, h: logit_lens(model, h @ J.T)}  # the J-lens was fit for visit 42 and is applied here at every visit
judge = LLMJudge()

#%% which options every visit names, for both lenses on every practice question, read at the last token: named[lens][question][visit] = {option index: best rank}.
# The leaderboard's judge labels 12 visits per call (80 calls). Kept in acts/practice_named.json.

if not os.path.exists("acts/practice_named.json"):
    async def judge_visits(q, lens, visits):
        readouts = [{"layer": v, "tokens": toks} for v, toks in read(practice_acts[q["id"]], lens=lens, visits=visits).items()]
        parsed = (await judge.map(*prompts.build(q, readouts)))["parsed"]
        return scoring.verified_mapping(parsed, readouts, len(q["options"]))[0]
    keys = [(ln, i, range(a, a + 12)) for ln in lens_fns for i in practice for a in range(0, 48, 12)]
    got = await asyncio.gather(*[judge_visits(practice[i], lens_fns[ln], visits) for ln, i, visits in keys])
    named = {ln: {i: {} for i in practice} for ln in lens_fns}
    for (ln, i, _), g in zip(keys, got):
        named[ln][i].update(g)
    json.dump(named, open("acts/practice_named.json", "w"))
named = {ln: {i: {int(v): {int(o): r for o, r in opts.items()} for v, opts in by_visit.items()} for i, by_visit in by_q.items()} for ln, by_q in json.load(open("acts/practice_named.json")).items()}

qids = list(practice)
gold = np.array([practice[i]["options"].index(practice[i]["intermediate"]) for i in qids])
votes = {ln: np.array([[scoring.layer_votes(named[ln][i]).get(v, -1) for v in range(48)] for i in qids]) for ln in lens_fns}  # [question, visit] -> option index voted for, -1 for no vote

def passes(V):
    """V: votes [question, chosen visits]. Returns (pass per question, gold votes minus the top distractor's votes per question)."""
    gold_votes = (V == gold[:, None]).sum(1)
    top_distractor = np.stack([((V == o) & (gold != o)[:, None]).sum(1) for o in range(5)]).max(0)
    return gold_votes > top_distractor, gold_votes - top_distractor

#%% the visit sets that pass the most practice questions. A set has at most 10 visits and one lens per visit. Every set of (visit, lens) pairs that vote gold at least once is tried
# (the other pairs can only abstain or vote for a distractor). Ties go to the larger total margin, then to fewer visits. Leave-one-out picks the best set on 9 questions and scores the 10th.

find_best_sets = True
if find_best_sets:
    lens_names = ["logit", "jlens"]
    # lens_names = ["logit"]
    # lens_names = ["jlens"]
    cols = {(v, ln): votes[ln][:, v] for v in range(48) for ln in lens_names if (votes[ln][:, v] == gold).any()}
    per_visit = [[None] + [k for k in cols if k[0] == v] for v in sorted({v for v, _ in cols})]
    sets = [s for s in ([k for k in choice if k] for choice in itertools.product(*per_visit)) if 0 < len(s) <= 10]
    set_pass, set_margin = map(np.array, zip(*[passes(np.stack([cols[k] for k in s], 1)) for s in sets]))  # [set, question]
    def best(questions):
        """Index of the set with the most passes among these questions, then the largest margin, then the fewest visits."""
        return min(range(len(sets)), key=lambda n: (-set_pass[n, questions].sum(), -set_margin[n, questions].sum(), len(sets[n])))
    everything = np.ones(len(qids), bool)
    top = best(everything)
    n_top = (set_pass.sum(1) == set_pass[top].sum()).sum()
    smallest = min((s for s, p in zip(sets, set_pass) if p.sum() == set_pass[top].sum()), key=len)
    held_out = [bool(set_pass[best(everything & (np.arange(len(qids)) != a)), a]) for a in range(len(qids))]
    print(f"{purple}{lens_names}{endc}: {len(sets)} sets tried")
    print("questions voting gold at each visit: " + "  ".join(f"{v} {ln} {cyan}{(col == gold).sum()}{endc}" for (v, ln), col in sorted(cols.items(), key=lambda kv: -(kv[1] == gold).sum())))
    print(f"best set: {cyan}{set_pass[top].sum()}/{len(qids)}{endc}, margin {set_margin[top].sum()}: {sets[top]}")
    print(f"{n_top} sets pass as many. The smallest: {smallest}")
    print(f"leave-one-out: {cyan}{sum(held_out)}/{len(qids)}{endc}, failing {[i for i, ok in zip(qids, held_out) if not ok]}")

#%% score one set end to end: the judge sees the set's lines together, as on the leaderboard (10 calls)

score_chosen_set = True
if score_chosen_set:
    chosen = [(36, "jlens"), (44, "logit")]
    # chosen = [(v, "jlens") for v in [22, 24, 33, 34, 35, 36, 43, 44, 45, 46]]
    # chosen = [(v, "logit") for v in [33, 34, 35, 36, 43, 44, 45, 46, 47]]
    # chosen = [(v, "logit") for v in [12, 24, 34, 35, 36, 43, 44, 45, 46, 47]]  # the starter's visits
    async def score_question(q):
        readouts = [{"layer": v, "tokens": read(practice_acts[q["id"]], lens=lens_fns[ln], visits=[v])[v]} for v, ln in chosen]
        return scoring.score_question(q, readouts, (await judge.map(*prompts.build(q, readouts)))["parsed"])
    chosen_results = dict(zip(qids, await asyncio.gather(*[score_question(practice[i]) for i in qids])))
    print(f"{chosen}: {cyan}{sum(r['pass'] for r in chosen_results.values())}/{len(qids)}{endc}")
    print("fails: " + ", ".join(f"{i} {r['votes']}" for i, r in chosen_results.items() if not r["pass"]))

#%% figure: which option each visit votes for on each practice question, one panel per lens. Saved to figures/visit_votes.html.

plot_visit_votes = True
if plot_visit_votes:
    gold_color, wrong_color, empty_color = "#199e70", "#d95926", "#262624"
    panel_titles = {"logit": "Logit lens", "jlens": "srujun J-lens (fit for visit 42, applied at every visit)"}
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.16, subplot_titles=list(panel_titles.values()))
    for row, ln in enumerate(panel_titles, 1):
        V = votes[ln]
        state = np.where(V < 0, 0, np.where(V == gold[:, None], 1, 2))  # 0 no vote, 1 gold, 2 distractor
        names = [[", ".join(f"{practice[i]['options'][o]} (rank {r})" for o, r in sorted(named[ln][i].get(v, {}).items(), key=lambda x: x[1])) for v in range(48)] for i in qids]
        hover = [[f"{i}, gold {practice[i]['intermediate']}<br>visit {v}: layer {visit_address(v)[0]}, pass {visit_address(v)[1] + 1}<br>" + (f"names {names[a][v]}" if names[a][v] else "names no option") for v in range(48)] for a, i in enumerate(qids)]
        fig.add_trace(go.Heatmap(
            z=state,
            x=list(range(48)),
            y=[f"{i}  ·  {practice[i]['intermediate']}" for i in qids],
            text=np.where(state == 1, "G", np.where(state == 2, "×", "")),
            texttemplate="%{text}",
            textfont=dict(color="#f2f1ea", size=11),
            customdata=hover,
            hovertemplate="%{customdata}<extra></extra>",
            colorscale=[[0, empty_color], [0.33, empty_color], [0.34, gold_color], [0.66, gold_color], [0.67, wrong_color], [1, wrong_color]],
            zmin=0,
            zmax=2,
            showscale=False,
            xgap=2,
            ygap=2,
        ), row=row, col=1)
        for v, n in enumerate((state == 1).sum(0)):
            if n: fig.add_annotation(x=v, y=-0.9, text=str(n), showarrow=False, font=dict(size=10, color="#c3c2b7"), row=row, col=1)
        fig.add_annotation(x=-0.005, xref="x domain", xanchor="right", y=-0.9, text="questions voting gold", showarrow=False, font=dict(size=10, color="#8a897f"), row=row, col=1)
        for edge in [5.5, 17.5, 29.5, 41.5]:
            fig.add_vline(x=edge, line=dict(color="#6b6a62", width=1), row=row, col=1)
        for x, block in [(2.5, "prelude"), (11.5, "loop pass 1"), (23.5, "loop pass 2"), (35.5, "loop pass 3"), (44.5, "coda")]:
            fig.add_annotation(x=x, y=1.0, yref="y domain", yanchor="bottom", text=block, showarrow=False, font=dict(size=11, color="#8a897f"), row=row, col=1)
        fig.update_yaxes(range=[len(qids) - 0.5, -1.5], row=row, col=1)
    fig.for_each_annotation(lambda a: a.update(x=0, xanchor="left", y=a.y + 0.04, font=dict(size=14, color="#e8e7df")) if a.text in panel_titles.values() else None)
    fig.add_annotation(x=1, y=1.17, xref="paper", yref="paper", xanchor="right", showarrow=False, font=dict(size=12, color="#c3c2b7"), text=f"<span style='color:{gold_color}'>■</span> G votes for the gold option &nbsp;&nbsp; <span style='color:{wrong_color}'>■</span> × votes for a distractor &nbsp;&nbsp; <span style='color:#55544e'>■</span> names no option")
    fig.update_xaxes(range=[-0.5, 47.5], tickmode="linear", dtick=2, showgrid=False, zeroline=False)
    fig.update_xaxes(title_text="layer visit (0-47), read at the last token", row=2, col=1)
    fig.update_yaxes(showgrid=False, zeroline=False, tickfont=dict(size=11))
    fig.update_layout(
        **DARK,
        height=820,
        width=1500,
        margin=dict(l=200, r=30, t=160, b=60),
        title=dict(text="Which option each visit votes for, 10 practice questions<br><sup>A visit votes for the option whose token ranks best in its top 10, as labelled by the leaderboard's judge. A question passes when gold has strictly the most votes among the chosen visits.</sup>", x=0.01, xanchor="left"),
    )
    write_dark_html(fig, "figures/visit_votes.html")

#%%
