#%% E53 step 1: how often is a gold more than one Inkling token? Practice set, the challenge's test fixtures, workspace-bench's Inkling banks, and v5's local pass rate by gold length.
# n_sp: tokens of " " + gold (the gold in running text), not counting a leading lone ' ' token. n_any: the fewest tokens over as-is / lower / title case, with or without a leading space (workspace-bench's ntok rule).
from collections import Counter

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import beta, chi2

from mechtools import *

from utils import tok

WSB = os.path.expanduser("~/wgmn/workspace-bench/adapted/inkling-2-mini")
LLC = "looped-lens-challenge"

def n_sp(g):  # Inkling writes many words as a lone ' ' then the bare word (' hockey' -> ' ', 'hockey'); the lone space does not count
    ids = tok(" " + g, add_special_tokens=False)["input_ids"]
    return len(ids) - (tok.decode(ids[:1]) == " ")

def n_any(g):
    return min(len(tok(v, add_special_tokens=False)["input_ids"]) for s in {g, g.lower(), g.title()} for v in (s, " " + s))

def summary(name, golds):
    sp, an = [n_sp(g) for g in golds], [n_any(g) for g in golds]
    multi_sp, multi_an = sum(n > 1 for n in sp), sum(n > 1 for n in an)
    dist = dict(sorted(Counter(min(n, 5) for n in sp).items()))
    print(f"{name:34s} n {len(golds):4d}  multi(sp) {multi_sp:4d} {multi_sp / len(golds):.2f}  multi(any) {multi_an:4d} {multi_an / len(golds):.2f}  lengths(sp, 5=5+) {dist}")
    return dict(name=name, n=len(golds), multi_sp=multi_sp, multi_any=multi_an, dist=dist)

out = []
#%% practice set and the test fixtures (the made-up questions in tests/conftest.py and tests/test_evaluator.py)
practice = [json.loads(l)["intermediate"] for l in open(f"{LLC}/.leaderboard/data/practice/private/questions.jsonl")]
fixtures = ["7", "4", "chess", "Peru", "red", "the", "blue"]  # conftest MADE_UP (6) + test_evaluator's link-902 'blue'
out.append(summary("practice", practice))
out.append(summary("test fixtures", fixtures))
print("practice golds:", practice)

#%% workspace-bench banks: one gold per item (the option a token readout would have to name)
def load(name):
    d = json.load(open(f"{WSB}/{name}.json"))
    return d["items"] if isinstance(d, dict) else d

GOLD = {
    "basic_readout_st": lambda it: [it["mc"]["gold"]],
    "multihop_st": lambda it: [it["mc"]["gold"]],
    "multilingual_st": lambda it: [it["mc"]["concept_native"]["gold"]],
    "arithmetic_intermediates": lambda it: [it["first_value"]],
    "association": lambda it: [it["mc"]["gold"]],
    "basic_readout": lambda it: [it["mc"]["readout"]["gold"]],
    "chain_intermediates": lambda it: [str(it["mc"][0]["gold"])],
    "conjunctive_association": lambda it: [it["gold_label"]],
    "directed_modulation": lambda it: [it["concept"]],
    "knowledge_cutoff": lambda it: [it["gold"]],
    "model_multihop": lambda it: [it["mc"]["gold"]],
    "model_specific_directed_modulation": lambda it: [it["gold"]],
    "multihop": lambda it: [it["mc"]["bridge1"]["gold"]],
    "multilingual": lambda it: [it["mc"]["concept"]["gold"]],
    "multilingual_multihop": lambda it: [it["mc"]["bridge_native"]["gold"]],
    "multilingual_typo": lambda it: [it["mc"]["correction_native"]["gold"]],
    "poetry": lambda it: [it["intermediates"][0]],
    "relational_multihop": lambda it: [it["gold"]],
    "role_bound_association": lambda it: [it["gold_label"]],
    "typo": lambda it: [it["target"]],
    "user_modeling": lambda it: [it["target"]],
    "wrong_intermediate": lambda it: [it["mc"]["gold"]],
}
bank = {}
for fam, f in GOLD.items():
    bank[fam] = [g for it in load(fam) for g in f(it)]
    out.append(summary(fam, bank[fam]))
st = [g for fam in GOLD if fam.endswith("_st") for g in bank[fam]]
rest = [g for fam in GOLD if not fam.endswith("_st") for g in bank[fam]]
out.append(summary("ALL _st banks", st))
out.append(summary("ALL other banks", rest))

#%% v5 on NDIF with gpt-6-luna (harness runs): pass rate by gold length, on the A/B/C stand-ins and the other local sets
def v5_split(run):
    rows = {r["id"]: r for r in map(json.loads, open(f"runs/{run}/rows.jsonl"))}
    by = Counter()
    for t in map(json.loads, open(f"runs/{run}/table.jsonl")):
        k = "one" if n_any(rows[t["id"]]["intermediate"]) == 1 else "multi"
        by[k, "n"] += 1
        by[k, "pass"] += bool(t["pass"])
    print(f"{run:24s} one-token {by['one', 'pass']:4d}/{by['one', 'n']:4d}   multi-token {by['multi', 'pass']:4d}/{by['multi', 'n']:4d}")
    return {k: [by[k, "pass"], by[k, "n"]] for k in ("one", "multi")}

v5 = {run: v5_split(run) for run in ["e48_v5A", "e48_v5B", "e48_v5C", "broad_v5-rsa2_ndif", "shift_v5", "cand_v5-rsa2_ndif"]}
os.makedirs("runs/e53_count", exist_ok=True)
json.dump(dict(summary=out, v5=v5), open("runs/e53_count/counts.json", "w"), indent=1)

#%% leaderboard bound: v5 fails 3 of 100 on C and 2 of about 90 on B. If a share f of a dataset's golds were multi-token and v5 failed those at its local rate r, it would fail about N f r.
for name, fails, N, (p, n) in [("C, C stand-in rate", 3, 100, v5["e48_v5C"]["multi"]), ("C, cand rate", 3, 100, v5["cand_v5-rsa2_ndif"]["multi"]), ("B, B stand-in rate", 2, 90, v5["e48_v5B"]["multi"])]:
    up = 0.5 * chi2.ppf(0.95, 2 * (fails + 1))  # one-sided 95% Poisson upper limit on the mean number of failures
    r, r_lo = 1 - p / n, beta.ppf(0.05, n - p, p + 1)  # v5's local multi-token fail rate and its one-sided 95% lower limit
    print(f"{name:20s} fail {n - p}/{n} = {r:.2f} (95% lower {r_lo:.2f}):  f <= {min(1, up / (N * r)):.2f} at the rate, <= {min(1, up / (N * r_lo)):.2f} at its lower limit; f = {min(1, fails / (N * r)):.2f} if every failure is a multi-token gold")

#%% figure: share of multi-token golds per source, and v5's pass rate by gold length
fig = make_subplots(rows=2, cols=1, vertical_spacing=0.2, subplot_titles=["share of golds of 2+ Inkling tokens in running text (n_sp); bar label: multi / n", "v5 on NDIF, gpt-6-luna: pass rate by gold length (one-token if any spelling is one token)"])
group = lambda name: "hidden-like" if name in ("practice", "test fixtures") else "_st banks" if "_st" in name else "other banks"
for g, color in [("hidden-like", "#00a888"), ("_st banks", "#338ced"), ("other banks", "#e76624")]:
    S = [x for x in out if group(x["name"]) == g]
    fig.add_trace(go.Bar(x=[x["name"] for x in S], y=[x["multi_sp"] / x["n"] for x in S], name=g, marker_color=color, text=[f"{x['multi_sp']}/{x['n']}" for x in S], textposition="outside", marker_line_width=0), 1, 1)
for k, color in [("one", "#7fb6f2"), ("multi", "#e76624")]:
    fig.add_trace(go.Bar(x=list(v5), y=[v5[r][k][0] / v5[r][k][1] if v5[r][k][1] else None for r in v5], name=f"{k}-token gold", marker_color=color, text=[f"{v5[r][k][0]}/{v5[r][k][1]}" for r in v5], textposition="outside", marker_line_width=0), 2, 1)
fig.update_yaxes(range=[0, 1.12], gridcolor="#333")
fig.update_layout(template="plotly_dark", barmode="group", height=1000, width=1500, paper_bgcolor="#191919", plot_bgcolor="#191919", title="E53 step 1: how often a gold is several tokens (Inkling tokenizer)")
fig.write_html("figures/e53_long_golds.html")
