#%% E73 follow-ups, the Tav side (CPU only): luna-table votes for the token files that e73_reads.py wrote on a box, then the figure.
#   python -c "import pickle; from utils import luna_table; pickle.dump(luna_table(), open('runs/e73/luna_pairs.pkl', 'wb'))"     the table, once (utils.py puts 1.5 GB on the GPU)
#   python e73_more.py vote     -> runs/e73/sites.pt (votes [n, 145 sources] per arm), runs/e73/grid.pt (votes [matrices, 49 states, n])
#   python e73_more.py judge m36 m6     gpt-6-luna on pass-1 and pass-2 states read with one pass-3 or prelude matrix -> runs/e73/luna2/<lens>/
#   python e73_more.py held     held-out typo (cand's typoh and mlt): states 6, 9 and 12 read with the detached 3-pass lens's matrix of source 36, gpt-6-luna -> runs/e73/luna2/m36-cand/
#   python e73_more.py shift    an exit lens at a core state against the 3-pass lens of the same layer on pass 3 (needs weights/e73/) -> runs/e73/shift.json
#   python e73_more.py fig      -> figures/e73_followups.html
# A vote is 1 when the line votes for the gold, 2 for the final answer, 3 for another option, 0 for nothing (or a tie at the best rank), -1 where there is no line. Two-hop and arithmetic questions are in their
# answer-in-options form (e61_opts.with_answer), as in e73_score.py.
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor

import plotly.graph_objects as go
from huggingface_hub import hf_hub_download
from plotly.subplots import make_subplots
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoTokenizer

from mechtools import *

sys.path.append("looped-lens-challenge/final-evals")
from lens_eval import data, scoring
from lens_eval.run import evaluate
from e61_opts import with_answer

OUT = "runs/e73"
FAM = json.load(open("runs/e70/unknown.json"))["family"]  # E58's families of clean's questions

def J(folder, chunks, s):
    """[d, d] fp32: the mean Jacobian of a fit under weights/e73/ at source s."""
    total, n = 0, 0
    for c in chunks:
        with safe_open(f"weights/e73/{folder}/sums_{c:03d}.safetensors", "pt") as f:
            row = f.get_tensor("idx").tolist().index(s)
            total, n = total + f.get_slice("J_mean")[row], n + f.get_tensor("count")[row].item()
    return total / n

if sys.argv[1] == "vote":
    table, seen = pickle.load(open(f"{OUT}/luna_pairs.pkl", "rb"))
    n_ = scoring._norm
    where, naming = defaultdict(list), defaultdict(set)  # normalized token -> its vocabulary ids; option -> the tokens that name it
    for j, x in enumerate(AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini").batch_decode([[i] for i in range(200058)])): where[n_(x.replace("\n", "\\n"))].append(j)
    for x, o in table: naming[o].add(x)
    S, G = t.load(f"{OUT}/sites_tokens.pt"), t.load(f"{OUT}/grid_tokens.pt")
    qs = data.read_questions("data/clean.jsonl") | data.read_questions("data/arith2.jsonl")
    rows = [with_answer(qs[i]) or qs[i] for i in S["ids"]]
    assert G["ids"] == S["ids"][:len(G["ids"])]
    lut, kn = np.zeros(200058, np.int16), np.zeros(200058, bool)  # per question: the options a token names, as bits; whether luna has judged the token against every option
    def vote(x, gold, ans):
        """x: [..., 10] token ids, best first -> [...] votes. A line votes for the option named at the best rank that names any, if it is the only one named there."""
        b = lut[x]
        first = np.take_along_axis(b, (b != 0).argmax(-1)[..., None], -1)[..., 0]
        return np.select([x[..., 0] < 0, first == 0, first == gold, first == ans, first & (first - 1) == 0], [-1, 0, 1, 2, 3], 0)
    V = {arm: np.zeros((len(rows), 145), np.int8) for arm in S["tokens"]}
    GV = np.zeros(G["tokens"].shape[:3], np.int8)
    known, lines, gknown = Counter(), Counter(), np.zeros(len(G["mats"]))
    for k, q in enumerate(pbar(rows)):
        opts = [n_(o) for o in q["options"]]
        lut[:], kn[:] = 0, False
        for o, opt in enumerate(opts):
            for x in naming[opt] | {opt}: lut[where[x]] |= 1 << o
        kn[[j for x in set.intersection(*(seen.get(o, set()) for o in opts)) for j in where[x]]] = True
        gold, ans = 1 << opts.index(n_(q["intermediate"])), 1 << opts.index(n_(q["answer"])) if "swapped_out" in q else 0
        for arm, T in S["tokens"].items():
            x = T[k].numpy()
            V[arm][k] = vote(x, gold, ans)
            known[arm], lines[arm] = known[arm] + kn[x[x[:, 0] >= 0]].sum(), lines[arm] + 10 * (x[:, 0] >= 0).sum()
        if k < GV.shape[2]:
            x = G["tokens"][:, :, k].numpy()
            GV[:, :, k], gknown = vote(x, gold, ans), gknown + kn[x].mean((1, 2)) / GV.shape[2]
    fam = ["arith2-eq" if i.startswith("arith2") else FAM.get(i) or "c-hop-own" for i in S["ids"]]
    split = [qs[i].get("split", "arith2") for i in S["ids"]]
    t.save({"ids": S["ids"], "family": fam, "split": split, "votes": {arm: t.tensor(v) for arm, v in V.items()}, "unknown": {arm: float(1 - known[arm] / lines[arm]) for arm in V}}, f"{OUT}/sites.pt")
    t.save({"ids": G["ids"], "family": fam[:GV.shape[2]], "split": split[:GV.shape[2]], "mats": G["mats"], "votes": t.tensor(GV), "unknown": t.tensor(1 - gknown)}, f"{OUT}/grid.pt")
    print("never judged by luna, per arm: " + ", ".join(f"{arm} {1 - known[arm] / lines[arm]:.1%}" for arm in V))
    old = t.load(f"{OUT}/sweep.pt")  # e73_score.py's votes for the block states of the same questions (its first rows), from the table as it was then
    for arm in V:
        if arm in old["votes"]:
            a, b = old["votes"][arm][:len(rows), :49].numpy(), V[arm][:, :49]
            print(f"  {arm}: agrees with sweep.pt on {(a == b)[a >= 0].mean():.4f} of lines")

CROSS = {"m36": ("nxgorh-p3", 36), "m6": ("nxgorh-p3", 6)}  # lens -> the one matrix it reads states 6, 9, 12, 22 and 24 with; fixed before any gpt-6-luna call
LUNA_FAMS = ("c-typo", "c-hop", "c-hop-own", "c-multi")
if sys.argv[1] == "judge":  # gpt-6-luna on the CROSS lenses, one call per question -> runs/e73/luna2/<lens>/
    G = t.load(f"{OUT}/grid_tokens.pt")
    tok, mats = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini"), [tuple(m) for m in G["mats"]]
    qs = data.read_questions("data/clean.jsonl")
    keep = [(j, i) for j, i in enumerate(G["ids"]) if (FAM.get(i) or "c-hop-own") in LUNA_FAMS]
    for lens in sys.argv[2:]:
        k = mats.index(CROSS[lens])
        subs = [{"id": i, "readouts": [{"layer": s, "tokens": tok.batch_decode(G["tokens"][k, s, j][:, None])} for s in (6, 9, 12, 22, 24)]} for j, i in keep]
        card = ThreadPoolExecutor().submit(evaluate, subs, name=f"e73_{lens}", model="gpt-6-luna", questions={i: with_answer(qs[i]) or qs[i] for _, i in keep}, out_dir=f"{OUT}/luna2/{lens}").result()
        print(f"{lens}: calls {card['run']['judge_calls_made']}, cost ${card['run']['judge_cost_usd']}", flush=True)

if sys.argv[1] == "shift":  # an exit lens at a core state against the 3-pass lens of the same layer on pass 3, as cosines of the full fits -> runs/e73/shift.json
    cos = lambda a, b: ((a * b).sum() / a.norm() / b.norm()).item()
    with safe_open(hf_hub_download("eekay/looplens-jlens", "jlens-final-fw160/jlens.safetensors"), "pt") as f:
        out = {s: cos(J("plain-p1-fw0-64", [0, 1, 2, 3], s), f.get_slice("J_mean")[s + 24].float()) for s in pbar(range(7, 19))}  # plain 1-pass lens at s, jlens-final-fw160 at s + 24
    out |= {s: cos(J("nxgorh-p2-fw0-48", [0, 1, 2], s), J("nxgorh-p3-fw0-32", [0, 1], s + 12)) for s in pbar(range(19, 31))}  # detached 2-pass lens at s, detached 3-pass lens at s + 12
    json.dump(out, open(f"{OUT}/shift.json", "w"))
    print({s: round(x, 3) for s, x in out.items()})

if sys.argv[1] == "fig":
    S, G, D, shift, luna1 = t.load(f"{OUT}/sites.pt"), t.load(f"{OUT}/grid.pt"), t.load(f"{OUT}/gram.pt"), json.load(open(f"{OUT}/shift.json")), json.load(open(f"{OUT}/luna_table.json"))
    GRAY, ORANGE, YELLOW, BLUE, TEAL, PURPLE, PINK = "#8a8a85", "#e8843c", "#f2c14e", "#4fa3e3", "#5fd0b0", "#c58af9", "#e77fb3"
    BLOCKS = {"prelude": (0, 6), "pass 1": (7, 18), "pass 2": (19, 30), "pass 3": (31, 42), "coda": (43, 48)}
    titles = ["Two-hop (218): share of questions whose line votes for the bridge, at three kinds of source", "Typo (199): share whose line votes for the intended word, at three kinds of source",
              "Are two lenses the same matrix? Cosine between them, by state", "How much a state moves the final state: mean norm of the lens's output on clean's questions (log scale)",
              "All of clean (holdout, 423): one state read with different matrices of the detached 3-pass lens", "gpt-6-luna: the states at the end of core block 2 on passes 1 and 2 (12 and 24), read with five matrices"]
    fig = make_subplots(rows=3, cols=2, subplot_titles=titles, vertical_spacing=0.1, horizontal_spacing=0.06)
    line = lambda xs, ys, name, color, row, col, dash=None, group=None, show=True: fig.add_trace(go.Scatter(x=list(xs), y=[float(y) for y in ys], mode="lines", line=dict(color=color, width=2, dash=dash), name=name, legendgroup=group, legendgrouptitle_text=group, showlegend=show), row=row, col=col)
    # row 1: the sublayer inputs
    fam = np.array(S["family"])
    for col, f in ((1, "c-hop"), (2, "c-typo")):
        m = t.tensor(fam == f)
        for arm, label, color in (("logit", "logit lens", GRAY), ("nxgorh-p3", "detached 3-pass J-lens", YELLOW)):
            for site, off, dash in (("block state entering the visit", 0, None), ("attention input", 49, "dash"), ("MoE input", 97, "dot")):
                line(range(48), (S["votes"][arm][m][:, off:off + 48] == 1).float().mean(0), f"{label}, {site}", color, 1, col, dash, "top row", col == 1)
    # row 2 left: cosines
    H, g = [tuple(h) for h in D["halves"]], D["gram"]
    ip = lambda a, i, b, j: g[:49, H.index((a, "J_mean", i)), H.index((b, "J_mean", j))]
    half = lambda a: ip(a, 0, a, 1) / (ip(a, 0, a, 0) * ip(a, 1, a, 1)).sqrt()
    def true_cos(a, b):
        """Cosine between two arms' mean Jacobians with the sampling noise taken out: products of half fits on disjoint prompts only. Left blank where a half fit is mostly noise."""
        c = 0.5 * (ip(a, 0, b, 1) + ip(a, 1, b, 0)) / (ip(a, 0, a, 1) * ip(b, 0, b, 1)).sqrt()
        return t.where((half(a) > 0.1) & (half(b) > 0.1), c, t.nan)
    for a, b, label, color in (("plain-p3", "nxgorh-p3", "plain against detached backward, 3 passes, same state", ORANGE), ("nxgorh-p2", "nxgorh-p3", "2-pass against 3-pass lens (detached), same state", TEAL), ("plain-p1", "plain-p2", "1-pass against 2-pass lens (plain), same state", BLUE)):
        line(range(49), true_cos(a, b), label, color, 2, 1, group="middle left")
    line(shift, shift.values(), "exit lens at this state against the 3-pass lens at the same layer on pass 3", PURPLE, 2, 1, group="middle left")
    # row 2 right: gains
    names = D["names"]
    for arm, label, color in (("plain-p3-160", "plain 3-pass lens (160 prompts)", ORANGE), ("nxgorh-p3", "detached 3-pass lens", YELLOW), ("plain-p1", "plain 1-pass lens", BLUE), ("nxgorh-p2", "detached 2-pass lens", TEAL)):
        ys = D["gain"][:49, names.index(arm)]
        line([s for s in range(49) if ys[s] == ys[s]], ys[ys == ys], label, color, 2, 2, group="middle right")
    fig.update_yaxes(type="log", tickvals=[0.1, 0.3, 1, 3, 10, 30], row=2, col=2)
    # row 3 left: the grid
    mats, hold, dev = [tuple(m) for m in G["mats"]], t.tensor([s == "holdout" for s in G["split"]]), t.tensor([s == "dev" for s in G["split"]])
    gold = G["votes"] == 1
    rh, rd = gold[:, :, hold].float().mean(-1), gold[:, :, dev].float().mean(-1)  # [matrices, states]
    own, logit = [mats.index(("nxgorh-p3", s)) for s in range(49)], mats.index(("logit", 0))
    pick = rd[own + [logit]].argmax(0)
    line(range(49), rh[logit], "logit lens", GRAY, 3, 1, group="bottom left")
    line(range(49), [rh[own[s], s] for s in range(49)], "the state's own matrix", YELLOW, 3, 1, group="bottom left")
    line(range(49), [rh[(own + [logit])[pick[s]], s] for s in range(49)], "the best of the lens's 49 matrices and the logit lens, chosen on dev", PINK, 3, 1, group="bottom left")
    line(range(7, 31), [rh[own[s + 24 if s < 19 else s + 12], s] for s in range(7, 31)], "the matrix of the same layer on pass 3", PURPLE, 3, 1, group="bottom left")
    # row 3 right: gpt-6-luna
    QS = {i: with_answer(q) or q for i, q in data.read_questions("data/clean.jsonl").items()}
    votes = {lens: {r["id"]: r["layer_votes"] for r in map(json.loads, open(f"{OUT}/luna2/{lens}/results.jsonl"))} for lens in CROSS}
    share = lambda lens, f, s: float(np.mean([v.get(s) == QS[i]["intermediate"] for i, v in votes[lens].items() if (FAM.get(i) or "c-hop-own") == f]))
    old = lambda lens, f, s: luna1[f"{lens}|{f}"]["gold"][luna1[f"{lens}|{f}"]["sources"].index(s)]
    cells = [(f, s) for f in ("c-typo", "c-hop", "c-multi") for s in ("12", "24")]
    xs = [f"{dict(zip(('c-typo', 'c-hop', 'c-multi'), ('typo', 'two-hop', 'other languages')))[f]}<br>state {s}" for f, s in cells]
    for label, color, ys in (("logit lens", GRAY, [old("logit", f, s) for f, s in cells]), ("the state's own matrix (detached 3-pass)", YELLOW, [old("nxgorh-p3", f, s) for f, s in cells]), ("exit lens (plain 1-pass at 12, 2-pass at 24)", BLUE, [old("plain-exit", f, s) for f, s in cells]),
                             ("pass 3's matrix of the same layer (36)", PURPLE, [share("m36", f, s) for f, s in cells]), ("the prelude output's matrix (6)", TEAL, [share("m6", f, s) for f, s in cells])):
        fig.add_trace(go.Bar(x=xs, y=ys, text=[f"{y:.2f}" for y in ys], textposition="outside", marker=dict(color=color, line=dict(width=0)), name=label, legendgroup="bottom right", legendgrouptitle_text="bottom right"), row=3, col=2)
    for r, c in ((1, 1), (1, 2), (2, 1), (2, 2), (3, 1)):
        for name, (a, b) in BLOCKS.items():
            if a: fig.add_vline(x=a - 0.5, line=dict(color="#3a3a37", width=1), row=r, col=c)
            fig.add_annotation(x=(a + b) / 2, y=0.98, yref="y domain", text=name, showarrow=False, font=dict(color=GRAY, size=11), row=r, col=c)
        if (r, c) != (2, 2): fig.update_yaxes(range=[0, 1.1], row=r, col=c)
        fig.update_xaxes(title_text="visit" if r == 1 else "source state (s: the active block entering visit s; 18 and 30 are the finished sums of passes 1 and 2)", row=r, col=c)
    fig.update_yaxes(range=[0, 1.1], row=3, col=2)
    fig.update_layout(template="plotly_dark", paper_bgcolor="#151513", plot_bgcolor="#1c1c1a", font=dict(family="Inter, sans-serif", size=12, color="#d8d6cf"), height=1560, width=1750, margin=dict(t=210), barmode="group", legend=dict(orientation="h", y=-0.06, groupclick="toggleitem"),
        title=dict(y=0.985, yanchor="top", text="E73 follow-ups: what a J-lens of a pass-1 or pass-2 state measures<br><sup>A core state on pass 1 or 2 has two different linear readings. Read as if the model stopped after that pass (an exit lens), it is nearly the 3-pass lens of the same layer on pass 3 (cosine 0.8 to 0.96), and typo words are readable.<br>"
            "Read through the passes that follow (the 3-pass lens at that state), it is an unrelated matrix (cosine 0.03 to 0.11 with the exit lens), moves the final state by about 1% of its norm, and names nothing.<br>"
            "Sublayer inputs give no earlier read of a hidden step. Line panels are luna-table votes (40 to 80% of tokens never judged, so levels are understated); the bars are gpt-6-luna.</sup>"))
    fig.write_html("figures/e73_followups.html", include_plotlyjs="cdn")

if sys.argv[1] == "held":
    qs = {i: q for i, q in data.read_questions("data/cand.jsonl").items() if FAM.get(i) in ("typoh", "mlt")}
    with safe_open("runs/sup/cand_states.safetensors", "pt") as f:
        ids = json.loads(f.metadata()["ids"])
        H = f.get_tensor("cstates")[[ids.index(i) for i in qs]][:, [6, 9, 12]].float()  # the entry's position
    W = load_file("weights/unembed.safetensors")
    U, g, M = W["model.llm.unembed.weight"][:200058].float(), W["model.llm.norm.weight"].float(), J("nxgorh-p3-fw0-32", [0, 1], 36)
    tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
    with t.inference_mode():
        x = (H @ M.T).bfloat16().float()
        top = ((g * (x * t.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6))).bfloat16().float() @ U.T).topk(10).indices  # [n, 3, 10]
    subs = [{"id": i, "readouts": [{"layer": s, "tokens": tok.batch_decode(top[k, j][:, None])} for j, s in enumerate((6, 9, 12))]} for k, i in enumerate(qs)]
    card = ThreadPoolExecutor().submit(evaluate, subs, name="e73_m36-cand", model="gpt-6-luna", questions=qs, out_dir=f"{OUT}/luna2/m36-cand").result()
    print(f"calls {card['run']['judge_calls_made']}")
