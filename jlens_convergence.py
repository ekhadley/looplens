#%% how many prompts jlens-final-fw160 needed. Two fits on disjoint sets of n prompts are compared, at every visit and for both estimators:
# how many of their top 10 tokens they share on the dev questions, and how far apart the two matrices are.
# Needs the 16-prompt chunk sums from the Hub: hf download eekay/looplens-jlens --include "jlens-final-fw160/sums_*" --local-dir weights
from safetensors import safe_open
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mechtools import *

from utils import load_set, logit_lens, local

D = "weights/jlens-final-fw160"
SRC = [6 if u in (18, 30) else u for u in range(48)]  # box_utils.run_visits source index of the state entering visit u
PAIRS = {16: (range(0, 1), range(1, 2)), 32: (range(0, 2), range(2, 4)), 64: (range(0, 4), range(4, 8)), 80: (range(0, 5), range(5, 10))}  # prompts per fit -> the two disjoint sets of chunks

def mean_J(key, chunks):
    """The mean Jacobian over these chunks' prompts, for the state entering each visit: [48, d, d]."""
    total = 0
    for c in chunks:
        with safe_open(f"{D}/sums_{c:03d}.safetensors", "pt") as f: total = total + f.get_slice(key)[:49]
    return (total / (16 * len(chunks)))[SRC]

def top10(J, H):
    """The 10 highest tokens of unembed(J h) at every visit of every question: [question, visit, 10] token ids. With J None, the logit lens."""
    read = lambda h: logit_lens(local, h if J is None else t.einsum("vij,qvj->qvi", J, h.float()).to(t.bfloat16)).topk(10).indices
    return t.cat([read(H[q:q + 16]) for q in range(0, len(H), 16)])

shared = lambda a, b: (a[..., :, None] == b[..., None, :]).any(-1).float().mean((0, 2)).cpu()  # [visit] share of top 10 tokens that two readouts have in common, averaged over questions

#%%
compute = True
if compute:
    H = t.stack([t.load(f"acts/local/{i}.pt")[:, -1] for i in pbar(load_set("dev"), desc="dev states")]).cuda()  # [question, visit, d], the last token
    out = {"logit_top10": top10(None, H).cpu()}
    for key in ("J_mean", "J_last"):
        for n, (a, b) in PAIRS.items():
            Ja, Jb = mean_J(key, a).cuda(), mean_J(key, b).cuda()
            out[key, n, "tokens"] = shared(top10(Ja, H), top10(Jb, H))
            out[key, n, "matrix"] = ((Ja - Jb).norm(dim=(1, 2)) / 2**0.5 / (0.5 * (Ja + Jb)).norm(dim=(1, 2))).cpu()  # the two fits' errors are independent, so their difference is sqrt 2 times one fit's error
            print(f"{cyan}{key}, {n} prompts per fit: shared top-10 tokens {out[key, n, 'tokens'].mean():.3f} (lowest visit {out[key, n, 'tokens'].min():.3f}), matrix error {out[key, n, 'matrix'].mean():.3f}{endc}", flush=True)
        full = top10(mean_J(key, range(10)).cuda(), H)
        out[key, "full_top10"], out[key, "vs_logit"] = full.cpu(), shared(full, out["logit_top10"].cuda())
    t.save(out, f"{D}/convergence.pt")

#%% figure: one column per estimator, tokens shared on top and matrix error below, one line per fit size
out = t.load(f"{D}/convergence.pt")
ESTIMATORS = {"J_mean": "mean estimator (the paper's)", "J_last": "last estimator (same position only)"}
BLUES = dict(zip(PAIRS, ["#184f95", "#2a78d6", "#6da7ec", "#b7d3f6"]))
BLOCKS = {"prelude": (0, 5), "pass 1": (6, 17), "pass 2": (18, 29), "pass 3": (30, 41), "coda": (42, 47)}
fig = make_subplots(rows=2, cols=2, shared_xaxes=True, shared_yaxes=True, column_titles=list(ESTIMATORS.values()), horizontal_spacing=0.03, vertical_spacing=0.07)
for col, key in enumerate(ESTIMATORS, 1):
    for row, (what, hover) in enumerate({"tokens": "%{y:.0%} of top-10 tokens shared", "matrix": "matrix error %{y:.2f}"}.items(), 1):
        for n in PAIRS:
            fig.add_trace(go.Scatter(x=list(range(48)), y=out[key, n, what].tolist(), mode="lines", line=dict(color=BLUES[n], width=2), name=f"{n} prompts per fit", legendgroup=str(n), showlegend=row == col == 1, hovertemplate=hover), row=row, col=col)
        for name, (a, b) in BLOCKS.items():
            if a: fig.add_vline(x=a - 0.5, line=dict(color="#383835", width=1), row=row, col=col)
            if row == 1: fig.add_annotation(x=(a + b) / 2, y=1.07, text=name, showarrow=False, font=dict(color="#898781", size=12), row=row, col=col)
    fig.add_hline(y=2**0.5, line=dict(color="#898781", width=1, dash="dot"), row=2, col=col)
    fig.add_annotation(x=47, y=2**0.5, text="no shared signal (√2)", showarrow=False, xanchor="right", yanchor="bottom", font=dict(color="#898781", size=12), row=2, col=col)
    fig.update_xaxes(title_text="visit (the state entering it)", row=2, col=col)
fig.update_xaxes(tickvals=[0, 6, 12, 18, 24, 30, 36, 42, 47], range=[-0.5, 47.5], showgrid=False, linecolor="#383835", zeroline=False)
fig.update_yaxes(gridcolor="#2c2c2a", linecolor="#383835", zeroline=False)
fig.update_yaxes(title_text="top-10 tokens shared by two fits", tickformat=".0%", range=[0, 1.12], row=1, col=1)
fig.update_yaxes(title_text="relative error of one fit's matrix", range=[0, 1.5], row=2, col=1)
fig.update_layout(
    title=dict(text="jlens-final-fw160: two fits on different prompts agree in the coda and late pass 3, and not on pass 1<br><sup>Each line compares two fits on disjoint sets of FineWeb prompts. Top: how many of the 10 highest tokens they share at the last token of the 797 dev questions.<br>Bottom: the distance between the two matrices, as the error of one fit relative to the matrix. Visits 6, 18 and 30 read the same state, the prelude output.</sup>", font=dict(size=17)),
    template="plotly_dark", paper_bgcolor="#0d0d0d", plot_bgcolor="#1a1a19", font=dict(family="system-ui, -apple-system, 'Segoe UI', sans-serif", color="#c3c2b7", size=13),
    hovermode="x unified", legend=dict(orientation="h", x=0, y=-0.11, traceorder="normal"), height=840, margin=dict(t=150, l=70, r=30, b=90))
os.makedirs("figures", exist_ok=True)
open("figures/jlens_convergence.html", "w").write(f"<body style='background:#0d0d0d;margin:0'>{fig.to_html(full_html=False, include_plotlyjs='cdn')}</body>")
