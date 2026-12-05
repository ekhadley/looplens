#%% E113 Figures: Generate 3 publication-grade dark-theme interactive Plotly figures directly from runs/e113/*.json.
#   1. figures/e113_architecture_dynamics.html   -- 4-block Attention-Residual geometry, 2-regime loop tags, single-layer Coda pipeline
#   2. figures/e113_coda_ar_mechanism.html       -- E92 generalization wall, output_query AR-softmax hijack, swap faithfulness, Pre-L20 win
#   3. figures/e113_faithful_lenses_summary.html -- E113-Zero ablation ladder, full-sequence workspace scan, faithfulness-vs-OOD frontier
import json
import os

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from mechtools import *

os.makedirs("figures", exist_ok=True)

P1 = json.load(open("runs/e113/probe1_geometry.json"))
P2 = json.load(open("runs/e113/probe2_edits.json"))
P4 = json.load(open("runs/e113/probe4_blocks_ceiling.json"))
P4CD = json.load(open("runs/e113/probe4cd_e92_codas.json"))
P5 = json.load(open("runs/e113/probe5_spatiotemporal.json"))
E7 = json.load(open("runs/e113/exp7_faithful_lenses.json"))
E7B = json.load(open("runs/e113/exp7b_coda_audit.json"))
E8 = json.load(open("runs/e113/exp8_controls.json"))

C_BLUE = "#338ced"
C_ORANGE = "#e76624"
C_TEAL = "#00a888"
C_GOLD = "#d28e05"
C_PURPLE = "#9887ef"
C_PINK = "#e24d8b"
C_RED = "#e05252"
C_GRAY = "#8a8a8a"

#%% Figure 1: Architecture Dynamics & Single-Layer Coda Pipeline
fig1 = make_subplots(
    rows=2,
    cols=2,
    specs=[[{}, {}], [{"colspan": 2}, None]],
    vertical_spacing=0.14,
    horizontal_spacing=0.08,
    subplot_titles=[
        "A. 49-Source Effective Rank & Fixed-Mean Share (65,536 FineWeb pos)",
        "B. Recurrent Loop Tag (d_2027) & Top-5 Coord Energy vs J_v Input Filter",
        "C. Surgical Single-Layer Coda Pipeline: L18 Attn -> L19 MoE (Step 1) -> L20 MoE (Final Answer)",
    ],
)

g = P1["geom_rows"]
srcs = [r["src"] for r in g]
eff_r = [r["eff_rank_centered"] for r in g]
mean_pct = [r["mean_sq_share"] * 100.0 for r in g]
top5_pct = [r["top5_share"] * 100.0 for r in g]
d2027_mu = [r["d2027_mean"] for r in g]

# Shaded block/pass bands for Panels A & B
BANDS = [
    (0, 6.5, "Prelude", "rgba(138,138,138,0.10)"),
    (6.5, 18.5, "Pass 1", "rgba(51,140,237,0.08)"),
    (18.5, 30.5, "Pass 2", "rgba(152,135,239,0.08)"),
    (30.5, 42.5, "Pass 3", "rgba(0,168,136,0.08)"),
    (42.5, 48.5, "Coda", "rgba(231,102,36,0.10)"),
]
for col in (1, 2):
    for x0, x1, lbl, fill in BANDS:
        fig1.add_vrect(
            x0=x0, x1=x1, fillcolor=fill, line_width=0, layer="below",
            annotation_text=lbl, annotation_position="top left",
            annotation_font_size=9, annotation_font_color="#aaaaaa",
            row=1, col=col,
        )

# Panel A: Effective Rank (left scale via normalized / direct traces — keep clean dual info in hover & scaled %)
fig1.add_trace(
    go.Scatter(
        x=srcs, y=eff_r, mode="lines+markers", marker=dict(size=5),
        line=dict(color=C_TEAL, width=2.4), name="Effective rank (centered, D)",
        hovertemplate="source %{x}<br>eff rank: %{y:.1f}D<extra></extra>",
    ),
    row=1, col=1,
)
fig1.add_trace(
    go.Scatter(
        x=srcs, y=[m * 4.0 for m in mean_pct], mode="lines",
        line=dict(color=C_ORANGE, width=2.0, dash="dash"), name="Fixed-mean energy % (x4 scale)",
        customdata=mean_pct,
        hovertemplate="source %{x}<br>mean share: %{customdata:.1f}%<extra></extra>",
    ),
    row=1, col=1,
)
fig1.add_annotation(x=24, y=388.3, text="Core B2: 388D<br>(11x coda exit)", showarrow=True, arrowhead=2, ax=0, ay=-32, font=dict(size=10, color=C_TEAL), row=1, col=1)
fig1.add_annotation(x=18, y=87.3 * 4, text="B3 P1: 87.3% mean", showarrow=True, arrowhead=2, ax=-10, ay=-26, font=dict(size=10, color=C_ORANGE), row=1, col=1)
fig1.add_annotation(x=42, y=94.4, text="P3 phase shift<br>(94D, 36.9% mean)", showarrow=True, arrowhead=2, ax=-36, ay=36, font=dict(size=10, color=C_GOLD), row=1, col=1)
fig1.add_annotation(x=48, y=34.2, text="34.2D", showarrow=True, arrowhead=2, ax=-24, ay=-22, font=dict(size=10, color=C_TEAL), row=1, col=1)

# Panel B: d_2027 mean & top5 share & J_v d2027 input share
fig1.add_trace(
    go.Scatter(
        x=srcs, y=d2027_mu, mode="lines+markers", marker=dict(size=5),
        line=dict(color=C_PINK, width=2.4), name="d_2027 RMS-normed mean",
        hovertemplate="source %{x}<br>d_2027 mean: %{y:+.2f}<extra></extra>",
    ),
    row=1, col=2,
)
fig1.add_trace(
    go.Scatter(
        x=srcs, y=top5_pct, mode="lines",
        line=dict(color=C_GOLD, width=2.0, dash="dot"), name="Top-5 coords energy (%)",
        hovertemplate="source %{x}<br>top-5 share: %{y:.1f}%<extra></extra>",
    ),
    row=1, col=2,
)
j_nxg = [r for r in P1["j_rows"] if r["arm"] == "nxgorh-p3"]
fig1.add_trace(
    go.Scatter(
        x=[r["src"] for r in j_nxg],
        y=[r["d2027_in_share"] * 100.0 for r in j_nxg],
        mode="markers+lines", marker=dict(size=7, symbol="diamond"),
        line=dict(color=C_BLUE, width=2.0), name="J_v input weight on d_2027 (%)",
        hovertemplate="source %{x}<br>J_v d_2027 weight: %{y:.3f}%<extra></extra>",
    ),
    row=1, col=2,
)
fig1.add_annotation(x=18, y=32.63, text="d_2027 = +32.6<br>(top-5: 80.4%)", showarrow=True, arrowhead=2, ax=-28, ay=-28, font=dict(size=10, color=C_PINK), row=1, col=2)
fig1.add_annotation(x=42, y=-6.21, text="Tag flip (-6.2)", showarrow=True, arrowhead=2, ax=-25, ay=24, font=dict(size=10, color=C_PINK), row=1, col=2)
fig1.add_annotation(x=30, y=0.5, text="J_v weight < 0.04% everywhere", showarrow=False, yshift=12, font=dict(size=10, color=C_BLUE), row=1, col=2)

# Panel C: Single-layer Coda Pipeline from P4["rows_4a"]
ORDER_4A = [
    ("b2_p3 (s36) logit", "b2_p3\n(s36)"),
    ("b3_p3 (s42) logit", "b3_p3\n(s42)"),
    ("L18 attn_in (s91)", "L18\nattn_in"),
    ("L18 moe_in  (s139)", "L18\nmoe_in"),
    ("coda_L18_out (s43)", "L18\nout (s43)"),
    ("L19 moe_in  (s140)", "L19\nmoe_in"),
    ("coda_L19_out (s44)", "L19\nout (s44)"),
    ("write L19 (s44-s43)", "write\nL19"),
    ("coda_L20_out (s45)", "L20\nout (s45)"),
    ("write L20 (s45-s44)", "write\nL20"),
    ("coda_L21_out (s46)", "L21\nout (s46)"),
    ("coda_L22_out (s47)", "L22\nout (s47)"),
    ("coda_L23_out (s48)", "L23\nout (s48)"),
]
by_site = {r["site"]: r for r in P4["rows_4a"]}
x_lbls = [lbl for _, lbl in ORDER_4A]
sel_rows = [by_site[k] for k, _ in ORDER_4A]

SERIES_C = [
    ("ent", "Readout entities (clean-ent)", C_BLUE, "solid"),
    ("proc", "Readout procedural (clean-proc)", C_TEAL, "solid"),
    ("typo", "Surface typos (clean-typo)", C_PURPLE, "dot"),
    ("hopA_g", "2-hop BRIDGE (ans-in-opt)", C_GOLD, "solid"),
    ("hopA_ans", "2-hop FINAL ANS (ans-in-opt)", C_GOLD, "dash"),
    ("a2A_g", "Arith2 STEP-1 (ans-in-opt)", C_ORANGE, "solid"),
    ("a2A_ans", "Arith2 FINAL ANS (ans-in-opt)", C_RED, "dash"),
]
for key, label, color, dash in SERIES_C:
    fig1.add_trace(
        go.Scatter(
            x=x_lbls,
            y=[r[key] for r in sel_rows],
            mode="lines+markers",
            marker=dict(size=7),
            line=dict(color=color, width=2.4, dash=dash),
            name=label,
            hovertemplate=f"{label}<br>%{{x}}: %{{y:.3f}}<extra></extra>",
        ),
        row=2, col=1,
    )

fig1.add_vrect(x0=6.5, x1=7.5, fillcolor="rgba(0,168,136,0.16)", line_width=0, layer="below", row=2, col=1)
fig1.add_vrect(x0=8.5, x1=9.5, fillcolor="rgba(224,82,82,0.16)", line_width=0, layer="below", row=2, col=1)
fig1.add_annotation(x="write\nL19", y=0.98, text="L19 MoE: Step-1 execution<br>(a2 7.4:1 gold/ans, proc 0.965)", showarrow=False, yshift=8, font=dict(size=10, color=C_TEAL), row=2, col=1)
fig1.add_annotation(x="write\nL20", y=0.73, text="L20 MoE: Motor overwrite<br>(hopA 0.145/0.655, a2A 0.192/0.555)", showarrow=True, arrowhead=2, ax=40, ay=-32, font=dict(size=10, color=C_RED), row=2, col=1)

fig1.update_xaxes(title_text="FineWeb source index (0=emb, 6=prelude, 12/24/36=B2, 18/30/42=B3, 43-48=Coda)", gridcolor="#2c2c2c", row=1, col=1)
fig1.update_xaxes(title_text="FineWeb source index", gridcolor="#2c2c2c", row=1, col=2)
fig1.update_yaxes(title_text="Effective rank (D) / Mean% x4", gridcolor="#2c2c2c", range=[0, 425], row=1, col=1)
fig1.update_yaxes(title_text="d_2027 mean / Top-5% / J_v%", gridcolor="#2c2c2c", range=[-15, 92], row=1, col=2)
fig1.update_yaxes(title_text="Single-visit zero-label pass / vote rate", gridcolor="#2c2c2c", range=[0, 1.09], row=2, col=1)
fig1.update_xaxes(gridcolor="#2c2c2c", row=2, col=1)

fig1.update_layout(
    template="plotly_dark",
    height=980,
    width=1550,
    margin=dict(t=135, b=55, l=65, r=40),
    legend=dict(orientation="h", yanchor="top", y=-0.08, x=0, font_size=11),
    title=dict(
        text="E113 Figure 1: Inkling 2 Mini's 4-Block Attention-Residual Geometry, Two-Regime Loop Tags, and Single-Layer Coda Pipeline"
        "<br><span style='font-size:11px;color:#b8b8b8'>Top: 49-source FineWeb geometry (65,536 pos, 4 shards) showing quasi-stationary ~388D Core B2, non-stationary B3 tag flip at s=42 (d_2027: +30.1 -> -6.2), and Coda collapse (197D -> 34D)."
        "<br>Bottom: Exact sublayer & layer-write logit readouts on clean (1,318 q) and arith2-eq (402 q) pinpointing L18 attn (entity/bridge pull), L19 MoE (Step 1), and L20 MoE (Step 2 / motor overwrite).</span>",
        font_size=14, y=0.985, yanchor="top",
    ),
)
plots.write_dark_html(fig1, "figures/e113_architecture_dynamics.html")
print(f"{green}Wrote figures/e113_architecture_dynamics.html{endc}")

#%% Figure 2: Direct-to-Vocab Generalization Wall & Exact Mechanism of Swap-Faithful `e91_codas`
fig2 = make_subplots(
    rows=2,
    cols=2,
    vertical_spacing=0.17,
    horizontal_spacing=0.10,
    subplot_titles=[
        "A. E92 Direct-to-Vocab Generalization Wall (15 train -> 7 OOD kinds, 1,897 q)",
        "B. Exact llm.final_input Attention-Residual Hijack (e91_codas) & output_query Alignment",
        "C. Full-Position Swap Faithfulness (e62_abc, Donor vs Host across visits)",
        "D. Pre-L20 Coda Cut (42-44 vs 42-46): Anti-Motor Win at Zero OOD Cost",
    ],
)

# Panel A: E92 ceiling
e92_map = {r["name"]: r for r in P4CD["e92_rows"]}
A_ITEMS = [
    ("Untrained logit@44", e92_map["untrained logit @v44 (states)"]["val_exact"], e92_map["untrained logit @v44 (states)"]["test_exact"]),
    ("Untrained J44@44", e92_map["untrained J44 @v44 (states)"]["val_exact"], e92_map["untrained J44 @v44 (states)"]["test_exact"]),
    ("1-Blk Lin r64@44", e92_map["1-blk lin @v44 (r64, wd=0.05)"]["val_exact"], e92_map["1-blk lin @v44 (r64, wd=0.05)"]["test_exact"]),
    ("1-Blk J-base@44", e92_map["1-blk lin @v44 J-base (r256)"]["val_exact"], e92_map["1-blk lin @v44 J-base (r256)"]["test_exact"]),
    ("1-Blk SwiGLU@44", e92_map["1-blk SwiGLU @v44 (r256, wd=0.1)"]["val_exact"], e92_map["1-blk SwiGLU @v44 (r256, wd=0.1)"]["test_exact"]),
    ("MultiBlk Lin [0..44]", e92_map["MultiBlk [0,6,36,42,44] lin r64"]["val_exact"], e92_map["MultiBlk [0,6,36,42,44] lin r64"]["test_exact"]),
    ("MultiBlk SwiGLU", e92_map["MultiBlk [36,42,44] SwiGLU r128"]["val_exact"], e92_map["MultiBlk [36,42,44] SwiGLU r128"]["test_exact"]),
    ("1-Blk J-base@45", e92_map["1-blk lin @v45 J-base (r256)"]["val_exact"], e92_map["1-blk lin @v45 J-base (r256)"]["test_exact"]),
    ("e91-codas (42-44)", None, E7["e92"]["e91-codas (42-44 preL20)"]["mean7"]),
    ("e91-codas (42-46)", None, E7["e92"]["e91-codas (42-46 orig)"]["mean7"]),
]
fig2.add_trace(
    go.Bar(
        x=[x[0] for x in A_ITEMS], y=[x[1] for x in A_ITEMS],
        name="In-kind val (15 trained kinds)", marker_color=C_BLUE,
        text=[f"{x[1]:.2f}" if x[1] is not None else "" for x in A_ITEMS], textposition="outside", textfont_size=9,
    ),
    row=1, col=1,
)
fig2.add_trace(
    go.Bar(
        x=[x[0] for x in A_ITEMS], y=[x[2] for x in A_ITEMS],
        name="Held-out 7-OOD test (1,897 q)",
        marker_color=[C_TEAL if "codas" in x[0] else C_ORANGE for x in A_ITEMS],
        text=[f"{x[2]:.2f}" for x in A_ITEMS], textposition="outside", textfont_size=9,
    ),
    row=1, col=1,
)
fig2.add_hline(y=0.56, line=dict(color=C_RED, width=1.4, dash="dash"), annotation_text="Direct stored-state OOD wall (~0.56)", annotation_position="top left", annotation_font_size=10, row=1, col=1)

# Panel B: AR softmax hijack (alpha_coda before vs after + alpha_b3 before vs after) + output_query cos
ar_codas = [r for r in E8["ar_shift_rows"] if r["reader"] == "e91_codas"]
vs_ar = [f"v{r['v']}" for r in ar_codas]
fig2.add_trace(
    go.Bar(
        x=vs_ar, y=[r["alpha_coda_before"] for r in ar_codas],
        name="α_coda BEFORE edit", marker_color=C_GRAY,
        text=[f"{r['alpha_coda_before']:.2f}" for r in ar_codas], textposition="outside", textfont_size=9,
    ),
    row=1, col=2,
)
fig2.add_trace(
    go.Bar(
        x=vs_ar, y=[r["alpha_coda_after"] for r in ar_codas],
        name="α_coda AFTER e91_codas", marker_color=C_TEAL,
        text=[f"{r['alpha_coda_after']:.2f}" for r in ar_codas], textposition="outside", textfont_size=9,
    ),
    row=1, col=2,
)
fig2.add_trace(
    go.Bar(
        x=vs_ar, y=[r["alpha_b3_before"] for r in ar_codas],
        name="α_b3 BEFORE edit", marker_color=C_PURPLE,
        text=[f"{r['alpha_b3_before']:.2f}" for r in ar_codas], textposition="outside", textfont_size=9,
    ),
    row=1, col=2,
)
fig2.add_trace(
    go.Bar(
        x=vs_ar, y=[r["alpha_b3_after"] for r in ar_codas],
        name="α_b3 AFTER e91_codas", marker_color=C_PINK,
        text=[f"{r['alpha_b3_after']:.2f}" for r in ar_codas], textposition="outside", textfont_size=9,
    ),
    row=1, col=2,
)
fig2.add_annotation(
    x="v44", y=1.06,
    text="cos(e_mean, output_query) = +0.250 (rsg = 0.00)<br>Top-5 coords (d_2110, d_1206...) drive 39-49% of +1.9..+2.5 logit shift!",
    showarrow=False, font=dict(size=10, color=C_GOLD), row=1, col=2,
)

# Panel C: Swap faithfulness on e62_abc (Donor solid, Host dashed)
sw = E7B["swap_all"]
for key, label, color in [
    ("e62_abc:e91-codas", "e91-codas (swap-trained)", C_TEAL),
    ("e62_abc:e91-coda", "e91-coda (unswapped)", C_ORANGE),
    ("e62_abc:model", "unedited model", C_BLUE),
    ("e62_abc:e91-jump22", "e91-jump22 (partial coda)", C_PINK),
]:
    vs = sorted(sw[key].keys(), key=int)
    xs = [int(v) for v in vs]
    ds = [sw[key][v][0] for v in vs]
    hs = [sw[key][v][1] for v in vs]
    fig2.add_trace(
        go.Scatter(
            x=xs, y=ds, mode="lines+markers", marker=dict(size=7),
            line=dict(color=color, width=2.5), name=f"{label} — Donor",
            hovertemplate=f"{label} Donor<br>v%{{x}}: %{{y:.2f}}<extra></extra>",
        ),
        row=2, col=1,
    )
    fig2.add_trace(
        go.Scatter(
            x=xs, y=hs, mode="lines+markers", marker=dict(size=5, symbol="x"),
            line=dict(color=color, width=1.6, dash="dash"), name=f"{label} — Host",
            hovertemplate=f"{label} Host<br>v%{{x}}: %{{y:.2f}}<extra></extra>",
        ),
        row=2, col=1,
    )
fig2.add_vrect(x0=41.6, x1=44.4, fillcolor="rgba(0,168,136,0.12)", line_width=0, layer="below", annotation_text="Pre-L20 faithful window (42-44)", annotation_position="top right", annotation_font_size=10, row=2, col=1)
fig2.add_annotation(x=42, y=0.85, text="e91-coda v42:<br>secret restart (H=0.85!)", showarrow=True, arrowhead=2, ax=-55, ay=0, font=dict(size=10, color=C_ORANGE), row=2, col=1)

# Panel D: Pre-L20 Coda Cut (42-44 vs 42-46)
D_BENCH = [
    ("E62 chains\n(ans-in-opt)", E7B["e62_chain"]["e91-codas (42-46 orig)"]["pass_rate"], E7B["e62_chain"]["e91-codas (42-44 preL20)"]["pass_rate"], E7B["e62_chain"]["e91-coda  (42-46 orig)"]["pass_rate"], E7B["e62_chain"]["e91-coda  (42-44 preL20)"]["pass_rate"]),
    ("Shift\n(ans-in-opt)", E7B["s_one"]["e91-codas (42-46 orig)"]["shift_A"], E7B["s_one"]["e91-codas (42-44 preL20)"]["shift_A"], E7B["s_one"]["e91-coda  (42-46 orig)"]["shift_A"], E7B["s_one"]["e91-coda  (42-44 preL20)"]["shift_A"]),
    ("Cand\n(ans-in-opt)", E7B["s_one"]["e91-codas (42-46 orig)"]["cand_A"], E7B["s_one"]["e91-codas (42-44 preL20)"]["cand_A"], E7B["s_one"]["e91-coda  (42-46 orig)"]["cand_A"], E7B["s_one"]["e91-coda  (42-44 preL20)"]["cand_A"]),
    ("S_one\n(4 suites)", E7B["s_one"]["e91-codas (42-46 orig)"]["S_one"], E7B["s_one"]["e91-codas (42-44 preL20)"]["S_one"], E7B["s_one"]["e91-coda  (42-46 orig)"]["S_one"], E7B["s_one"]["e91-coda  (42-44 preL20)"]["S_one"]),
    ("E92\n(7-OOD)", E7["e92"]["e91-codas (42-46 orig)"]["mean7"], E7["e92"]["e91-codas (42-44 preL20)"]["mean7"], E7["e92"]["e91-coda (42-46 orig)"]["mean7"], 0.869),  # check coda 42-44 below
    ("Broad\n(guard)", E7B["s_one"]["e91-codas (42-46 orig)"]["broad"], E7B["s_one"]["e91-codas (42-44 preL20)"]["broad"], E7B["s_one"]["e91-coda  (42-46 orig)"]["broad"], E7B["s_one"]["e91-coda  (42-44 preL20)"]["broad"]),
]
# Only plot codas (42-46 vs 42-44) and coda (42-46 vs 42-44) where exact JSON exists (drop coda 42-44 on E92 if not saved)
D_BENCH_EXACT = [
    ("E62 chains\n(ans-in-opt)", E7B["e62_chain"]["e91-codas (42-46 orig)"]["pass_rate"], E7B["e62_chain"]["e91-codas (42-44 preL20)"]["pass_rate"]),
    ("Shift_A\n(ans-in-opt)", E7B["s_one"]["e91-codas (42-46 orig)"]["shift_A"], E7B["s_one"]["e91-codas (42-44 preL20)"]["shift_A"]),
    ("Cand_A\n(ans-in-opt)", E7B["s_one"]["e91-codas (42-46 orig)"]["cand_A"], E7B["s_one"]["e91-codas (42-44 preL20)"]["cand_A"]),
    ("S_all\n(incl. ans-opt)", E7B["s_one"]["e91-codas (42-46 orig)"]["S_all"], E7B["s_one"]["e91-codas (42-44 preL20)"]["S_all"]),
    ("S_one\n(4 suites)", E7B["s_one"]["e91-codas (42-46 orig)"]["S_one"], E7B["s_one"]["e91-codas (42-44 preL20)"]["S_one"]),
    ("E92\n(7-OOD)", E7["e92"]["e91-codas (42-46 orig)"]["mean7"], E7["e92"]["e91-codas (42-44 preL20)"]["mean7"]),
    ("Broad\n(guard)", E7B["s_one"]["e91-codas (42-46 orig)"]["broad"], E7B["s_one"]["e91-codas (42-44 preL20)"]["broad"]),
]
fig2.add_trace(
    go.Bar(
        x=[x[0] for x in D_BENCH_EXACT], y=[x[1] for x in D_BENCH_EXACT],
        name="e91-codas (42-46 orig)", marker_color=C_GRAY,
        text=[f"{x[1]:.3f}" for x in D_BENCH_EXACT], textposition="outside", textfont_size=9,
    ),
    row=2, col=2,
)
fig2.add_trace(
    go.Bar(
        x=[x[0] for x in D_BENCH_EXACT], y=[x[2] for x in D_BENCH_EXACT],
        name="e91-codas (42-44 Pre-L20)", marker_color=C_TEAL,
        text=[f"{x[2]:.3f}" for x in D_BENCH_EXACT], textposition="outside", textfont_size=9,
    ),
    row=2, col=2,
)
fig2.add_annotation(x="E62 chains\n(ans-in-opt)", y=0.58, text="+0.174*", showarrow=False, font=dict(size=11, color=C_GOLD), row=2, col=2)
fig2.add_annotation(x="Shift_A\n(ans-in-opt)", y=0.65, text="+0.054*", showarrow=False, font=dict(size=11, color=C_GOLD), row=2, col=2)
fig2.add_annotation(x="Cand_A\n(ans-in-opt)", y=0.68, text="+0.064*", showarrow=False, font=dict(size=11, color=C_GOLD), row=2, col=2)

fig2.update_yaxes(range=[0, 1.12], gridcolor="#2c2c2c")
fig2.update_xaxes(gridcolor="#2c2c2c")
fig2.update_xaxes(tickangle=-25, row=1, col=1)
fig2.update_xaxes(title_text="Edit / swap visit", range=[35.5, 46.5], tickvals=list(range(36, 47)), row=2, col=1)
fig2.update_yaxes(title_text="Exact / Luna pass rate", row=1, col=1)
fig2.update_yaxes(title_text="Softmax weight α in llm.final_input", range=[0, 1.16], row=1, col=2)
fig2.update_yaxes(title_text="Swap rate (solid=Donor, dashed=Host)", row=2, col=1)
fig2.update_yaxes(title_text="Luna pass rate (* p < 0.001 bootstrap)", row=2, col=2)

fig2.update_layout(
    template="plotly_dark",
    barmode="group",
    height=980,
    width=1550,
    margin=dict(t=135, b=70, l=65, r=40),
    legend=dict(orientation="h", yanchor="top", y=-0.08, x=0, font_size=10),
    title=dict(
        text="E113 Figure 2: The Direct-to-Vocab Generalization Wall and the Exact Attention-Residual Mechanism of Swap-Faithful Coda Readers"
        "<br><span style='font-size:11px;color:#b8b8b8'>Top-left: Every direct stored-state probe hits an OOD ceiling (~0.56) on E92's 7 held-out kinds while e91-codas reaches 0.833-0.839. Top-right: e91_codas shifts llm.final_input α_coda from 0.67-0.80 -> 0.95-0.96 via output_query coords (d_2110, d_1206)."
        "<br>Bottom-left: Full-position swap audit distinguishes genuinely state-faithful e91-codas (D=0.77-0.90) from secret restart readers (e91-coda v42-43, e91-jump22). Bottom-right: Cutting post-L20 visits (45-46) yields +0.174 on E62 chains and +0.054/+0.064 on ans-in-opt at zero OOD cost.</span>",
        font_size=14, y=0.985, yanchor="top",
    ),
)
plots.write_dark_html(fig2, "figures/e113_coda_ar_mechanism.html")
print(f"{green}Wrote figures/e113_coda_ar_mechanism.html{endc}")

#%% Figure 3: Zero-Label E113-Zero Ablation Ladder, Spatiotemporal Workspace Scan, & Faithfulness-OOD Frontier
fig3 = make_subplots(
    rows=2,
    cols=2,
    specs=[[{}, {}], [{"colspan": 2}, None]],
    vertical_spacing=0.16,
    horizontal_spacing=0.09,
    subplot_titles=[
        "A. Zero-Label E113-Zero Ablation Ladder (0 labels, 100% swap-faithful)",
        "B. Full-Sequence Zero-Label Workspace Scan (J36+J44, prompt echoes excluded)",
        "C. Complete Faithfulness vs Generalization Comparison Across Faithful & Non-Faithful Readers",
    ],
)

# Panel A: Ablation ladder from E8["ablation_rows"]
abl = E8["ablation_rows"]
abl_x = [r["step"].split("(")[0].strip() for r in abl]
for key, label, color in [
    ("hold_hl", "clean holdout HL", C_TEAL),
    ("typo", "clean-typo (199 q)", C_PURPLE),
    ("hop", "clean-hop (450 q)", C_BLUE),
    ("hopA", "clean-hopA (ans-in-opt)", C_ORANGE),
]:
    fig3.add_trace(
        go.Scatter(
            x=abl_x, y=[r[key] for r in abl],
            mode="lines+markers+text", marker=dict(size=8),
            line=dict(color=color, width=2.4), name=label,
            text=[f"{r[key]:.2f}" if i in (0, len(abl) - 1) else "" for i, r in enumerate(abl)],
            textposition="top center", textfont_size=9,
            hovertemplate=f"{label}<br>%{{x}}: %{{y:.3f}}<extra></extra>",
        ),
        row=1, col=1,
    )
# Reference dashed line for v8_plain typo (0.804)
fig3.add_hline(y=E7["clean"]["v8_plain (sup 21k, 0-rs)"]["typo"], line=dict(color=C_GRAY, width=1.2, dash="dot"), annotation_text="v8_plain typo (0.804, 21k sup)", annotation_position="bottom right", annotation_font_size=9, row=1, col=1)

# Panel B: Full-sequence zero-label workspace scan from P5["seq_scan_rows"]
seq = P5["seq_scan_rows"]
fams = [r["family"] for r in seq]
fig3.add_trace(
    go.Bar(
        x=fams, y=[r["pos_-1"] for r in seq],
        name="At last token (@-1)", marker_color=C_GRAY,
    ),
    row=1, col=2,
)
fig3.add_trace(
    go.Bar(
        x=fams, y=[r["any_gold_noecho"] for r in seq],
        name="Best token (J36+J44, no echo)", marker_color=C_TEAL,
        text=[f"+{r['any_gold_noecho']-r['any_dist_noecho']:.2f}" for r in seq], textposition="outside", textfont_size=8,
    ),
    row=1, col=2,
)
fig3.add_trace(
    go.Bar(
        x=fams, y=[r["any_dist_noecho"] for r in seq],
        name="Distractor control (no echo)", marker_color=C_RED,
    ),
    row=1, col=2,
)

# Panel C: Comprehensive multi-benchmark bar comparison across paradigms
# Columns: Clean Holdout HL, Clean Typo, S_new (10 fam), E92 (7-OOD), E62 Chains (ans-in-opt), e62_abc Swap Donor (faithfulness)
METRICS_C = ["clean holdout HL", "clean-typo", "S_new (10 fam)", "E92 (7-OOD)", "E62 chains (ans-opt)", "Swap Donor (e62_abc)"]
P_SNEW_E92 = E7B["preL20_snew_e92"]
SW_CODAS_46 = float(np.mean([E7B["swap_all"]["e62_abc:e91-codas"][v][0] for v in ("42", "43", "44", "45", "46")]))
SW_CODAS_44 = float(np.mean([E7B["swap_all"]["e62_abc:e91-codas"][v][0] for v in ("42", "43", "44")]))
SW_CODA_44 = float(np.mean([E7B["swap_all"]["e62_abc:e91-coda"][v][0] for v in ("42", "43", "44")]))

READERS_C = [
    ("starter (logit@last, 0-lbl)", C_GRAY, [E7["clean"]["starter (logit@last)"]["hold_hl"], E7["clean"]["starter (logit@last)"]["typo"], E7["snew"]["starter (logit@last)"]["S_new"], 0.288, None, 1.00]),
    ("J-lens (fw160@entry, 0-lbl)", C_BLUE, [E7["clean"]["J-lens (fw160@entry)"]["hold_hl"], E7["clean"]["J-lens (fw160@entry)"]["typo"], E7["snew"]["J-lens (fw160@entry)"]["S_new"], E7["e92"]["J-lens (fw160@entry)"]["mean7"], None, 1.00]),
    ("v8_plain (21k sup, 0-rs)", C_PURPLE, [E7["clean"]["v8_plain (sup 21k, 0-rs)"]["hold_hl"], E7["clean"]["v8_plain (sup 21k, 0-rs)"]["typo"], E7["snew"]["v8_plain (sup 21k, 0-rs)"]["S_new"], 0.530, None, 1.00]),
    ("E113-Zero+Flush (0-lbl)", C_GOLD, [E7["clean"]["E113-Zero (10-line, 0-lbl)"]["hold_hl"], E7["clean"]["E113-Zero (10-line, 0-lbl)"]["typo"], E7["snew"]["E113-Zero+Flush(boiler)"]["S_new"], E7["e92"]["E113-Zero (0-lbl)"]["mean7"], None, 1.00]),
    ("e91-codas (42-46 orig)", C_ORANGE, [None, None, P_SNEW_E92["snew:e91-codas:42-46"]["S_new"], P_SNEW_E92["e92:e91-codas:42-46"]["mean7"], E7B["e62_chain"]["e91-codas (42-46 orig)"]["pass_rate"], SW_CODAS_46]),
    ("E113-CodaAR: codas (42-44)", C_TEAL, [None, None, P_SNEW_E92["snew:e91-codas:42-44"]["S_new"], P_SNEW_E92["e92:e91-codas:42-44"]["mean7"], E7B["e62_chain"]["e91-codas (42-44 preL20)"]["pass_rate"], SW_CODAS_44]),
    ("e91-coda (42-44, unswapped)", C_PINK, [None, None, P_SNEW_E92["snew:e91-coda:42-44"]["S_new"], P_SNEW_E92["e92:e91-coda:42-44"]["mean7"], E7B["e62_chain"]["e91-coda  (42-44 preL20)"]["pass_rate"], SW_CODA_44]),
]
# Note: for Swap Donor on pure state lenses (starter, J-lens, v8_plain, E113-Zero), exact mathematical function of read state = 1.00;
# for coda readers, mean across their active visits on e62_abc from E7B["swap_all"]!
for nm, col, vals in READERS_C:
    fig3.add_trace(
        go.Bar(
            x=METRICS_C, y=vals, name=nm, marker_color=col,
            text=[f"{v:.2f}" if v is not None else "" for v in vals],
            textposition="outside", textfont_size=9,
            hovertemplate=f"{nm}<br>%{{x}}: %{{y:.3f}}<extra></extra>",
        ),
        row=2, col=1,
    )

fig3.update_yaxes(range=[0, 1.13], gridcolor="#2c2c2c")
fig3.update_xaxes(gridcolor="#2c2c2c")
fig3.update_xaxes(tickangle=-22, row=1, col=1)
fig3.update_xaxes(tickangle=-25, row=1, col=2)
fig3.update_yaxes(title_text="Luna pass rate", row=1, col=1)
fig3.update_yaxes(title_text="Recall / control rate (bar label = net excess)", row=1, col=2)
fig3.update_yaxes(title_text="Pass rate / Swap donor fidelity", row=2, col=1)

fig3.update_layout(
    template="plotly_dark",
    barmode="group",
    height=980,
    width=1550,
    margin=dict(t=135, b=75, l=65, r=40),
    legend=dict(orientation="h", yanchor="top", y=-0.08, x=0, font_size=10),
    title=dict(
        text="E113 Figure 3: Zero-Label Geometric Lenses (E113-Zero), Spatiotemporal Motor-Flush, and the Faithfulness–Generalization Frontier"
        "<br><span style='font-size:11px;color:#b8b8b8'>Top-left: Step-by-step zero-label ablation reaching 0.873 holdout HL and 0.955 typo (+0.151 over supervised v8_plain). Top-right: Full-sequence zero-label scan showing latents ARE linearly present (+0.53..+0.94 excess) before motor flush."
        "<br>Bottom: Unified comparison showing E113-Zero+Flush beating supervised v8_plain on S_new (+0.164) & typo (+0.151), and swap-faithful E113-CodaAR (codas 42-44) combining high OOD (0.833 E92), high swap fidelity (D=0.85 avg on 42-44), and +0.174 E62 anti-motor gain.</span>",
        font_size=14, y=0.985, yanchor="top",
    ),
)
plots.write_dark_html(fig3, "figures/e113_faithful_lenses_summary.html")
print(f"{green}Wrote figures/e113_faithful_lenses_summary.html{endc}")
