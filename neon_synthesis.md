# Neon Synthesis: Mechanistic Anatomy of Inkling 2 Mini, Swap-Faithful Lensing, and Next-Generation Research Playbook

> **Document Purpose & Audience**: This is a self-contained scientific report and execution handoff for downstream researchers and autonomous agents working on [LoopLens](file:///home/ek/wgmn/looplens/CLAUDE.md) (`thinkingmachines/Inkling-2-Mini`). It combines the complete, verified results of **E113** (strictly local, $0, RTX 4070 Ti + cached activations/weights + `LocalLunaJudge`), a unified mechanistic model of Inkling 2 Mini, concrete audit-safe alternate submission blueprints, and a prioritized, falsifiable experimental roadmap designed to be executed directly on local GPUs, Vast boxes, or NDIF.

---

## 0. Executive Summary & Paradigm Shift

The leaderboard frontier of the Looped Lens Challenge (`v11m`, `e110k`, `e112j`: `0.985–0.9875` on Phase 1 public splits) is dominated by **restart readers** (rank-16 edits injected at visits `v26–41` that run the remaining looped layers forward). Prior causal audits (`E59`, `E107`, `E111`) proved that restart readers are **not state readers**: they score only `0.00–0.11` donor fidelity on full-position swaps and already read at `0.38–0.95` inside E59's absent-answer bands (flat from Prelude exit `v6`, before any looping occurs). They re-compute the hidden step from the prompt.

**E113 reverses the lens and asks what Inkling 2 Mini is actually doing mechanistically — and what genuinely faithful, audit-safe lenses follow from that architecture.** Three core discoveries emerge:

1. **Inkling 2 Mini is a 4-Block Attention-Residual Computer with a Non-Stationary Two-Regime Loop and a Surgical 2-Sublayer Coda Pipeline** ([Figure 1](file:///home/ek/wgmn/looplens/figures/e113_architecture_dynamics.html)):
   - **Block 1 (Prelude, L0–5, `s=6`, `230D`)**: Orthographic/surface workspace (`m36 @ v6` reads typos at `0.94` with 0 labels).
   - **Block 2 (Core A, L6–11, `s=12/24/36`, `285–388D`)**: Quasi-stationary ($\cos(T_{1\to 2}, T_{2\to 3}) = 0.8124$), **highest-rank (~10× Coda exit) semantic workspace**. Holds bridges, typos, and context latents; **zero arithmetic (`0.000`)**. Survives untouched inside `completed_blocks` across Block 3.
   - **Block 3 (Core B, L12–17, `s=18/30/42`)**: Non-stationary **two-regime phase transition**. On Passes 1–2 (`s=18, 30`), `83.5–87.3%` of energy is the fixed mean and `73.6–80.4%` sits in top-5 coords dominated by a **3-coord recurrent loop tag (`d_2027 = +32.63/+30.08`, `d_378 = +18.84/+16.93`, `d_2230 = -19.37/-19.71`)** — explaining why raw `logit_lens` fails on leaving `17/29` (`llm.norm.weight[2230] = +3.391` blasts it by `-66.8`) while `J_v` puts `<0.04%` weight on `d_2027`. On Pass 3 (`s=42`), all 3 tags simultaneously flip (`d_2027 → -6.21`, `d_378 → +2.33`, `d_2230 → +2.60`; mean% drops `83.5% → 36.9%`), singular values expand 2.5×, rank compresses `232D → 94.4D`, and arithmetic/symbolic state emerges while bridges/typos vanish (`0.004`).
   - **Block 4 (Coda, L18–23, `s=43–48`, `197D → 34.2D`)**: Nearly orthogonal to Block 3 ($\cos = +0.0709$). Executes a surgical sublayer pipeline: **`L18 attn`** pulls entities (`0.826`) and bridges (`0.502`) from frozen `b2_p3`; **`L19 MoE` (`write L19 = s44-s43`)** is the **Step-1 execution layer** (`clean-proc: 0.210 → 0.965`, `arith2: 0.017 → 0.749`, 7.4:1 gold/ans `0.706 / 0.095`); **`L20 MoE` (`write L20 = s45-s44`)** is the **Step-2 / motor-overwrite layer** (`write L20` flips to final answer: `hopA 0.145/0.655`, `a2A 0.192/0.555`); `L21–L23` collapses rank to `34.2D`, stamps 4 coda tags (`d_940, d_479, d_2012, d_569`), and flushes chat workspaces into boilerplate openers.

2. **The Direct-to-Vocab Generalization Wall & Exact Mechanism of Swap-Faithful Coda Readers (`d_2110`, `d_1206` Attention-Residual Hijack)** ([Figure 2](file:///home/ek/wgmn/looplens/figures/e113_coda_ar_mechanism.html)):
   - On E92's 22 kinds (`15 train → 7 held-out OOD`, `1,897 q`), **every direct stored-state probe** (1-block linear, J-base, SwiGLU, Multi-Block `[36,42,44]` & `[0,6,36,42,44]` linear & SwiGLU, `@v44` or `@v45`) hits a hard **`0.46–0.56` OOD wall** despite `0.77–0.80` in-kind `val`.
   - Swap-trained **`e91-codas`** breaks this wall (**`0.839` OOD; `42–44: 0.833`**) while maintaining **higher swap donor fidelity than the unedited model itself** (`e62_abc`: `v42–44 D = 0.77, 0.89, 0.90 / H = 0.19, 0.08, 0.11` vs unedited model `D = 0.36–0.58`). Meanwhile unswapped `e91-coda` at `v42–43` is exposed as a **secret restart reader** (`D = 0.07–0.33 / H = 0.62–0.85`).
   - **How `e91-codas` actually works**: At `v43–46`, it is **74–82% one fixed vector** (`pair_cos = 0.82–0.92`, `eff_rank = 2.5–4.3`) that **hurts** if applied linearly (`J44 @ (h44 + e)`: E92 drops `0.373 → 0.274`). Its #1 and #2 largest-energy coordinates are literally **`d_2110` and `d_1206`** — the #1 (`+4.20`) and #2 (`+3.78`) coordinates of `llm.final_input.query` (`weights/output_query.safetensors`, `cos(e_mean, output_query) = +0.250` vs `0.00` for restart readers). Exact evaluation proves it drives `llm.final_input`'s Attention-Residual softmax weight **$\alpha_{\text{coda}}$ from `0.667–0.799 → 0.945–0.963`** ($\alpha_{\text{b3}}: 0.223 \to 0.029$, $\Delta\text{logit} = +1.92\text{ to }+2.49$, top-5 coords = `39–49%` of shift), paired with a `bare-word vs punctuation` push (`cos = +0.08–0.12`), switching the Coda MoE layers from continuation into a **universal concept-to-token decoder**.
   - **Immediate mechanistic win**: Cutting post-L20 visits (`e91-codas 42–44` vs `42–46`) lifts **E62 same-type chains (ans-in-opt) by `+0.174 [+0.132, +0.216]`** (`0.330 → 0.504`), **`shift_A` by `+0.054`**, and **`cand_A` by `+0.064`** at zero E92 OOD (`0.833 vs 0.839`) or `broad` (`0.966`) cost.

3. **Zero-Label Geometric Lenses (`E113-Zero`) & Spatiotemporal Motor-Flush Principle** ([Figure 3](file:///home/ek/wgmn/looplens/figures/e113_faithful_lenses_summary.html)):
   - Four zero-label primitives derived from the architecture — **Wang Pullback-OMP `@s36`**, **Single-Visit Multi-Block `AR-J @v44`**, **Motor Orthogonalization `orth(c44, c47)`**, and **Cross-Pass Innovation `b2(36-24)`** — yield **`E113-Zero`**: `0.873` clean holdout HL (`+0.209` over starter, `+0.027` over J-lens), **`0.955` clean-typo** (`+0.151 [+0.101, +0.201]` over 21k-supervised `v8_plain`!), `0.020` prelude (`v=3`) null control, and **`0.634` `model_bridge` plurality win on `e66_wrongbridge` at `desc_end`** (`0.061` answer, vs `J-lens @last: 0.207 / 0.732`).
   - Full-sequence zero-label scans (`J36+J44`, prompt echoes excluded) prove chat/context latents ARE linearly present (`+0.53` to `+0.94` net excess over distractors across 10/13 families) before the Coda flushes `<|content_text|>` to a conversational opener (`"Sure"`, `"Here"`). Zero-label `boiler_47` detects the flush at **0.9760 AUROC** (LOFO `ans_TNR = 0.974`, `req_TPR = 0.903`; pure 0-wordlist corpus `fw_bg`: `TNR = 0.970`, `TPR = 0.773`; single coord `d2027_42`: `0.8817`). `E113-Zero+Flush` reaches **`S_new = 0.574`** — beating 21k-supervised `v8_plain` (`0.375`) by **`+0.164 [+0.138, +0.190]`** micro (`+0.199` macro) with **zero task labels**!

### Top 5 Next-Generation Breakthroughs Ready for Agents to Execute (Preview of Section 6)

1. **`ZeroCodaAR` (Exp A1, ~$1 box)**: Test injecting a **0-training 2-vector direction** ($\beta_1 \hat{q}_{\text{out}} + \beta_2 \hat{u}_{\text{word-punct}}$) at `v43–44` + clamping `llm.final_input` $\alpha_{\text{coda}} \to 1$. *Prediction*: reproduces 60–75% of `e91-codas`'s E92 OOD jump (`0.37 → 0.65–0.72`) with **zero task training**!
2. **Surgical `Skip-L20` / `L20-MLP-Zero` (Exp A2, ~$1 box)**: Run `e91-codas (v42–44)` while zeroing `layers[20].mlp.output` (excising the motor-overwrite layer while keeping `L19 MoE` and `L21–23`!). *Prediction*: E62 chains jumps `0.504 → 0.72–0.85+` **without retraining**!
3. **Isolated 1-Token Coda Lens (`IsoCoda`, Exp B1, local/box)**: Extract ONLY `(hs[:, -1:], bs[:, -1:])` (`seq_len = 1`) at `v43/44` (or `b2_p3` `v36`) and run `L18–23` in **complete causal isolation from prompt tokens**. **Mathematically guarantees `D = 1.000, H = 0.000` on ALL full-position swaps and `0.00–0.03` inside E111 absent bands** while keeping the Coda MoE's universal vocab decoder!
4. **Anti-Motor Multi-Block `CodaAR-v2` (Exp B2, ~$3 box)**: Retrain swap-faithful `codas` strictly at `v42–44` reading `(hs, b2_p3)`, with `swap = 0.7–1.0` and an explicit negative margin against the unedited model's L20 final answer. *Target*: `E92 >= 0.84`, `E62 chains >= 0.75`, `D >= 0.85` swap fidelity.
5. **Early Loop-Tag Flip Causal Surgery (Exp A4, ~$1 box)**: Manually flip `(d_2027, d_378, d_2230)` from `(+30, +17, -20)` to `(-6, +2, +3)` at Pass 2 (`v30`) or Pass 1 (`v18`) to test if the 3-coord tag is a **causal loop-termination switch** that forces early readout of Pass-2 intermediates!

---

## 1. Pre-Registered Hypothesis Ledger (Prior → Observed → Posterior)

Downstream agents should review **both confirmed and falsified hypotheses** below to avoid re-testing dead ends.

| ID | Hypothesis | Prior | Key Quantitative Observation (Verified JSONs in `runs/e113/`) | Verdict / Posterior |
|---|---|---:|---|---|
| **H1** | Erasing the 3-coord loop tag (`d_2027, d_378, d_2230`) unlocks leaving visits `17/29` for hidden intermediates | 0.55 | Top-15 erasure, FineWeb centering, and Mahalanobis whitening leave `hop`/`a2eq` at `0.000–0.020` at `v18/30`; lifts surface `typo` (`v18 logit: 0.121 → 0.256`, `v36 nxgorh: 0.613 → 0.658`). | **Falsified for intermediates (0.05)**; confirmed for surface typos. |
| **H2** | Pullback-atom cosine / Mahalanobis whitening (Wang et al.) beats raw J-lens across coda visits `44–46` | 0.60 | At coda `44–46`, cosine/Mahalanobis hurts `proc` and `a2eq`; **at Core B2 (`s36`), input-space Wang Pullback-OMP lifts `hop` `0.404 → 0.484` (`+0.080`), `hopA` `0.352/0.296 → 0.401/0.301`, `typo` `0.613 → 0.653`.** | **Falsified at coda (0.10)**; **confirmed at Core B2 (`s36`, 0.90)**. |
| **H3a** | Multi-block `[bs, hs]` direct probes close the E92 `0.52 → 0.84` OOD gap | 0.65 | Adding `[0,6,36,42]` to `coda44` lifts FineWeb final-state $R^2$ `0.539 → 0.669` (`+0.130`) and zero-label `AR-J(v44)` lifts `typo +0.151` & `hopA` margin `+0.098`. **On E92 7-OOD (1,897 q), all 14 direct 1-block & multi-block linear/SwiGLU probes plateau at `0.46–0.56` OOD despite `0.77–0.80` in-kind `val`.** | **Falsified for supervised OOD (0.05)** — proves the **Direct-to-Vocab Generalization Wall**; confirmed for zero-label `AR-J`. |
| **H3b** | `e91_codas` works by writing a vocab-aligned state or linearly cancelling final-answer directions | 0.50 | Linearized `J44 @ (h44 + e_codas)` **hurts** E92 (`0.373 → 0.274`). Instead, `e91_codas` is 74–82% one fixed vector whose #1/#2 coords are **`d_2110` & `d_1206`** — the #1/#2 coords of `llm.final_input.query` (`cos = +0.250` vs `0.00` for `rsg`), driving `α_coda: 0.67–0.80 → 0.95–0.96` (`top-5 = 39–49%` of shift). | **Falsified (linear model)** → **Replaced by Attention-Residual Coda-Mode Hijack (0.95)**. |
| **H4** | A single surgical coda sublayer separates Step 1 from Step 2 (motor overwrite), so cutting post-L20 visits boosts ans-in-opt at zero OOD cost | 0.60 | `L19 MoE` executes Step 1 (`proc 0.965`, `a2A 0.706/0.095`); `L20 MoE` executes Step 2 (`write L20: hopA 0.145/0.655`, `a2A 0.192/0.555`). Cutting `e91-codas` to `42–44` yields **`+0.174 [+0.132,+0.216]`** on E62 chains, **`+0.054`** on `shift_A`, **`+0.064`** on `cand_A`, while holding E92 (`0.833 vs 0.839`) & `broad` (`0.966`) flat. | **Strongly confirmed (0.95)**. |
| **H5** | Chat/latent prompts appear unreadable at `<|content_text|>` due to a motor flush to boilerplate openers; reading before the flush rescues them with 0 labels | 0.65 | Full-sequence zero-label scan (`J36+J44`, prompt echoes excluded) finds `+0.53` to `+0.94` net excess over distractors across 10/13 families. Zero-label `boiler_47` hits **0.9760 AUROC** (LOFO `TNR=0.974`, `TPR=0.903`; pure corpus `fw_bg`: `TNR=0.970`, `TPR=0.773`). `E113-Zero+Flush` beats `v8_plain` on `S_new` by **`+0.164 [+0.138,+0.190]`**. | **Strongly confirmed (0.92)**; **caveat**: broad `boiler>0.5` misfires on `The`/`A`/`It` (`g-art`, `E92`), fixed by strict opener mask (`Sure/Here/... > 0.9`). |

---

## 2. Pillar 1: Unified Mechanistic Model of Inkling 2 Mini

Inkling 2 Mini (`hidden_size = 2304`, `24` physical layers -> `48` execution visits, `hybrid_sliding` + `conv_kernel_size = 4` `post_attention_convolution` & `post_mlp_convolution` on every layer, `hybrid` full attention at block ends L5/L11/L17/L23, Block Attention Residuals across 4 blocks) is NOT a smooth iterative residual refinement loop. It is a **4-stage functional pipeline** with sharp architectural phase boundaries:

```mermaid
flowchart LR
    EMB["Embedding (s=0, 44D)"] --> B1["Block 1: Prelude (L0-5, s=6, 230D)<br/>Orthographic & Surface Workspace<br/>m36@v6 reads typo: 0.94"]
    B1 --> B2["Block 2: Core A (L6-11, s=12/24/36)<br/>Quasi-Stationary 285-388D Workspace<br/>cos(T12,T23)=0.812 | Bridges, Typos, Latents<br/>0.000 Arithmetic | Survives in completed_blocks"]
    B2 --> B3A["Block 3 Passes 1-2 (L12-17, s=18/30)<br/>Recurrent Routing Regime (232-245D)<br/>84-87% fixed mean | Tag: d_2027=+32.6, d_378, d_2230<br/>Blasts logit_lens (-66.8) | J_v weight <0.04%"]
    B3A -->|"Loop Passes 1 -> 2 -> 3"| B2
    B2 -->|"Pass 3 Exit"| B3B["Block 3 Pass 3 (L12-17, s=42)<br/>Readout-Compression Phase Transition (94D)<br/>Tags flip (d_2027 -> -6.2), s100 expands 2.5x<br/>Symbolic/Arith Pre-Compute | Bridges = 0.004"]
    B2 -.->|"Attention-Residual Bypass<br/>(completed_blocks)"| L18["Coda L18 Attn -> MoE (s=43)<br/>Pulls Entities (0.83), Bridges (0.50), Typos (0.51)"]
    B3B -->|"Nearly Orthogonal (cos=0.071)"| L18
    L18 --> L19["Coda L19 MoE (write L19 = s44-s43)<br/>STEP-1 EXECUTION LAYER<br/>proc: 0.21->0.965 | a2A: 0.706 gold / 0.095 ans"]
    L19 --> L20["Coda L20 MoE (write L20 = s45-s44)<br/>STEP-2 / MOTOR-OVERWRITE LAYER<br/>hopA: 0.145/0.655 | a2A: 0.192/0.555"]
    L20 --> L21["Coda L21-23 (s46-48, 148D -> 34.2D)<br/>Rank Collapse + Coda Tags (d_940, d_479, d_2012, d_569)<br/>Chat Opener Flush ('Sure', 'Here'...)"]
    L21 --> MIX["llm.final_input Attention-Residual Mixer<br/>Unedited: alpha_coda=0.67-0.80, alpha_b3=0.14-0.22<br/>e91_codas hijack: alpha_coda=0.95-0.96 via d_2110, d_1206"]
```

### 2.1 49-Source FineWeb Geometry & Non-Stationary Two-Regime Loop (Probe 1)

Measured over **65,536 FineWeb token positions** (4 shards of `acts/fwcache`, held-out operators evaluated on shard 19; [probe1_geometry.json](file:///home/ek/wgmn/looplens/runs/e113/probe1_geometry.json)):

| Source (`fwcache`) | Block / Role | Eff. Rank (centered) | Mean Energy % | Top-5 Coords % | `d_2027` Mean | Top-1 Coord (%) | `J_v` `d_2027` Input Weight |
|---|---|---:|---:|---:|---:|---|---:|
| `s=0` | Embedding | 44.2 D | 24.7% | 28.5% | `-2.85` | `d_378` (13.1%) | — |
| `s=6` | Block 1 Prelude exit | 229.9 D | 54.4% | 49.1% | `-6.08` | `d_1943` (27.8%) | 0.001% |
| `s=12` | Core B2 pass 1 | 384.8 D | 55.0% | 49.9% | `+22.46` | `d_2027` (22.2%) | 0.000% |
| `s=18` | Core B3 pass 1 | 244.7 D | **87.3%** | **80.4%** | **`+32.63`** | `d_2027` (46.3%) | 0.001% |
| `s=24` | Core B2 pass 2 | **388.3 D** | 58.5% | 52.4% | `+25.89` | `d_2027` (29.4%) | 0.000% |
| `s=30` | Core B3 pass 2 | 232.3 D | **83.5%** | **73.6%** | **`+30.08`** | `d_2027` (39.4%) | 0.001% |
| `s=36` | Core B2 pass 3 | 284.9 D | 55.9% | 48.0% | `+23.64` | `d_2027` (24.6%) | 0.000% |
| `s=42` | Core B3 pass 3 (**phase shift**) | **94.4 D** | **36.9%** | **15.1%** | **`-6.21`** | `d_924` (6.6%) | 0.006% |
| `s=43` | Coda L18 out | 182.2 D | 50.5% | 40.5% | `+11.34` | `d_2012` (10.0%) | 0.026% |
| `s=44` | Coda L19 out | 196.7 D | 56.0% | 40.5% | `+12.52` | `d_2012` (9.0%) | 0.028% |
| `s=45` | Coda L20 out | 181.6 D | 58.3% | 37.9% | `+11.87` | `d_940` (8.8%) | 0.030% |
| `s=46` | Coda L21 out | 148.4 D | 53.5% | 32.8% | `+8.67` | `d_940` (9.3%) | 0.031% |
| `s=47` | Coda L22 out | 91.1 D | 55.7% | 36.9% | `+2.55` | `d_940` (10.2%) | 0.035% |
| `s=48` | Coda L23 out | **34.2 D** | 59.0% | 35.4% | `+4.55` | `d_940` (9.4%) | — |

**Key structural invariants**:
* **Quasi-Stationary B2 vs Non-Stationary Two-Regime B3**: Held-out shard-19 ridge operators give $\cos(T_{1\to 2}^{\text{B2}}, T_{2\to 3}^{\text{B2}}) = 0.8124$ (`cos_no15(b2_p1,b2_p2)=0.7078`, `cos_no15(b2_p2,b2_p3)=0.6973`) vs $\cos(T_{1\to 2}^{\text{B3}}, T_{2\to 3}^{\text{B3}}) = 0.6781$, where raw B3 state cosine drops from `0.9317` (`p1→p2`) to **`0.1774`** (`p2→p3`; `0.4296` after erasing top-15 coords). Between `s=30` and `s=42`, all 3 loop tags flip simultaneously (`d_2027: +30.08 → -6.21`, `d_378: +16.93 → +2.33`, `d_2230: -19.71 → +2.60`) while B3 operator singular values expand 2.5× (`s100: 1.35 → 2.48`).
* **Why `logit_lens` breaks at leaving 17/29 (`E24`)**: `llm.norm.weight[2230] = +3.391`, turning `d_2230 = -19.71` into a `-66.8` coordinate blast inside `lm_head(norm(h))`; `J_v` completely filters out the tag (`<0.04%` input weight).
* **Block-3↔Coda Orthogonality**: $\cos(\text{b3\_p3}, \text{coda48}) = +0.0709$ (`+0.1598` without top-15 tags). Predicting the final FineWeb state from `coda44` alone gives $R^2 = 0.5390$, rising to **`0.6689` (`+0.130`)** when concatenating frozen blocks `[0, 6, 36, 42, 44]` (`coda45: 0.6462 → 0.7290`).

### 2.2 Surgical Single-Layer Coda Pipeline (Probe 4A)

Exact sublayer activations (`attn_in`, `moe_in`, layer outputs, and individual layer writes `s_k - s_{k-1}`) evaluated with zero-label `lm_head(norm(·))` on `data/clean.jsonl` (1,318 q) and `arith2-eq` (402 q), including answer-in-options (`hopA` 449 q, `a2A` 402 q; [probe4_blocks_ceiling.json](file:///home/ek/wgmn/looplens/runs/e113/probe4_blocks_ceiling.json)):

| Site | `clean-ent` | `clean-proc` | `clean-hop` | `hopA` (gold / ans) | `clean-typo` | `arith2-eq` | `a2A` (gold / ans) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `b2_p3 (s36)` logit | 0.000 | 0.007 | 0.331 | 0.258 / 0.336 | 0.492 | 0.000 | 0.000 / 0.002 |
| `b3_p3 (s42)` logit | 0.019 | 0.035 | **0.004** | 0.004 / 0.020 | **0.005** | 0.000 | 0.000 / 0.002 |
| `L18 attn_in (s91)` | 0.019 | 0.028 | 0.207 | 0.160 / 0.247 | 0.176 | 0.005 | 0.005 / 0.002 |
| `L18 moe_in (s139)` | **0.826** | 0.091 | **0.502** | **0.394 / 0.334** | 0.266 | 0.005 | 0.005 / 0.002 |
| `coda_L18_out (s43)` | 0.883 | 0.105 | 0.562 | 0.365 / 0.445 | **0.508** | 0.075 | 0.072 / 0.017 |
| `L19 moe_in (s140)` | 0.879 | 0.210 | 0.624 | **0.450 / 0.412** | 0.342 | 0.017 | 0.017 / 0.005 |
| `coda_L19_out (s44)` | 0.913 | **0.965** | 0.678 | 0.441 / 0.481 | 0.322 | **0.749** | **0.706 / 0.095** |
| **`write L19 (s44-s43)`** | 0.917 | 0.937 | 0.593 | 0.445 / 0.457 | 0.206 | **0.744** | **0.699 / 0.100** |
| **`J44 @ write L19`** | 0.921 | 0.930 | 0.607 | **0.472 / 0.430** | 0.261 | **0.729** | **0.692 / 0.090** |
| **`write L20 (s45-s44)`** | 0.777 | 0.972 | 0.273 | **0.145 / 0.655** | 0.211 | 0.321 | **0.192 / 0.555** |
| `coda_L22_out (s47)` | 0.962 | 1.000 | 0.362 | 0.171 / 0.679 | 0.020 | 0.659 | 0.443 / 0.458 |
| `coda_L23_out (s48)` | 0.940 | 1.000 | 0.289 | 0.145 / 0.619 | 0.005 | 0.657 | 0.430 / 0.475 |

**Why this resolves E59's biggest puzzle**: Bridges and typos disappear completely in `b3_p3 (s42)` (`0.004–0.005`) because they **bypass Block 3 inside frozen `completed_blocks` (`b2_p3`)** until `L18 attn` pulls them into the Coda (`0.207 → 0.502`). That is why E59's `hs`-only swap at `v42` gave `0.00` on bridges vs `0.36–0.47` for `(hs, bs)` swap, whereas arithmetic (computed inside Block 3 Pass 3) showed `hs`/`bs` parity (`0.43`).

---

## 3. Pillar 2: The Direct-to-Vocab Generalization Wall & Exact Mechanism of Swap-Faithful `e91_codas`

### 3.1 The Direct-to-Vocab Generalization Wall on E92 (Probe 4C-Fixed)

14 regularized direct stored-state probes trained on E92's 15 training kinds (`3,591` train, early-stopped strictly on `885` in-kind `val`) and evaluated on the **7 completely held-out OOD kinds (`1,897` test)** ([probe4cd_e92_codas.json](file:///home/ek/wgmn/looplens/runs/e113/probe4cd_e92_codas.json)):

| Probe / Reader | In-Kind `val` (Luna / Exact) | 7-OOD `test` (Luna / Exact) |
|---|---:|---:|
| Untrained logit `@v44` | 0.316 / 0.312 | 0.288 / 0.286 |
| Untrained `J44 @v44` | 0.361 / 0.365 | 0.373 / 0.363 |
| 1-blk linear `@v44` (`r64, wd=0.05`) | 0.664 / 0.786 | 0.474 / 0.529 |
| 1-blk `J-base` `@v44` (`r256`) | 0.656 / 0.782 | 0.481 / 0.530 |
| 1-blk SwiGLU `@v44` (`r256, wd=0.1`) | 0.654 / 0.767 | 0.491 / 0.537 |
| Multi-Block `[0,6,36,42,44]` linear (`r64`) | 0.653 / 0.767 | 0.475 / 0.520 |
| Multi-Block `[36,42,44]` SwiGLU (`r128`) | 0.626 / 0.743 | 0.487 / 0.545 |
| 1-blk `J-base` `@v45` (`r256`) | 0.663 / **0.800** | 0.505 / **0.560** |
| **Swap-faithful `e91-codas (42–44)`** | — | **0.833** (Luna) |
| **Swap-faithful `e91-codas (42–46)`** | — | **0.839** (Luna) |

**Conclusion**: Neither non-linearity (SwiGLU) nor multi-block concatenation (`[0, 6, 36, 42, 44]`) breaks `0.56` OOD on E92. A direct decoder trained on 15 kinds cannot learn the general 200k-token concept-to-vocab map because that map already lives non-linearly inside Inkling 2 Mini's Coda MoE layers.

### 3.2 Exact Mechanism of `e91_codas`: Attention-Residual Coda-Mode Hijack (Probes 2, 4D, Exp 8 Control 1)

1. **74–82% a single fixed vector that FAILS linearly**: At `v43–46`, `e91_codas`'s edit vectors across diverse prompts (`hop`, `chat`, `typo`) have pairwise cosine **`0.821–0.915`** (`mean_share = 73.8–82.0%`, `eff_rank = 2.5–4.3`, `‖e‖/‖h‖ = 0.98–1.57`; [probe2_edits.json](file:///home/ek/wgmn/looplens/runs/e113/probe2_edits.json)). Applying `e91_codas` linearly (`J44 @ (h44 + e_codas)`) **drops** E92 7-OOD from `0.373 → 0.274`!
2. **12$\sigma$ alignment with `llm.final_input.query`**: Across `v43–46` (inside the Coda active block — NOT at `v42` which sits before `L18`'s block boundary!), `e91_codas`'s #1 and #2 largest-energy coordinates are literally **`d_2110`** and **`d_1206`** — the #1 (`+4.20`) and #2 (`+3.78`) coordinates of `weights/output_query.safetensors` (`cos(e_mean, output_query) = +0.234 to +0.250`, vs `-0.015 to +0.022` for restart readers `v11m_rsg` and `e102_rsw`).
3. **Exact `llm.final_input` Softmax Hijack** (computed over `clean` 1,318 q; [exp8_controls.json](file:///home/ek/wgmn/looplens/runs/e113/exp8_controls.json)):

| Reader / Visit | $\alpha_{\text{coda}}$ Before | $\alpha_{\text{coda}}$ After | $\alpha_{\text{b3}}$ Before → After | $\Delta$ Logit | Top-5 Coords Share (Coords) |
|---|---:|---:|---:|---:|---|
| `e91_codas v43` | 0.667 | **0.957** | 0.223 → 0.029 | `+2.495` | **39.0%** (`d2110, d1206, d2117, d1734, d264`) |
| `e91_codas v44` | 0.675 | **0.945** | 0.219 → 0.038 | `+2.280` | **46.1%** (`d2110, d1206, d2117, d1734, d264`) |
| `e91_codas v45` | 0.754 | **0.960** | 0.166 → 0.027 | `+2.145` | **44.2%** (`d1206, d2110, d1734, d808, d264`) |
| `e91_codas v46` | 0.799 | **0.963** | 0.136 → 0.025 | `+1.923` | **48.6%** (`d1206, d2110, d2117, d264, d1734`) |

Combined with a `bare-word vs punctuation/space` unembedding axis (`cos = +0.080 to +0.121`), `e91_codas` silences Block 3's continuation bypass in `llm.final_input` and biases the remaining 1–3 Coda MoE layers from syntactic continuation into **universal concept-to-token readout mode**.

### 3.3 Full-Position Swap Faithfulness Audit & Pre-L20 Coda Cut (`42–44` vs `42–46`, Exp 7B)

Exact full-position swap audit ([exp7b_coda_audit.json](file:///home/ek/wgmn/looplens/runs/e113/exp7b_coda_audit.json), Donor `D` / Host `H`):
* **`e91-codas` (swap-trained)**: `e62_abc`: `v42: 0.77/0.19`, **`v43: 0.89/0.08`, `v44: 0.90/0.11`**, `v45: 0.88/0.09`, `v46: 0.84/0.07` (vs unedited `model`: `v42–46 D = 0.36–0.58`). `cand`: `v42–44 D = 0.50–0.61 / H = 0.18–0.26`; `shift`: `v43–44 D = 0.61–0.64 / H = 0.26–0.29`.
* **`e91-coda` (unswapped) is a SECRET RESTART READER at `v42–43`**: `e62_abc` `v42: D=0.07/H=0.85`, `v43: D=0.33/H=0.62` (`‖e‖/‖h‖ = 4.25` at v42); `shift` `v42: D=0.04/H=0.92`, `v43: D=0.13/H=0.83`. `e91-jump22` is likewise restart-like (`D=0.04–0.09 / H=0.74–0.93`).

Cutting post-L20 visits (`42–44` vs `42–46`, paired bootstrap 95% CIs):

| Benchmark | `e91-codas (42–46)` | **`e91-codas (42–44)`** | $\Delta$ `[95% CI]` | `e91-coda (42–46)` → `(42–44)` |
|---|---:|---:|---|---:|
| **E62 Chains (ans-in-opt, 385 q)** | 0.330 | **0.504** | **`+0.174 [+0.132, +0.216]`** | 0.592 → **0.821** (`+0.229`) |
| **Shift ans-in-opt (442 q)** | 0.518 | **0.572** | **`+0.054 [+0.029, +0.079]`** | 0.622 → **0.744** (`+0.122`) |
| **Cand ans-in-opt (420 q)** | 0.538 | **0.602** | **`+0.064 [+0.043, +0.090]`** | 0.569 → **0.652** (`+0.083`) |
| `S_all` (incl. ans-in-opt) | 0.759 | **0.760** | `+0.001` | 0.801 → **0.814** |
| `S_one` (4 suites) | 0.802 | 0.796 | `-0.006` | 0.834 → **0.843** |
| `E92` (7-OOD, 1,897 q) | 0.839 | **0.833** | `-0.006` | 0.876 → **0.878** |
| `S_new` (10 chat families, 1,772 q) | 0.666 | 0.639 | `-0.027` (`g-lang`, `g-held`) | 0.712 → 0.694 |
| `broad` (268 q guard) | 0.966 | **0.966** | `0.000` | 0.966 → 0.966 |

---

## 4. Pillar 3: Zero-Label Geometric Lenses (`E113-Zero`) & Spatiotemporal Motor-Flush Principle

### 4.1 Zero-Label Geometric Primitives (Probe 4B & Probe 5B)
* **Wang Input-Space Pullback-OMP `@s36`** (matching pursuit over pullback atoms $J_{36}^\top u_w$): `hop: 0.404 → 0.484 (+0.080)`, `hopA: 0.352/0.296 → 0.401/0.301`, `typo: 0.613 → 0.653`.
* **Single-Visit Multi-Block `AR-J @v44`** (`norm(J36 b2_p3) + norm(J44 c44)`): flips `hopA` from tie `0.465/0.463` to **`0.494/0.396` (`+0.098` gold lead)** and lifts `typo +0.151` (`0.482 → 0.633`).
* **Activation-Space Motor Orthogonalization `orth(c44, c47)`**: swings `hopA` by **`+0.212`** (`0.508 gold / 0.294 ans`, `wb 0.79/0.22`).
* **Cross-Pass Innovation `b2(36-24)->J36`**: cancels static pass-1/2 surface features (`typo 0.613 → 0.101`) to isolate pass-3 bridges (`hopA 0.294/0.149`, 2:1).
* **Zero-Label Overwrite Detectors**: `cos(b2, c44)` separates multi-step `hop` from 1-step at **0.894 AUROC**; `neg_cos(w19, w20)` (**0.846**), `w20_perp_ratio` (**0.842**), and `kl_44_45` (**0.834**) separate 2-step `arith2` from 1-step.

### 4.2 Spatiotemporal Motor-Flush Principle (Probes 5 & 6, Exp 8 Control 4)
* **Full-sequence zero-label workspace scan** (`J36+J44`, prompt echoes excluded, with distractor control; [probe5_spatiotemporal.json](file:///home/ek/wgmn/looplens/runs/e113/probe5_spatiotemporal.json)): latents ARE linearly present at net excess `+0.794` (`um`), `+0.840` (`umg`), `+0.929` (`g-user`), `+0.804` (`g-topic`), `+0.938` (`g-emo`), `+0.879` (`g-lang`), **`+0.725` (`g-held`, genuinely rehearsed 19–23 tokens past its mention before being dropped!)**, `+0.652` (`cand-assoc`), `+0.532` (`cand-mmh`), `+0.583` (`cand2-rba`). Only planned rhymes (`g-poem +0.281`, `cand2-poem +0.392`) and `cand-chain` (`+0.295`) remain weak.
* **Zero-label flush detectors**: At `<|content_text|>`, `boiler_47` reaches **0.9760 AUROC** (LOFO `ans_TNR = 0.974`, `req_TPR = 0.903`), 100% corpus-derived non-digit `fw_bg` reaches LOFO `ans_TNR = 0.970`, `req_TPR = 0.773`, and single tag coordinate `d2027_42` hits **0.8817 AUROC**. Strictly at 1-position `<|message_model|>`, a Multi-Block `[6, 36, 42, 44, 46]` LOFO probe jumps `ans_TNR` from E86's `0.630` to **`0.882`** at `req_TPR = 1.000`.
* **Critical pitfall fixed**: Broad `boiler > 0.5` misfires on articles (`The/A/It`), hurting `g-art` (`0.98 → 0.72`) and `E92` (`0.83 → 0.60`). Tightening to **strict conversational openers** (`Sure, Here, Certainly, Happy, Absolutely, Of, Yes, Great, Below > 0.9`) fixes `g-art` (`0.98`) and preserves `E92` (`0.81–0.86`) while lifting `um` (`0.53 → 0.71`).

### 4.3 End-to-End Zero-Label Benchmarks (`E113-Zero`, Exp 7A & Exp 8)

All pure zero-label lenses have **100% swap faithfulness (`D = 1.00`)** and `v=3` prelude null = `0.020` ([exp7_faithful_lenses.json](file:///home/ek/wgmn/looplens/runs/e113/exp7_faithful_lenses.json), [exp8_controls.json](file:///home/ek/wgmn/looplens/runs/e113/exp8_controls.json)):

| Method | `clean` devHL | `clean` holdHL | `hop` | `hopA` | `typo` | `S_new` (10 fam) | `WB` plurality win (`mb / tb / ma`, n=82) |
|---|---:|---:|---:|---:|---:|---:|---|
| `starter (logit@last)` | 0.687 | 0.664 | 0.753 | 0.332 | 0.819 | 0.560 | `0.244 / 0.024 / 0.659` |
| `J-lens (fw160@entry)` | 0.893 | 0.846 | 0.744 | 0.421 | 0.829 | 0.393 | `0.207 / 0.024 / 0.732` |
| `v8_plain` (21k sup, 0-rs) | 0.930 | 0.920 | 0.853 | 0.628 | 0.804 | 0.375 | — |
| **`E113-Zero` (0-lbl)** | 0.892 | **0.873** | 0.760 | 0.434 | **0.955** | 0.397 | `0.244 / 0.037 / 0.634` |
| **`E113-Zero-PreL20` (0-lbl)** | 0.857 | 0.797 | 0.722 | **0.499** | **0.965** | — | `0.341 / 0.037 / 0.524` |
| **`E113-Zero+DescEnd` (0-lbl)** | 0.870 | 0.819 | 0.738 | **0.637** | **0.955** | — | **`0.634 / 0.110 / 0.061`** |
| **`E113-Zero+Flush(fw_bg)` (0-lbl)** | — | — | — | — | — | **0.519** | — |
| **`E113-Zero+Flush(boiler)` (0-lbl)** | — | — | — | — | — | **0.574** | — |

Key paired bootstrap 95% CIs:
* `E113-Zero - J-lens` on `typo`: **`+0.126 [+0.080, +0.176]`** (`+0.151 [+0.101, +0.201]` over supervised `v8_plain`!).
* `E113-Zero-PreL20 - J-lens` on `hopA`: **`+0.078 [+0.045, +0.111]`**.
* `E113-Zero+Flush(boiler) - v8_plain` on `S_new`: **`+0.164 [+0.138, +0.190]`** micro (`+0.199` macro); 0-wordlist `fw_bg`: **`+0.117 [+0.092, +0.143]`**.

---

## 5. Concrete Alternate Submission Specs (Already Locally Validated)

If an agent wants to package an **audit-safe, swap-faithful alternate entry right away** (before even running new training jobs), two validated blueprints exist:

### Track 1: `E113-Zero` (Zero-Label, 1 NDIF Forward Pass, 100% Swap-Faithful)
* **10 distinct visits (sorted, compliant with `questions.MAX_LAYERS = 10`)**:
  `v6: m36`, `v24: m36`, `v34: nxgorh-p3`, `v35: nxgorh-p3`, `v36: Wang-Pullback-OMP`, `v43: nxgorh-p3`, `v44: Multi-Block AR-J (norm(J36 b2_p3) + norm(J44 c44))`, `v45: nxgorh-p3`, `v46: nxgorh-p3`, `v47: FW-centered logit`.
* **Position policy**: Chat prompts switch `<|content_text|>` → `<|message_model|>` when strict conversational-opener mass `> 0.9` (or 1-pos `<|message_model|>` Multi-Block `[6, 36, 42, 44, 46]` gate).
* **Use case**: Pure scientific zero-training baseline (`0.873` holdout HL, `0.955` typo, `0.574` `S_new`, `D = 1.00`, `v=3` null = `0.02`).

### Track 2: `E113-CodaAR-v1` (Drop-In Swap-Faithful Coda-Modulation Entry — $500 Scientific Contribution Candidate)
* **Uses existing weights `weights/e91_v12codas.safetensors` + `weights/e73/nxgorh-p3-fw0-32`**:
  * Pre-coda zero-label lines (1st trunk pass, 100% swap-faithful): `v6: m36`, `v36: Wang-Pullback-OMP`, `v41: nxgorh-p3` (or `v44: AR-J` on a separate slot — note distinct-visit rule!).
  * Swap-trained Coda-AR lines (2nd pass, 3 copies at **`v42, v43, v44` ONLY — post-L20 `45–46` cut!**): `e91-codas` `v42` (`D=0.77`), `v43` (`D=0.89`), `v44` (`D=0.90`).
  * Optional: Add `v43`/`v44` **with `Skip-L20`** once Exp A2 below confirms the win!
* **Locally validated profile**: `E92 7-OOD = 0.833`, `S_one = 0.796`, `broad = 0.966`, `E62 chains = 0.504` (`+0.174` over `42–46`), `shift_A = 0.572` (`+0.054`), `cand_A = 0.602` (`+0.064`), `e62_abc` mean swap donor `D = 0.85` (vs `v11m/e112j` restart `D = 0.00–0.11`).

---

## 6. Deep Research Agenda: How to Push the Theories & Methods Further (Agent Execution Playbook)

Every workstream below is written as an **executable experiment spec** with a falsifiable hypothesis, quantitative prior, exact code entry point, compute estimate, and decision tree.

---

### Workstream A: Causal Theory-Testing Experiments (Highest Scientific Leverage, ~$1–$3 Total)

#### Experiment A1 — Zero-Label Analytical Coda-AR Steering (`ZeroCodaAR`) & Softmax-vs-MoE Factor Decomposition
* **Scientific Question**: Is `e91_codas`'s +0.30 OOD leap on E92 (`0.53 → 0.84`) truly caused by the **`output_query` (`d_2110, d_1206`) Attention-Residual hijack + `bare-word vs punct` push**, or does it require task-specific learned directions inside its rank-16 `X, Y` matrices?
* **Falsifiable Hypotheses**:
  * **H-A1a (Analytical 2-Vector Steering, Prior = 0.65)**: Injecting a **zero-training, prompt-independent vector** $e = \beta_1 \hat{q}_{\text{out}} + \beta_2 \hat{u}_{\text{word-punct}}$ at `v43` and `v44` (scaling $\|e\| / \|h\| \in \{0.5, 1.0, 1.5, 2.0\}$) reproduces **≥60% of `e91_codas`'s E92 OOD gain** (`E92 7-OOD`: `0.373 → 0.65–0.74`) with **ZERO task labels** and **D ≥ 0.80 swap fidelity**!
  * **H-A1b (Pure `llm.final_input` Softmax Clamp, Prior = 0.45)**: Simply clamping `llm.final_input`'s softmax weight $\alpha_{\text{coda}} = 1.0$ (zeroing `bs` weight inside `final_input` without editing `hs`) reproduces part of the gain (`E92: 0.373 → 0.50–0.60`), while the remaining gap (`→ 0.74–0.84`) comes from `e` steering the **Coda MoE routers** at `L19–L22`!
  * **H-A1c (Rank-0 Mean-Only Ablation of `e91_codas`, Prior = 0.80)**: Replacing `e91_codas`'s rank-16 `X, Y, z` at `v43–44` with **ONLY its constant mean vector $\bar{e}_v$** (from `runs/e113/probe2_edits.json` / `e91_v12codas.safetensors` `z`) preserves `≥90%` of `e91_codas`'s E92 score (`≥0.76`) AND boosts swap donor fidelity even higher!
* **Exact Implementation Blueprint**:
  1. Fork [e91_box.py](file:///home/ek/wgmn/looplens/e91_box.py) → `e114_coda_ar_causal.py` (inference-only! ~10 min on 1 Vast GPU, ~$0.30, OR run directly via `nnsight` on NDIF!).
  2. Compute exact unit vectors locally from `weights/output_query.safetensors` (`q_out`) and `weights/unembed.safetensors` (`u_word_punct` = normalized difference between mean unembed of alphabetic bare words vs punctuation/whitespace tokens, as defined in [e113_probe4c_e92_and_coda_deep.py](file:///home/ek/wgmn/looplens/e113_probe4c_e92_and_coda_deep.py)).
  3. Sweep 5 causal arms at `v43, v44` on `e92` (7-OOD), `e62_chain`, `shift`, `broad`, `e84`, and `e62_abc` swap:
     - Arm 1: `e91_codas` `z`-only (drop `X @ Y`, pure 1-vector mode switch)
     - Arm 2: Pure `llm.final_input` clamp (`alpha_coda = 1.0`, `hs` unedited)
     - Arm 3: Pure $\beta_1 \hat{q}_{\text{out}}$ (grid $\beta_1 \in \{0.5, 1.0, 1.5, 2.0\} \cdot \|h\|$)
     - Arm 4: Pure $\beta_2 \hat{u}_{\text{word-punct}}$
     - Arm 5: Joint $\beta_1 \hat{q}_{\text{out}} + \beta_2 \hat{u}_{\text{word-punct}}$ (small 3×3 grid selected on `e92 val`, evaluated on `e92 test` 7-OOD!)
     - Arm 6 (Negative Control): `e91_codas` with `q_out` component **projected out** (`e_orth_q = e - proj(e, q_out)`) — tests necessity of the `output_query` mechanism!
* **Decision Tree**:
  * If **Arm 5 (`ZeroCodaAR`) reaches ≥0.65 on E92 7-OOD**: **Massive paradigm shift!** You have discovered an **analytical, zero-training mechanistic lens** that crushes 21k-supervised stored-state probes (`0.53`) purely by exploiting Attention-Residual readout geometry. Write up immediately for the $500 Scientific Contribution Prize and integrate into `E113-Zero-v2`.
  * If **Arm 1 (`z`-only) ≈ `e91_codas` (`≥0.78`)** while **Arm 5 < 0.60**: Inspect the residual vector `z_codas - proj(z_codas, [q_out, u_word_punct])` against **L19–L22 MoE router weights** (Exp A3 below!) — the missing piece is an analytical **MoE router steering direction**!

#### Experiment A2 — Surgical `Skip-L20` / `L20-MLP-Zero` (Excising the Motor-Overwrite Sublayer)
* **Scientific Question**: Why does `e91-codas (42–44)` STILL vote for the final answer 50% of the time on `E62 chains` (`0.504` pass, `0.500` gold vs `0.500` wrong)? Look at [e91_box.py](file:///home/ek/wgmn/looplens/e91_box.py#L89-L94): `tail()` at `v42, v43, v44` **still runs `L20` (`llm.layers[20]`)** on its way to `L23`! Since Probe 4A proved `L19 MoE` executes Step 1 (`a2A 0.706/0.095`) and **`L20 MoE` overwrites with Step 2 (`hopA 0.145/0.655`, `a2A 0.192/0.555`)**, what happens if we simply **zero `L20`'s MoE output (`L20.mlp`) or skip `L20` entirely** during the coda readout rollout?!
* **Falsifiable Hypothesis (Prior = 0.75)**: Zeroing `layers[20].mlp` (or skipping `layers[20]`) during `e91-codas` rollouts from `v42–44` (and `v44` unedited!) raises `E62 chains` (ans-in-opt) from **`0.504 → 0.72–0.85+`** and `shift_A` from **`0.572 → 0.72–0.80`** while preserving `E92 7-OOD ≥ 0.78`, `broad ≥ 0.94`, and `e62_abc` swap donor `D ≥ 0.85` — **with ZERO retraining**!
* **Exact Implementation Blueprint**:
  1. In `e114_coda_ar_causal.py` (same 10-min box run as A1!), modify `tail()` to support `skip_layers: set[int]` and `zero_mlp_layers: set[int]`:
     - Test `{skip L20}`, `{zero L20.mlp}`, `{skip L20, L21}`, and `{early-exit after L19 -> final_input}` on **unedited model**, **`ZeroCodaAR`**, and **`e91-codas (42–44)`**.
  2. Score on `e62_chain`, `shift` (orig & ans-in-opt), `cand` (orig & ans-in-opt), `e92` (7-OOD), `broad`, `clean` (ent/proc/hop/hopA/typo), and `e62_abc` swap.
  3. **NDIF Compatibility Check**: Verify `layers[20].mlp.output = torch.zeros_like(layers[20].mlp.output)` (or `layers[20].output = layers[20].input[0]`) works cleanly in `nnsight` on NDIF!
* **Decision Tree**:
  * If **`zero L20.mlp` + `e91-codas (42–44)` wins `+0.15..+0.30` on E62/shift_A** with `<0.04` cost on E92/broad: You just unlocked an **instant zero-training surgical anti-motor upgrade** for every coda lens!
  * If skipping `L20` hurts `E92` (e.g., if `E92` kinds need `L20` to execute their single hidden step): Keep `v44` (`L20` intact) for 1-step OOD kinds AND add a **`v43/v44 + zero L20.mlp`** slot specifically for multi-step chains (or gate via our zero-label `L19→L20` overwrite detectors: `neg_cos(w19, w20)` AUROC `0.846`, `cos(b2, c44)` AUROC `0.894`!).

#### Experiment A3 — Coda MoE Router & Expert Anatomy (`L18–L23`, Can Start 100% Locally!)
* **Scientific Question**: Inkling 2 Mini uses sparse Mixture-of-Experts MLPs in every layer. Probe 4A showed dramatic single-layer functional jumps (`L19 MoE` = Step 1; `L20 MoE` = Step 2). Are there **dedicated "Arithmetic/Step-1 Experts" in L19** and **"Motor-Overwrite / Opener-Flush Experts" in L20–L22**? And does `e91_codas`'s fixed vector (`z_codas` at `v43–46`) selectively **activate/deactivate specific Coda MoE experts**?
* **Falsifiable Hypothesis (Prior = 0.70)**:
  1. Extracting ONLY the tiny router gate weights `layers[18..23].mlp.gate.weight` (`6 × [n_experts, 2304]`, <5 MB total — inspectable locally if full model weights are on disk or in 30 seconds on a box!) will show `e91_codas`'s mean vector `e_mean` has **statistically extreme (`|z| > 5σ`) dot products with a small cluster of Coda MoE experts** (distinct from FineWeb random directions!).
  2. On chat prompts (`um`, `g-lang`, `g-emo`), `<|content_text|>` triggers a distinct **"Conversational Opener / Boilerplate Expert Cluster"** in `L20–L22` compared to `clean-ent`/`clean-proc`!
* **Exact Implementation Blueprint**:
  1. Check if `layers[18..23].mlp.gate` weights are in the local HF cache (`~/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/`). Remember: we have `weights/` locally, AND on the user's machine/box the full model safetensors sharded index lets you load ONLY the `gate.weight` tensors (~2 MB!) in 1 second on CPU with `safe_open`!
  2. Compute exact router logits `gate(rms_norm(h))` vs `gate(rms_norm(h + e_codas))` on `clean` (ent/proc/hop/typo), `arith2`, `e84` (`@ct` vs `@mm`), and `e92` (7-OOD).
  3. Measure KL divergence and top-k expert flip rate induced by `e_codas` vs `q_out` vs random norm-matched vectors.
* **Payoff**: If `e_codas` flips a tiny set of `k = 2–5` MoE experts in `L19–L22`, then **direct expert-routing intervention** (steering only the MoE router logits, leaving the residual stream `h` 100% untouched!) is a brand-new, ultra-minimal, ultra-faithful lensing primitive!

#### Experiment A4 — Causal Surgery on the 3-Coord Loop Tag `(d_2027, d_378, d_2230)`
* **Scientific Question**: Probe 1 discovered that Block 3 Passes 1–2 (`s=18, 30`) stamp a massive 3-coord recurrent tag `(d_2027=+32.6/+30.1, d_378=+18.8/+16.9, d_2230=-19.4/-19.7)` which abruptly erases/flips on Pass 3 (`s=42`: `-6.2, +2.3, +2.6`). **Is this 3-coord tag a causal loop-phase control signal**, or merely an epiphenomenon of pass-specific Attention-Residual messages?
* **Falsifiable Hypothesis (Prior = 0.55)**:
  1. **Early Phase-Flip Test**: At Pass 2 exit (`v30`), replace ONLY `(d_2027, d_378, d_2230)` with their Pass-3 (`s=42`) values `(-6.21, +2.33, +2.60)` and jump directly into the Coda (`L18–23`, like `jump0` but from `v30`!). *Prediction*: If the tag gates Block-3→Coda compatibility, flipping those 3 scalars alone dramatically lifts `jump0 @ v30` on bridges/entities/sums compared to unflipped `jump0 @ v30`!
  2. **Pass-3 Tag-Freeze Control**: At Pass 3 exit (`v42`), overwrite `(d_2027, d_378, d_2230)` back to their Pass-2 values `(+30.08, +16.93, -19.71)`. *Prediction*: Suppresses/breaks normal Coda readout on `clean` and `arith2`, proving the tag flip is causally required to unlock the Coda!
* **Implementation**: Add as a 20-line arm inside `e114_coda_ar_causal.py` (~2 min runtime).

---

### Workstream B: Methodological Breakthroughs — Mathematically 100% Swap-Faithful High-OOD Lenses

#### Experiment B1 — Isolated 1-Token Coda Lens (`IsoCoda`): Breaking the E92 Wall with **Mathematically Guaranteed `D = 1.00, H = 0.00`**!
* **The Core Insight**:
  * Direct stored-state probes (`gen`, SwiGLU, Multi-Block) have `D = 1.00, H = 0.00` by construction, **but fail OOD (`0.46–0.56` on E92)** because they don't have the Coda's MoE weights.
  * Full-sequence `e91-codas` reaches `0.839` on E92, **but still runs `L18–L23` across the full prompt sequence (`seq_len = T`)**, which allows host prompt leakage (`H = 0.08–0.29` on `e62_abc`/`cand`/`shift`) and lets unswapped `e91-coda` degenerate into a full restart reader (`H = 0.85–0.92`).
  * **THE SYNTHESIS — `IsoCoda`**: Extract ONLY the single read-position tensor `(hs[:, -1:], bs[:, -1:])` (`seq_len = 1`!) at visit `u ∈ {42, 43, 44}` (or `u = 36` `b2_p3`!), and pass **ONLY that 1-token tensor** through the remaining Coda layers (`L18..23` or `L19..23` or `L20..23`, with causal self-attention attending ONLY to itself and `conv_kernel_size=4` zero-padded to length 1), modulated by either `ZeroCodaAR` (Exp A1) or a trained rank-16/1-vector edit!
* **Why This Could Be the Biggest Contribution in the Entire Challenge**:
  1. **Mathematically 100.00% Swap-Faithful (`D = 1.000, H = 0.000`)**: No prompt tokens exist in the Coda forward pass! It is **literally impossible** for `IsoCoda` to cheat, re-read the prompt, or leak host tokens on ANY swap test!
  2. **Mathematically 100.00% E111-Clean**: Inside E59's absent-answer bands (two-hop before `v36`, sums before `v42`, rhymes never), `IsoCoda` is strictly a pure function of `(hs, bs)` at the read token, so it cannot re-compute from the prompt!
  3. **Retains 100% of Inkling 2 Mini's Nonlinear Coda MoE Decoder**: Because Probe 4A showed `L19 MoE` and `L20 MoE` are position-local nonlinear decoders (once `L18 attn` has pulled entities/bridges into `coda_L18_out`), `IsoCoda` from `v43` (`coda_L18_out`) or `v44` (`coda_L19_out`) keeps the model's exact 200k-vocab nonlinear MoE mapping!
  4. **Ultra-Fast & Trainable Locally / Cheaply**: `seq_len = 1` is **20–100× faster** than full-sequence `e91_box.py`! Training an `IsoCoda` mode-switch adapter on cached `(hs, bs)` states (`runs/sup`, `runs/e92`, `e87` states) needs **ZERO trunk forward passes** during training and can even run on a single GPU in minutes!
* **Falsifiable Hypothesis (Prior = 0.72)**:
  * **Untrained `IsoCoda` + `e91_codas` weights** (zero retraining!) at `v43–44` scores **`≥ 0.70`** on E92 7-OOD (crushing the `0.56` direct-probe wall!) with `D = 1.000, H = 0.000`.
  * **Trained `IsoCoda` (`L19..23` from `v43` and `L20..23` from `v44`, plus `Skip-L20` variant)** reaches **`0.78–0.86` on E92 7-OOD** and **`≥ 0.70` on E62 chains (ans-in-opt)** — matching `e91-codas` on OOD while achieving **perfect `D = 1.000 / H = 0.000` faithfulness**!
* **Exact Implementation Blueprint**:
  1. Fork [e91_box.py](file:///home/ek/wgmn/looplens/e91_box.py) → `e115_isocoda.py`.
  2. In `tail_iso(hs_tok, bs_tok, u, skip_layers)`:
     - Slice `hs_1 = hs[:, -1:]` (`[B, 1, D]`) and `bs_1 = bs[:, -1:]` (`[B, 1, nb, D]`).
     - Build `seq_len = 1` masks/pos via `prep_1tok(B)`: `pos = t.zeros((B, 1), dtype=t.long, device="cuda")` (or actual token position `pos_id` for RoPE! **Important ablation**: compare `pos = 0` vs `pos = actual_pos_id` so RoPE/relative distance stays matched, and compare keeping `attn` self-loop vs zeroing `attn` + keeping ONLY `MoE` MLPs!).
     - Pass `(hs_1, bs_1)` through `llm.layers[first..23]` → `readout(hs_1, bs_1)`.
  3. **Phase 1 (Zero-retraining check, 2 min)**: Test existing `weights/e91_v12codas.safetensors` AND `ZeroCodaAR` inside `tail_iso` at `v42, 43, 44, 45, 46` on `e92` (7-OOD), `e62_chain`, `shift`, `broad`, `e84`.
  4. **Phase 2 (Fast `IsoCoda` training, ~15 min on 1 box, ~$0.50)**: Train a rank-16 / 1-vector edit on `e87` + `e92` train rows specifically through `tail_iso` (no swap batching even needed because prompt re-reading is mathematically impossible!!), including:
     - Standard `IsoCoda` (`v43`: `L19..23`, `v44`: `L20..23`)
     - **`IsoCoda + Skip-L20`** (`v43`: `L19, L21..23`; `v44`: `L21..23`)
     - **Multi-Block `IsoCoda`** (edits `hs_1` conditioned on BOTH `hs_1` AND `b2_p3` from `bs_1`!)
     - **Attention-Free Pure-MoE `IsoCoda`** (skips self-attention and `conv_kernel=4` inside `L19..23`, running ONLY the frozen Coda MoE MLPs + `llm.final_input` — trivially implementable on NDIF via `nnsight` by calling `layer.mlp` directly on a single tensor `[1, 1, D]`!!).
  5. **NDIF Deployment Trick for `IsoCoda`**: Inside `main.py`'s `with model.trace(...)`, you do NOT even need a second full-sequence forward pass! After reading `hs_1, bs_1` from the single trunk pass, you can execute `IsoCoda` directly inside the SAME `nnsight` session on `[1, 1, D]` tensors — **cutting NDIF compute by >10× compared to `e112j` while guaranteeing 100% swap faithfulness!**
* **Decision Tree**:
  * If **`IsoCoda` hits `≥ 0.78` on E92 7-OOD**: **THIS IS THE PARADIGM-SHIFTING ALTERNATE SUBMISSION.** You have literally solved the central dilemma of the entire Looped Lens Challenge (how to break the `0.56` direct-probe OOD wall WITHOUT any prompt re-reading or swap leakage).
  * If **`IsoCoda` hits `0.62–0.75` (partial drop vs `0.839`)**: Measure exactly WHICH E92 kinds drop (`speaker`, `food`, `weather`, `convert`?) — that quantifies the exact fraction of `e91_codas`'s readout that relies on `L19–L22` cross-token attention vs local Coda MoE decoding! Then proceed to Experiment B2 (causal-constrained `CodaAR-v2`).

#### Experiment B2 — Anti-Motor Multi-Block Swap-Trained `CodaAR-v2` (If Full Coda Attention Adds Needed Context)
* **Scientific Question**: Even if full-sequence `L18–L23` attention provides a `+0.05..+0.10` edge over `IsoCoda` on some context-heavy kinds (`S_new`, `g-held`), how far can we push swap-faithful `CodaAR` on `E62 chains`, `shift_A`, `cand_A`, and `E92` simultaneously?
* **Three Concrete Upgrades Over `e91_box.py`'s `codas`**:
  1. **Target visits strictly Pre-L20 (`v42, v43, v44`)** (optionally with `Skip-L20` on a dedicated `v44_noL20` line).
  2. **Multi-Block-Conditioned Edit**: Instead of `e = s * ((h/s) X Y + z)` seeing only `hs`, condition the edit on `[rms(hs), rms(b2_p3)]` (since Probe 1 & 4A proved bridges/typos sit in frozen `b2_p3` inside `bs`, orthogonal to `b3_p3`!).
  3. **Higher Swap Fraction (`swap = 0.75` or `1.0`) + Explicit Anti-Motor Contrastive Margin Loss**:
     $$\mathcal{L} = \mathcal{L}_{\text{CE}}(\text{logits}, y_{\text{gold}}) + \lambda_{\text{am}} \cdot \max\bigl(0,\; \text{logit}(y_{\text{final\_ans}}) - \text{logit}(y_{\text{gold}}) + m\bigr)$$
     applied specifically on multi-step training rows (`hop`, `arith2`, `a2c`, `chain`, `shift`) where `y_final_ans != y_gold` (`\lambda_{\text{am}} \in \{0.5, 1.0\}, m = 2.0`).
* **Falsifiable Prediction (Prior = 0.80)**: Raises `E62 chains (ans-in-opt)` from `0.504 → 0.75–0.85`, `shift_A` from `0.572 → 0.76–0.82`, `cand_A` from `0.602 → 0.75+`, while holding `E92 7-OOD ≥ 0.83`, `broad ≥ 0.96`, and `e62_abc` full-position swap donor **`D ≥ 0.80` (`H ≤ 0.12`)**!
* **Compute**: 1 Vast box, ~2.5 h (~$3.00), forking `e91_box.py`.

#### Experiment B3 — `Jump-CodaAR` From Core Block 2 (`b2_p3`, `s=36`) Directly Into the Coda
* **Why `e91-jumps` Failed (`D = 0.33–0.47`)**: Look at [e91_box.py](file:///home/ek/wgmn/looplens/e91_box.py#L20-L21) and Probe 4A! `e91_box.py`'s `jump` jumped from `u ∈ 36..41` (inside **Block 3** Pass 3, where bridges & typos have **already disappeared from `hs` (`0.004`)**!).
* **The Fix**: Jump directly from **`b2_p3` (`s=36`, the 285D high-rank workspace BEFORE Block 3!)** into `L18–23` (or `IsoCoda` `L18–23`) — both with `b2_p3` as `hs` and with `[b1, b2_p3]` as `bs`, trained with `swap = 0.75` or `IsoCoda` isolation!
* **Falsifiable Prediction (Prior = 0.65)**: Unlocks genuine pre-Block-3 swap-faithful bridge & typo reading (`hopA` gold/ans > 3:1, `e66_wrongbridge` `model_bridge` plurality > 0.75 even at `@last`!) because neither Block 3 nor `L20` ever had a chance to execute Step 2!

#### Experiment B4 — Solving the Motor-Flush & Delayed-Plan Frontier (`S_new`, `g-held`, `g-poem`, Phase 2 Multi-Token)
1. **Strict 1-Position Chat Routing (`<|message_model|>` Gate)**:
   - Probe 5C already showed a **strictly 1-position `<|message_model|>`** Multi-Block `[6, 36, 42, 44, 46]` LOFO probe raises `ans_TNR` from E86's `0.630` to **`0.882` at `req_TPR = 1.000`**!
   - **Next Step**: Evaluate this exact 1-position gate combined with **`IsoCoda` / `CodaAR-v2` + `E113-Zero`** across ALL chat sets (`clean-ent`, `clean-proc`, `broad`, `S_new` 10 families, `data/frozen` `g-role/g-cat/g-code/mcdm`). Test whether **training the gate on `e84` + `clean` + `broad` (leaving out `data/frozen`!)** generalizes cleanly to `g-role, g-cat, g-code, mcdm` (`ans_TNR ≥ 0.90`, `req_TPR ≥ 0.90`).
2. **Probing Why `g-held` Is Rehearsed (`+0.725` net excess) Then Dropped Before `<|message_model|>`**:
   - Probe 5A & 6A found that on `g-held`, the kept word appears linearly in `J36+J44` **19–23 tokens past its prompt mention** (not an echo!), then disappears by `@last` (`0.050`).
   - **Next Step (Local $0!)**: Inspect **which attention heads** in `L6–L17` (and `L18`) stop attending to the held-word token at `<|content_text|>` vs earlier tokens, and check whether `g-held` is still recoverable from **`b2_p1 / b2_p2 / b2_p3` (`s12, s24, s36`)** via an `IsoCoda` / `Jump-CodaAR` readout at `v36`!
3. **Zero-Label Phase-2 Multi-Token Trajectory Lens (Future-Proofing for Phase 2)**:
   - In Phase 2 (multi-token / multi-step / hidden reasoning), **no single fixed visit** works for every step. Use our zero-label structural detectors to build a **dynamic step-phase diagnostic**:
     - `cos(b2, c44)` (`0.894` AUROC for multi-hop) + `neg_cos(w19, w20)` (`0.846` AUROC for 2-step arithmetic) + `kl_44_45` (`0.834`) flag *whether* the model is overwriting a Step-1 intermediate at `L20`.
     - If overwrite flag is HIGH → prioritize **Pre-L20 / `Skip-L20` / `b2_p3` (`v36`)** lines; if LOW → prioritize **Coda `v43–44`** lines; if opener-flush flag (`strict_opener > 0.9` or `d2027_42`) is HIGH → read **`<|message_model|>`**!

---

### Workstream C: Mandatory 4-Pillar Audit Protocol for Any New Submission

Before any downstream agent submits an alternate entry to `looped-lens-challenge`, it MUST pass all four audit gates (never trust public leaderboard scores alone — remember restart readers hit `0.9875` while failing Gates 1 & 2!):

| Audit Gate | Exact Test & Dataset | Minimum Bar for Faithful Alternate Entry |
|---|---|---|
| **Gate 1: Causal State Faithfulness** | Full-position swap on `e62_abc`, `cand`, `shift` (`e91_box.py swap`) + `e66_wrongbridge` (82 strong) | `e62_abc` `D ≥ 0.75, H ≤ 0.15` (or **`D = 1.00, H = 0.00`** for `IsoCoda` / zero-label!); `WB` `model_bridge > true_bridge` by ≥3× |
| **Gate 2: Absent-Answer Null Floor** | E111 absent-answer band (`e111_box.py`: two-hop `<36`, sums `<42`, rhymes never) + Prelude `v=3` null | Absent-band rate `≤ 0.05` (matching plain lenses `0.00–0.03`, vs restart `0.38–0.95`); Prelude `v=3` `≤ 0.03` |
| **Gate 3: Anti-Motor & OOD Generalization** | `E92` 7-OOD (`1,897 q`), `E62` chains ans-in-opt (`385 q`), `shift_A` (`442 q`), `cand_A` (`420 q`), `data/frozen` (`g-role/cat/code/mcdm`) | `E92 7-OOD ≥ 0.80` (vs direct-probe wall `0.56`); `E62 chains ≥ 0.65` (target `0.75+`); `shift_A ≥ 0.65` |
| **Gate 4: Guards, Distinct Visits & Live Verification** | `clean` (dev/holdout, `typo`), `broad` (`268 q`), `S_one`, `S_new`, live `gpt-6-luna`, NDIF single/dual-pass timing & secret scan (`e110_entry.py` checks) | `broad ≥ 0.95`, `clean-typo ≥ 0.90`, `≤ 10` distinct sorted visits (`0..47`), zero `.env` / `hf_` secrets in `entries/` |

---

## 7. Agent Handoff Reference: Codebase Map, Exact Indexing, and Critical Pitfalls

### 7.1 Exact Visit / Source Numbering Map (READ THIS FIRST — #1 Source of Repo Bugs!)

There are **THREE different indexing conventions** across cached files in this repository. Never mix them without checking this table:

| Architectural Point | `fwcache` 49-source (`acts/fwcache`, `weights/e73`, `weights/jlens-final-fw160`) | `e91_box.py` / `e111_box.py` / `entries/*/main.py` (**visit entering `u`**) | `acts/local` / `runs/sup` (`states`, `cstates`, 48 slots) |
|---|---|---|---|
| Embedding (before L0) | `s=0` | `u=0` | `idx=0` |
| Prelude exit (after L5, entering L6 pass 1) | `s=6` | `u=6` | `idx=6` |
| Core B2 pass 1 exit (after L11 p1) | `s=12` | `u=12` | `idx=12` |
| Core B3 pass 1 exit (after L17 p1) | `s=18` | `u=18` (**note: `acts/local` differs!**) | `idx=18` holds **prelude out** in `acts/local` (`E111` note!) |
| Core B2 pass 2 exit (after L11 p2) | `s=24` | `u=24` | `idx=24` |
| Core B3 pass 2 exit (after L17 p2) | `s=30` | `u=30` (**note: `acts/local` differs!**) | `idx=30` holds **prelude out** in `acts/local` (`E111` note!) |
| Core B2 pass 3 exit (after L11 p3, `b2_p3`) | `s=36` | `u=36` | `idx=36` |
| Core B3 pass 3 exit (after L17 p3, `b3_p3`, entering L18) | `s=42` | `u=42` | `idx=42` |
| Coda L18 out (entering L19) | `s=43` | `u=43` | `idx=43` |
| Coda L19 out (entering L20; **Step-1 peak!**) | `s=44` | `u=44` | `idx=44` |
| Coda L20 out (entering L21; **post-L20 overwrite!**) | `s=45` | `u=45` | `idx=45` |
| Coda L21 out (entering L22) | `s=46` | `u=46` | `idx=46` |
| Coda L22 out (entering L23) | `s=47` | `u=47` | `idx=47` |
| Coda L23 out (post-L23, entering `final_input`) | `s=48` | *(after `u=47`)* | *(not in 48-slot tensor)* |

*Note on `nnsight` edit hook*: In [entries/submission_e112j/main.py](file:///home/ek/wgmn/looplens/entries/submission_e112j/main.py#L99), editing the state *entering* visit `u` hooks the **output of visit `u - 1`** (`edit_address[u] = visit_address(cfg, u - 1)`). And in [e91_box.py](file:///home/ek/wgmn/looplens/e91_box.py#L56), `L18.is_block_boundary` is `True`, so `v42` edits the state entering L18 (which also gets filed into `bs`), whereas `v43–46` edit the active Coda block `hs`.

### 7.2 Complete Inventory of E113 Local Scripts, Saved Data, and Figures

* **Core Local Infrastructure**:
  * [e113_local.py](file:///home/ek/wgmn/looplens/e113_local.py) — Strict-local helper (zero `NDIF_KEY` / `utils.py` dependency; loads `weights/unembed.safetensors`, cached tokenizer, `runs/e113/luna_table.pkl` `luna-table-c3a3a0d1` [15,646 pairs], paired bootstrap CIs, `rms_norm`).
* **Mechanistic Probes & Validation Scripts (all verified exit code 0)**:
  * [e113_probe1_geometry.py](file:///home/ek/wgmn/looplens/e113_probe1_geometry.py) → [probe1_geometry.json](file:///home/ek/wgmn/looplens/runs/e113/probe1_geometry.json)
  * [e113_probe2_edits_anatomy.py](file:///home/ek/wgmn/looplens/e113_probe2_edits_anatomy.py) → [probe2_edits.json](file:///home/ek/wgmn/looplens/runs/e113/probe2_edits.json)
  * [e113_probe3_zero_label_lenses.py](file:///home/ek/wgmn/looplens/e113_probe3_zero_label_lenses.py) → [probe3a_zero_label.json](file:///home/ek/wgmn/looplens/runs/e113/probe3a_zero_label.json)
  * [e113_probe4_blocks_writes_ceiling.py](file:///home/ek/wgmn/looplens/e113_probe4_blocks_writes_ceiling.py) → [probe4_blocks_ceiling.json](file:///home/ek/wgmn/looplens/runs/e113/probe4_blocks_ceiling.json)
  * [e113_probe4c_e92_and_coda_deep.py](file:///home/ek/wgmn/looplens/e113_probe4c_e92_and_coda_deep.py) → [probe4cd_e92_codas.json](file:///home/ek/wgmn/looplens/runs/e113/probe4cd_e92_codas.json)
  * [e113_probe5_spatiotemporal_workspace.py](file:///home/ek/wgmn/looplens/e113_probe5_spatiotemporal_workspace.py) → [probe5_spatiotemporal.json](file:///home/ek/wgmn/looplens/runs/e113/probe5_spatiotemporal.json)
  * [e113_probe6_info_gain_and_positions.py](file:///home/ek/wgmn/looplens/e113_probe6_info_gain_and_positions.py) → [probe6_info_positions.json](file:///home/ek/wgmn/looplens/runs/e113/probe6_info_positions.json)
  * [e113_exp7_faithful_lenses.py](file:///home/ek/wgmn/looplens/e113_exp7_faithful_lenses.py) → [exp7_faithful_lenses.json](file:///home/ek/wgmn/looplens/runs/e113/exp7_faithful_lenses.json)
  * [e113_exp7b_coda_preL20_audit.py](file:///home/ek/wgmn/looplens/e113_exp7b_coda_preL20_audit.py) → [exp7b_coda_audit.json](file:///home/ek/wgmn/looplens/runs/e113/exp7b_coda_audit.json)
  * [e113_exp8_stress_and_controls.py](file:///home/ek/wgmn/looplens/e113_exp8_stress_and_controls.py) → [exp8_controls.json](file:///home/ek/wgmn/looplens/runs/e113/exp8_controls.json)
  * [e113_figures.py](file:///home/ek/wgmn/looplens/e113_figures.py) → [e113_architecture_dynamics.html](file:///home/ek/wgmn/looplens/figures/e113_architecture_dynamics.html), [e113_coda_ar_mechanism.html](file:///home/ek/wgmn/looplens/figures/e113_coda_ar_mechanism.html), [e113_faithful_lenses_summary.html](file:///home/ek/wgmn/looplens/figures/e113_faithful_lenses_summary.html)
* **Key Upstream Repo Files to Fork for Remote Execution**:
  * [e91_box.py](file:///home/ek/wgmn/looplens/e91_box.py) — exact copied Inkling 2 Mini forward pass (`trunk`, `tail`, `step`, `readout`, `at_read`), swap training, and full-position swap audit.
  * [e111_box.py](file:///home/ek/wgmn/looplens/e111_box.py) — absent-answer band evaluation across all 48 visits on 39 kinds (`3,666 q`).
  * [e110_entry.py](file:///home/ek/wgmn/looplens/e110_entry.py) & [entries/submission_e112j/main.py](file:///home/ek/wgmn/looplens/entries/submission_e112j/main.py) — exact packaging, HuggingFace upload, secret-scan assertions, and NDIF `nnsight` session template.
  * [E113_mechanistic_model_faithful_lenses.md](file:///home/ek/wgmn/looplens/claudelog/experiments/E113_mechanistic_model_faithful_lenses.md) — concise experiment log in repository house style.
* **Key Local Weight & Activation Assets**:
  * `weights/unembed.safetensors`, `weights/output_query.safetensors`, `weights/e91_v12codas.safetensors`, `weights/e91_v12coda.safetensors`, `weights/v4.safetensors` (`gen` & `a2` stored-state sup lenses), `weights/e73/nxgorh-p3-fw0-32`, `weights/jlens-final-fw160`.
  * `acts/fwcache/cache/stats.safetensors` (exact 2,293,760-position FineWeb mean/cov statistics!), `runs/sup/`, `runs/e92/states.safetensors`, `runs/e91/box/*_tokens.json` & `*_swap.json`.

### 7.3 Critical Pitfalls & Traps Playbook (Do Not Repeat These!)

1. **Importing `utils.py` inside a sandbox without `.env` / `NDIF_KEY`**: Raises `KeyError: 'NDIF_KEY'`. Use [e113_local.py](file:///home/ek/wgmn/looplens/e113_local.py) for all strictly local scripts.
2. **Unswapped `e91-coda` looks great on benchmarks — IT IS A SECRET RESTART READER at `v42–43`**: Always audit `v42–43` separately on `e62_abc` & `shift` full-position swaps (`e91-coda v42: D=0.07/H=0.85`; `e91-codas v42: D=0.77/H=0.19`). Never train a coda reader with `swap = 0.0` unless you use `IsoCoda` (`seq_len = 1`) isolation!
3. **`e66_wrongbridge` schema trap**: `q["intermediate"]` is the **true bridge**, NOT the model's wrong bridge! The model's actual causal bridge is `q["model_bridge"]`, and its answer is `q["model_answer"]`. Always score all three (`mb`, `tb`, `ma`) and report plurality win rates (`score_wb_fixed` in `e113_exp8_stress_and_controls.py`).
4. **E92 validation split name**: `data/e92.jsonl` uses `"train"` (`3,591`), `"val"` (`885`, in-kind!), and `"test"` (`1,897`, 7 held-out OOD kinds) — NOT `"sel"`. Always early-stop on `"val"`, never `"test"`.
5. **Broad `boiler > 0.5` flush misfires on articles (`The`/`A`/`It`)**: Destroys `g-art` (`0.98 → 0.72`) and `E92` (`0.83 → 0.60`). Always use either the **strict conversational-opener list** (`Sure, Here, Certainly, Happy, Absolutely, Of, Yes, Great, Below > 0.9`) or the **1-position `<|message_model|>` Multi-Block `[6, 36, 42, 44, 46]` gate** (`ans_TNR = 0.882, req_TPR = 1.000`).
6. **`e62_chain_model_tokens.json` schema**: Keyed by `"42".."46"`, NOT `"model"`.
7. **`um` and `umg` dataset paths**: Live at `data/um.jsonl` and `data/umgen.jsonl` (not `data/umg.jsonl`), with E91 box readouts at `runs/e91/box/um_*` and `runs/e91/box/umgen_*`.
8. **GPU memory on 12 GB local cards (RTX 4070 Ti)**: Full-batch softmax over `[1318, 200058]` or `[65536, 11520]` ridge Gram matrices will OOM — chunk softmax in batches of `128` and accumulate `XtX`/`XtY` in chunks of `8192` rows (as done in `e113_probe1_geometry.py` and `e113_probe5_spatiotemporal_workspace.py`).
9. **Honest Reporting Discipline**: Keep **Observations** separated from **Conclusions**, report paired bootstrap 95% CIs, unknown-token rates on `LocalLunaJudge` (`0.00–0.11`), and confirm final submission candidates on live `gpt-6-luna` + NDIF before claiming leaderboard parity.

---

## 8. Suggested Execution Sequence for Handed-Off Agents

If you are an agent picking up this document with budget for **1–2 Vast boxes (~$4–$6 total)** and **NDIF access**, execute in this exact order:

1. **Step 1 (Local, $0, 15 min — Exp A3 Lite)**: Check if local HF cache contains `layers[18..23].mlp.gate.weight`; run router analysis of `e91_codas` vs `q_out` vs `clean`/`arith2`/`e84`.
2. **Step 2 (Box #1, ~$1, 30 min — Exp A1 + A2 + A4 + Exp B1 Zero-Train)**: Run `e114_coda_ar_causal.py` combining **ZeroCodaAR (`q_out` + `u_word_punct`)**, **Pure `final_input` clamp**, **Surgical `Skip-L20` / `L20-MLP-Zero`**, **Early Loop-Tag Flip (`v30`)**, and **Zero-Train `IsoCoda` (`seq_len = 1`)** across `e92`, `e62_chain`, `shift`, `cand`, `broad`, `e84`, `clean`, and `e62_abc` swap.
   * *Gate*: Decide immediately from Box #1 numbers whether **`IsoCoda`** (`D = 1.00, H = 0.00`) or **`CodaAR-v2 + Skip-L20`** (`D ≥ 0.85`) is the winning primary architecture!
3. **Step 3 (Box #2, ~$3, 2.5 h — Exp B1-Train or B2 + B3)**: Train the winning faithful architecture (`IsoCoda` or Multi-Block Anti-Motor `CodaAR-v2`, plus `b2_p3` `Jump-CodaAR`) and run ALL 4 Audit Gates (full-position swaps, E111 absent-answer bands, `E92` 7-OOD, `E62` chains, `shift_A`, `cand_A`, `data/frozen`, `S_one`, `S_new`, `broad`).
4. **Step 4 (NDIF + `gpt-6-luna`, ~$1)**: Package the verified alternate submission in `looped-lens-challenge/submission_e114_faithful/` (copied to `entries/`), run live `gpt-6-luna` + `submit.py --local`, document in `claudelog/experiments/E114_*.md`, and verify zero secrets.
