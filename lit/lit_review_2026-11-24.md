# Lit review, 2026-11-24: lenses, looped models, and the challenge itself

How this list was made: 7 search agents (2 on MATS Slack, 5 on the web: lens methods, looped models, latent reasoning, posts/repos/Hugging Face, architecture quirks), one agent that looked for gaps, then verifier agents. The verifiers opened each of the top 65 items, checked that it exists, rewrote its claims from the source and re-scored it. 60 items passed, 1 was dropped as irrelevant, and 75 lower-scored items were not verified (section 7, marked unverified). Items already in `lit/bib.md`, the README or the Tasklist were skipped unless a new result about them turned up.

Scores: r = relevance to reading Inkling's intermediates, u = usefulness for what we build in phase one, both 1-10, as set by the verifiers. Tags: **[fwd]** works at read time, or fits from harvested activations plus final logits; **[bwd]** fitting needs model backward passes (rented GPU, not untrusted NDIF); **[eval]** test-set or judge design; **[bg]** background. Visits are 0-based (0-47), as in nnsight and the challenge.

## What changed the picture

The most useful material is not in papers. Since the challenge opened on 2026-11-23, 46 teams have posted 155 leaderboard entries. Many of them published their lens weights on Hugging Face, and one team keeps a detailed research log in GitHub issues. Leaderboard snapshot, fetched from `ndif-looped-lens-challenge.hf.space/api/leaderboard` at 2026-11-24 20:43 UTC:

| Team | Overall | A / B / C | Visits read |
|---|---|---|---|
| Peterlurf | 0.817 | 0.67 / 0.92 / 0.86 | 35, 42, 43, 44, 45 |
| CB26 | 0.790 | 0.72 / 0.80 / 0.85 | 25, 27, 28, 38-46 |
| Daria Kryvosheieva | 0.790 | 0.73 / 0.79 / 0.85 | varies per question (157 distinct) |
| Tokenless | 0.786 | 0.73 / 0.79 / 0.84 | 24, 27, 36, 39, 40, 43-47 |
| Standard Logits | 0.774 | 0.67 / 0.81 / 0.84 | 16, 24, 34, 42-47 |
| Srujun | 0.763 | 0.64 / 0.79 / 0.86 | 12 distinct |
| BBNet (R-lens) | 0.760 | 0.67 / 0.79 / 0.82 | 23, 27-29, 35, 38-45 |
| JB Rubinovitz (KL lens) | 0.760 | 0.72 / 0.79 / 0.77 | 25, 26, 28, 29, 35, 39-41, 43-47 |
| Starter logit lens | 0.662 | 0.66 / 0.56 / 0.77 | 12, 24, 34, 35, 36, 43-47 |

Takeaways from the competitor material, with my confidence:

1. **The training target seems to matter more than the form of the lens (about 60%).** The leader fits rank-256 translators at 5 late visits, with the intermediate or answer token itself as the target, on prompts written for that purpose. Translators fit by KL to the model's own reply distribution (rubinovitz, convergence, serhii, interpretune) and fitted J-lens or R-lens matrices (Srujun, BBNet) all land around 0.72-0.76. Interpretune found that KL translators raise same-type distractors about as much as they raise the gold. This rests on a handful of entries that also differ in visits and read positions.
2. **Read position (about 75%).** Two teams found independently that intermediates are easier to read at the question's final `?` than at the last token (the turn opener). The rules let the lens choose the position. Interpretune gained 0.178 on Dataset B by moving two sites to `?`. Pranav B found that "What is the day after Friday?" reads 1.00 at `?` at visits 45-46, and 0.03-0.10 at the read token. Some scored prompts are chat-wrapped, so the last token can be a template token.
3. **Only Dataset B separates lenses.** Team bests on B range from 0.53 to 0.92, while nobody exceeds 0.75 on A. The 19 entries that read exactly the starter's visits span 0.654-0.686, so differences under about 0.03 are noise.
4. **The 10 practice questions are a poor guide.** Pranav B's lens scored 0.90 on them and 0.660 on the hidden set. This applies to the visit sets chosen in E1.
5. **Return decoded token strings.** WorkspaceBench sent byte-level BPE mojibake for non-ASCII tokens to its judges, and fixing that raised J-lens arithmetic scores from 0.00 to 0.17. Inkling's tokenizer is byte-level BPE (the verifier checked `tokenizer.json`). Check whether the starter script returns `tok.decode([id])` or raw vocab strings.
6. **Dead ends that others have reported on this model:** Patchscopes (no gain over 425 items), a pass-contrast lens, a same-type distractor filter, an SAE feature lens, choosing sites per prompt from readout features, a kNN vocabulary-bank readout (0.31), a rank-4 loop-exit lens with coda replay (0.46), and per-visit J-lenses fit on 16 prompts (no gain when pooled).

## 1. Inkling 2 Mini and the challenge: research logs and writeups

1. **[interpretune issue #1168: a lens for Inkling 2 Mini](https://github.com/interpretune/interpretune/issues/1168)**, Dan Dale (speediedan), 2026-11-23, 11 progress comments. r10 u8 [fwd]
   The most detailed public log on our model and task. It has a 257-item gated WorkspaceBench-style dev set, held-out-family scoring, and checks local bf16 against NDIF (top-1 agreement 0.956, which is NDIF's own noise level).
   - The coda lens reads basic items best (0.78) and multihop bridges worst (0.22). The plain lens finds bridges mid-pass in the active block and the MoE input.
   - Recipe for running the coda lens remotely: batch the prompt 1+R times, and in row r patch layer 17's pass-3 output with the visit's active block.
   - Pitfall: on message visits the real MoE input is the gated message stream, not `mlp.mix`.
   - Their leaderboard best is 0.739.
2. **[Leaderboard JSON](https://ndif-looped-lens-challenge.hf.space/api/leaderboard)**, NDIF. r8 u7 [eval]
   Every scored entry with per-dataset pass rates, runtime and the visits read. Dataset B has 90 questions, A and C have 100 each, and each dataset holds one family. This is the only ground truth on the hidden sets.
3. **[pranav-B21 fork, PR #1 to the challenge repo](https://github.com/ndif-team/looped-lens-challenge/pull/1)**, Pranav Belligundu, 2026-11-24. r8 u6 [eval]
   Agent notes (`findings.md`, `leaderboard.md`) from a sweep over 48 visits × 4 read streams × the last 12 positions, on a self-built 434-question dev set.
   - 0.90 on the practice set gave 0.660 on the hidden sets.
   - Calendar answers are read at `?`.
   - No readout at any position reads arithmetic intermediates (best 0.13).
   - Late in the network, the `final_input` mix fills with the next format token.
   - Some NDIF replicas split the model across two GPUs, so tensors can end up on different devices.
4. **[interpretune #1171: render-gated dev set, then a J-lens track](https://github.com/interpretune/interpretune/issues/1171)**, 2026-11-23. r9 u7 [bwd]
   - Gating WorkspaceBench's four `_st` banks on Inkling keeps 257 of 397 items. Multihop keeps 34 of 98 items under the plain render and 55 under the chat render.
   - Per-visit J-lenses fit locally (16 prompts, 63 minutes on 2× 32 GB GPUs) raise pass-3 hit@10 a little, but add nothing to the pooled judge score (0.797 → 0.792).
   - A neighbouring layer's map works as well as the visit's own map.
5. **[What a 26B looped transformer actually does inside its loop](https://drhb.github.io/blog/posts/looped-transformers/)**, DrHB, 2026-11. r9 u6 [fwd]
   A mechanistic study of Inkling 2 Mini and TML-d24-varloop.
   - Running the coda after each pass gives 7.5% (pass 1) and 90% (pass 3) on 40 one-word factual questions.
   - Which pass the model is on is stored along one direction of the block-3 message. Subtracting one mean-difference vector before pass 2 makes pass 2 act like the final pass (two-pass perplexity 18.6 → 10.5).
   - Layer 17's expert 124 takes 100% of tokens on passes 1-2 and 0.2% on pass 3.
   - Idea to test: remove that direction, then run the coda lens on pass-2 states.
6. **[interpretune #1177: training-free precision tools](https://github.com/interpretune/interpretune/issues/1177)**, 2026-11-23. r9 u6 [fwd]
   - Pooled readouts already name the gold for 93-98% of items, so the limit is precision against same-type rivals.
   - The pass-contrast lens and the same-type filter are both neutral or negative.
   - Centered unembedding cosine is only a weak signal of token type.
7. **[interpretune #1176: validating the readout proxy against LLM judges](https://github.com/interpretune/interpretune/issues/1176)**, 2026-11-23. r9 u6 [eval]
   - A "majority" proxy ranks configurations the same way gemma-3-12b and Claude judges do. A "strict" proxy does not.
   - Shuffled-readout and empty-readout controls show that the score comes from the readout.
   - The official rule (each layer votes for its highest-ranked named option) has since been published, so the thing to simulate locally is that exact rule.
8. **[gregm711 jlens-inkling SUMMARY.md](https://github.com/gregm711/alignment-research/blob/main/jlens-inkling/SUMMARY.md)**, 2026-11-21/23. r8 u5 [bwd]
   - J-lenses aimed at the output of 1-, 2- and 3-pass runs, plus message transplants. The median rank of the two-hop intermediate is 25 on pass 3 and 134 on pass 1, using a lens fit to the 1-pass run.
   - Transplanting the messages into pass 3 flips the answer on 33 of 42 two-hop pairs.
   - On pass 3, layers 7-11 read the intermediate together with the answer, often in several languages.
9. **[interpretune #1178: loop geometry and a dictionary shared across passes](https://github.com/interpretune/interpretune/issues/1178)**, 2026-11-23. r8 u5 [fwd]
   - The map from one pass to the next is identity plus a small, mostly nonlinear change, so passes are not rotations of each other.
   - Readouts restricted to the answer class are best at a coda MoE input: weekday, month and number items score 1.00 on basic.
   - The SAE feature lens adds nothing.
10. **[Inkling 2 Mini modeling code at the pinned transformers commit](https://github.com/huggingface/transformers/blob/e3a65e2c21abb9c25a03704f2f25852f9ad03a18/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py)**. r8 u6 [fwd]
    Details that are not in CLAUDE.md:
    - Each depth mix uses unit-RMS block states as both keys and values.
    - Logits are tanh-softcapped at 30. This changes probabilities and so KL targets, but not rankings.
    - Every sublayer output goes through a causal depthwise conv over the last 4 tokens, so a coda lens has to rerun over the context.
    - Layers 5, 11, 17 and 23 are full attention; the rest use sliding windows of 1024.
    - Attention has input-dependent sink logits.
11. **[interpretune #1179: training through Inkling locally with FSDP2](https://github.com/interpretune/interpretune/issues/1179)**, 2026-11-23. r7 u5 [bwd]
    - Dequantized bf16 copy (50 GB), FSDP2 with CPU offload on two 32 GB GPUs, about 85 GB of host RAM.
    - Stepping bf16 parameters in place lost the updates to rounding; float32 master copies fixed it.
    - Useful if we fit anything through the model on a Vast box.

## 2. Inkling 2 Mini: published lens artifacts

The challenge says submissions become public under MIT, so the code behind most of these should appear. The links between artifacts and leaderboard entries are by team name, upload time and matching visits.

1. **[Peterlurf/ink-lens](https://huggingface.co/Peterlurf/ink-lens)**, the #1 entry (0.817). r10 u9 [fwd]
   - Applies `logits = lm_head(alpha·norm(h) + B A rms(h) + b)` to the active block at visits 35 and 42-45.
   - Rank 256, fp16, 11.8 MB, initialized at the plain logit lens.
   - Fit on purpose-written prompts with the one-step answer or two-step intermediate as the target. The card gives no data size or loss.
   - Fitting needs gradients only through norm and lm_head, so harvested activations are enough.
2. **[rubinovitz/inkling2-looped-lens](https://huggingface.co/rubinovitz/inkling2-looped-lens)**, team best 0.760. r9 u7 [fwd]
   Includes a readable training script (`train_chat_qa_lens.py`):
   - Input: a learned mix of the RMS-normed active block and MoE input, plus block sums at some visits.
   - Map: full-rank residual affine, quantized to int8 so that 12 maps fit under 200 MB.
   - Target: KL to the model's distribution at the first reply token, on 1,600 QA prompts.
   - A per-visit mean log-prob prior is subtracted at weight 0.5.
   - The script's visits differ from the scored entry's, so this version may not be the one that scored 0.760.
3. **[BatuhanBiber/bbnet-inkling2-rlens-n100](https://huggingface.co/BatuhanBiber/bbnet-inkling2-rlens-n100)**, team BBNet, best 0.760. r8 u6 [bwd]
   Full-rank R-lens matrices for visits 35 and 42-46 (fp16, 64 MB), with no README. Also see `lukasz-staniszewski/inkling-2-mini-rlens` (visits 43-44, F32, 10 prompts; likely team lukxst, 0.747). Together these calibrate Jacobian-style lenses on this judge at about +0.10 over the starter.
4. **[boundedblunders/convergence-looped-lens-v3 to v5](https://huggingface.co/boundedblunders/convergence-looped-lens-v5)**, team convergence, best 0.759. r8 u6 [fwd]
   - Gated rank-128 translators at visits 43-47, fit by KL on reply-started prompts.
   - v4 adds a sparse mean-logit prior that is subtracted at read time.
   - v5 adds a position selector that uses only activations: if visit 47 puts more than 0.5 of its logit-lens mass on control tokens, a 4,609-parameter probe picks an earlier position.
   - The cards also list unusual read sites: the AttnRes merge output, and the attention output before the conv.
5. **[dariakryvosheieva/inkling-looped-lens-v1](https://huggingface.co/dariakryvosheieva/inkling-looped-lens-v1)**, #3 (0.790). r8 u5 [fwd]
   Undocumented low-rank maps (rank 64+128) from a 4×2304 input (several block states concatenated) at mid-loop visits 19-39, with names prefixed `coda_`. The design suggested by the names and shapes: map the block bank with a low-rank map, then run the coda. That reading is inference only.
6. **[serhii-honcharenko/inkling-2-mini-template-lens](https://huggingface.co/serhii-honcharenko/inkling-2-mini-template-lens)**, no matched score. r8 u5 [fwd]
   - Full-rank KL translators at 12 visits, fit on 100k TriviaQA and UltraChat prompts at the assistant header.
   - The readout is a 50/50 probability mix with the plain logit lens.
7. **[sdsadf/looped-lens-future](https://huggingface.co/sdsadf/looped-lens-future)**, unscored. r7 u5 [fwd]
   - Rank-128 maps at 7 late visits, trained to predict the content tokens the model later generates (its reasoning and answer).
   - A vocab mask keeps 56% of tokens as "content tokens".
8. **[macromackie/looped-lenses-inkling2-w25](https://huggingface.co/macromackie/looped-lenses-inkling2-w25)**, 0.726. r7 u5 [fwd]
   One SwiGLU translator shared across visits and conditioned on the read slot, plus a stored full-vocabulary "neutral prior" per visit (about 6 MB).
9. **[ajinkyamulay/inkling2-hb-svdomp-lens](https://huggingface.co/ajinkyamulay/inkling2-hb-svdomp-lens)**, unscored. r7 u4 [fwd]
   Undocumented rank-512 maps from 3-5 concatenated states at visits 24, 33, 35, 36 and 42-47 (118 MB).
10. **[Jac-Zac/null-space-inkling-loop-exit](https://huggingface.co/Jac-Zac/null-space-inkling-loop-exit-5ac735e1)**, 0.460. r8 u4 [fwd]
    A negative result: a forward-only loop-exit estimate (finite differences, rank 4) plus a coda replay at three mid-loop visits scored far below the starter.
11. **[BennoKrojer/looped-lens-latentlens-vocab](https://huggingface.co/BennoKrojer/looped-lens-latentlens-vocab)**, 0.311. r6 u2 [fwd]
    A negative result: a kNN readout against a bank of stored token states, 4.6 GB (far over the cap).

## 3. Papers

1. **[Jump to Conclusions: Short-Cutting Transformers with Linear Transformations](https://arxiv.org/abs/2303.09435)**, Yom Din, Karidi, Choshen, Geva, 2023. r6 u6 [fwd]
   A closed-form least-squares map from layer-l states to the final state, decoded through the model's head. It beats the logit lens at every layer on GPT-2 XL and BERT. It needs no gradients, so it can be fit from NDIF harvests. It is the cheapest fitted baseline and a warm start for a translator. Drop or standardize d_2027 before fitting, or it dominates the squared error.
2. **[LoRA-Lens: Low-Rank Lens for Scalable LLM Interpretability](https://www.esann.org/sites/default/files/proceedings/2026/ES2026-221.pdf)**, Trimigno, Lombardo, Cagnoni, ESANN 2026. r6 u6 [fwd]
   - Trained tuned-lens maps have low effective rank (under 3% of H).
   - A rank-H/32 residual update keeps per-layer KL close to the full tuned lens on OLMo, Qwen and Gemma up to 32B.
   - For Inkling that is rank 72, 0.66 MB per visit, and all 48 visits in 32 MB.
3. **[Residual Streams Read, Recurrent States Remember: The Global Workspace in Mamba Models](https://arxiv.org/abs/2609.32102)**, Wang & Reid, 2026-09. r6 u5 [fwd]
   Reading two carriers with separate lenses, unit-normalizing each transported vector and summing them beats either lens alone on 5 of 6 families (Mamba-2). The analog for us: combine the active block, the `final_input` mix and the MoE input at one visit. The gain may be small, since those three are correlated.
4. **[Attention Residuals](https://arxiv.org/abs/2603.15031)**, Kimi Team, 2026-03. r6 u5 [fwd]
   The architecture paper behind Inkling's residual design. It has no lens experiments.
   - The query is zero-initialized, so depth weights start uniform.
   - Per-head depth mixing hurt: "when a layer's output is relevant, it is relevant as a whole".
   - The closest thing to a residual stream is the softmax mix over the embedding, the completed blocks and the active block. A raw active block early in a block is only a partial sum.
5. **[Latent Chain-of-Thought? Decoding the Depth-Recurrent Transformer](https://arxiv.org/abs/2507.02199)**, Lu et al., 2025. r7 u4 [fwd]
   On Huginn (prelude, loop, coda), the logit lens reads recurrent blocks R1-R3 and gives junk at R4, while the coda lens reads R4 and gives junk at R1-R2. Readability depends on a block's position inside the loop, which is the same pattern Goodfire and E1 see on Inkling.
6. **[Monitoring latent reasoning in looped language models](https://arxiv.org/abs/2610.18127)**, Olszowiec et al., 2026-10. r6 u4 [eval]
   - On 8 looped LMs, 76-89% of tokens settle on their final top-1 at iteration 1.
   - A majority vote over iterations never beats the best single iteration. This is a warning against padding the vote with weak visits; the leader reads only 5.
7. **[When do stored facts become available in looped transformers?](https://arxiv.org/abs/2611.28808)**, Massoli et al., 2026-11. r6 u4 [fwd]
   - Small synthetic looped models. Under final-loop-only supervision, facts become readable only progressively across loops.
   - Identity-plus-rank-16/32/64 lenses match an unrestricted lens.
   - Bridge entities are decodable and causal, but the native head rarely ranks them first.
8. **[OmniLens: Interpreting Language Model Hidden States at Scale](https://arxiv.org/abs/2608.10260)**, Pettyjohn et al., 2026-08. r6 u4 [fwd]
   Low-rank tuned-lens translators trained directly at rank 64 land within 7% of full-rank KL. Truncating a full-rank translator to rank 64 is much worse. Subset-KL over the top-k vocabulary cuts memory, which matters for Inkling's 200k vocabulary.
9. **[MicroLens: Read, Trace, and Rewire the Residual Stream with Two Lenses](https://arxiv.org/abs/2611.13322)**, Zahedi, Zhu, Wu, 2026-11. r5 u5 [fwd]
   On Gemma-3-4B two-hop questions, the bridge is readable at the last token in a window (about 68-80% depth) before the answer takes over, and only for items the model does not answer by a memorized shortcut.
10. **[Linearity of Relation Decoding in Transformer LMs (attribute lens)](https://arxiv.org/abs/2308.09124)**, Hernandez et al., 2023. r5 u5 [eval]
    Most useful as a source of test items: [github.com/evandez/relations](https://github.com/evandez/relations) has `person_plays_pro_sport`, `landmark_in_country` and `person_plays_instrument`, with small closed answer sets for building same-type distractors.
11. **[A Unified View of Attention and Residual Sinks](https://arxiv.org/abs/2601.22966)**, Qiu et al. (Qwen), 2026-01. r5 u5 [fwd]
    Residual sinks are fixed large-activation dimensions that rescale the other components through the normalization, rather than carrying content. d_2027 looks like one. Two checks to run: is `llm.norm.weight[2027]` small, and does zeroing d_2027 before `llm.norm` leave the logit-lens top 10 unchanged?
12. **[Arithmetic in the Wild: Llama uses Base-10 Addition to Reason About Cyclic Concepts](https://arxiv.org/abs/2605.01148)**, Feucht et al. (Goodfire), 2026-05. r5 u4 [eval]
    "Six months after August" is first computed as 6+8=14, and only late (70-78% depth) is the sum mapped to a month. A visit that shows "14" casts no vote among month options. This may explain the failures on monthafter-07.
13. **[Sparse Readout Prism](https://arxiv.org/abs/2609.01936)**, He et al., 2026-09. r5 u4 [fwd]
    Refitting a J-lens or ridge translator on a different-language corpus flips the top token on 51-100% of prompts, mostly by changing the readout language. Digits and proper nouns are unaffected. Fit on a mixed-language corpus as a hedge for `multilingual_st`.
14. **[DoLa: Decoding by Contrasting Layers](https://arxiv.org/abs/2309.03883)**, Chuang et al., 2023. r5 u4 [fwd]
    A log-prob contrast between the final layer and an earlier layer, with a plausibility mask. Interpretune's state-difference contrast was negative on Inkling, and DoLa's masked log-prob version is different and untested here.
15. **[Balcony](https://arxiv.org/abs/2503.05005)**, Jamialahmadi et al., 2025. r5 u4 [fwd]
    One extra transformer layer per exit, trained by KL, reads early states far better than the raw head. The model's own coda already plays this role at no artifact cost.
16. **[Calibrate Before Use](https://arxiv.org/abs/2102.09690)**, Zhao et al., 2021. r4 u4 [fwd]
    The idea behind the "neutral prior" subtraction several entries use: estimate the readout on content-free input and subtract it.

Background, low priority: [Self-Supervised Early Exits](https://arxiv.org/abs/2407.21082) (entropy as a per-visit confidence filter), [Stages of Inference](https://arxiv.org/abs/2406.19384) (the "residual sharpening" in the last layers fits our visits 43-44 beating 47), [Entity lens](https://arxiv.org/abs/2610.27241), [Transformer Layers as Painters](https://arxiv.org/abs/2407.09298), [Surface Form Competition](https://arxiv.org/abs/2104.08315), [Typo neurons and heads](https://arxiv.org/abs/2502.19669), [Diminishing Returns of Early-Exit](https://arxiv.org/abs/2603.23701).

## 4. Blog posts

1. **[The J-lens offset is the model's token frequency: z-scoring helps](https://www.lesswrong.com/posts/Qe3jdphWCg9kny3e5/the-j-lens-offset-is-the-model-s-token-frequency-z-scoring)**, Ameya Panchal, 2026-09-17. r6 u6 [fwd]
   - Subtracting the mean lens score per token hurts intermediate readouts.
   - Z-scoring (subtract the mean, divide by the SD) helps at late layers: median two-hop rank 26.5 → 9 at L24 on Qwen3.5-4B.
   - The stats do not transfer across text domains, so estimate them on prompts in the eval style.
   - Cost is two vocab-sized vectors per visit. It is a cheap A/B test on any lens.
2. **[J-lens shouldn't target the final layer by default](https://www.lesswrong.com/posts/Adb55vLqt33LEyBfz/j-lens-shouldn-t-target-the-final-layer-by-default)**, Kaley Brauer, 2026-09-25. r6 u5 [eval]
   - On DeepSeek-V3, a lens that targets the final layer inherits one direction the last block amplifies about 12×, which makes 46% of half-depth readouts majority-Chinese.
   - The eval lesson: compare gold against same-type wrong answers, because a lens that lifts a whole class (all numbers) gains nothing under our vote.
3. **[The Chain Lens [interim]](https://www.lesswrong.com/posts/Nr6fksEqqxNpdz6rk/the-chain-lens-interim)**, vgel & Raymond Douglas, 2026-11-11. r6 u5 [fwd]
   - On WorkspaceBench (Qwen3.6-27B), the tuned lens beats the J-lens on typo (0.85 vs 0.65) and basic readout (0.92 vs 0.88).
   - Contrastive scoring against a mean-state prior was their biggest refinement.
   - Inkling's config has an `mtp_config`; whether NDIF exposes the MTP head is unchecked.
4. **[J-lens preferentially reads from coordinate-aligned subspaces](https://www.lesswrong.com/posts/SH7AnKDAiFFsNDWkq/j-lens-preferentially-reads-from-coordinate-aligned)**, Caleb Briggs, 2026-11-05. r5 u4 [fwd]
   On Gemma-4-31B, a few coordinate-aligned subspaces with tiny norm weights dominate the J-lens readout and can hide the intended latent. It is an analogy for d_2027 and suggests zeroing or mean-replacing that coordinate as an A/B test.
5. **[Fact Finding, post 1](https://www.lesswrong.com/posts/iGuwZTHWb6DFY3sKB/fact-finding-attempting-to-reverse-engineer-factual-recall)**, Nanda et al., 2023. r5 u3 [bg]
   Athlete→sport is looked up at the name's last token, and only later moved to the final token. A 5-class probe gives a local upper bound when a lens misses.

## 5. MATS Slack threads (mats-program)

1. **[WorkspaceBench fed BPE mojibake to judges](https://mats-program.slack.com/archives/C0B8GR0BPHR/p1793133415691019?thread_ts=1793133415.691019&cid=C0B8GR0BPHR)**, #ext-metamodels-chatter, Theia Vogel (ACS), reply from Camila Blank, 2026-10-27. r5 u6 [eval]
   - Non-ASCII tokens reached judges and regex scorers as byte-alphabet strings.
   - Decoding with `tok.decode([id])` raised J-lens arithmetic_intermediates from 0.00 to 0.17.
   - Chinese numerals shown as mojibake were judged to state no value.
   - Bears on our output strings and on our local judge.
2. **[Activation readers: agreement and non-workspace (Google Doc)](https://docs.google.com/document/d/1JoODDFeXEsmjsczO27P3X5dasxAmxSH6lZBfmosryNE)**, Guiv Farmanfarmaian & Suraj Prasad, 2026-10-12, linked from Slack. r5 u5 [eval]
   - Readers that win 85-94% of two-candidate items score 12-21% with eight candidates (chance is 12.5%).
   - Counting a hit at any of 11 layers inflates scores by 0.08-0.22.
   - A text-only model given only the prompt scores 0.89 on WorkspaceBench.
   - Score local tests with 5 options and the real vote.
3. **[J-lenses fit on different corpora converge to different matrices but score the same](https://mats-program.slack.com/archives/C0C4TBYA89G/p1791806936815219)**, #neel-exploration-12-research-findings, Alexei Dontsov (replies from Clément Dumas and Neel Nanda), 2026-10-12/14. r5 u4 [bwd]
   - Fitting a late layer to 10% error takes about 30 prompts; early layers take hundreds.
   - The exception to "score the same": chat-fit lenses on Gemma do badly on typo, so keep web text in the fitting mix.
4. **[One J-lens fit at ~70% depth, applied at every layer](https://mats-program.slack.com/archives/C0B82BAETNZ/p1791410252903999?thread_ts=1791056686.078429&cid=C0B82BAETNZ)**, #ef-celeste-notebook, Celeste De Schamphelaere, Kola, Neel Nanda, 2026-10-03. r5 u3 [bwd]
   This extends the Tasklist item. Kola found that one lens fit at layer 45 and used everywhere beats Celeste's average, and the gains stack with J++ (+5.9% J++, +6.3% R-lens, typo excluded). Keeping only the top 5 SVD directions made things worse. For us, the test it suggests is reusing a translator fit at visits 43-45 at other visits.
5. **[J++ gain from fitting only at preposition-like positions](https://mats-program.slack.com/archives/C0B82BAETNZ/p1792139982703899)**, #ef-celeste-notebook, Celeste De Schamphelaere, 2026-10-16. r5 u3 [bwd]
   Fitting only at positions whose token is a function word (of, in, on, at, for, …) recovers the J++ gain, and it also helps the affine O-lens. The numbers are only in an image.
6. **[Hybrid template lens thread](https://mats-program.slack.com/archives/C0B9UQLK5NX/p1784533998197159?thread_ts=1784533998.197159&cid=C0B9UQLK5NX)**, #research-log-o-lens, Camila Blank, agam, Jack Lindsey, 2026-07-20. r4 u3 [bwd]
   - A Jacobian followed by template-vector scoring lost to the plain template lens.
   - When a lens skips to the output, the intermediate is usually a close second.

Unverified Slack items (found by searchers, not opened by a verifier):
- [Jack Lindsey: the tuned lens is bad at intermediate steps, the template lens is good](https://mats-program.slack.com/archives/C0B9UQLK5NX/p1792612832084199?thread_ts=1792597251.875879&cid=C0B9UQLK5NX), #research-log-o-lens. He argues that "what can be reconstructed from future text" differs from "what best predicts future text". It fits the evidence that KL-to-output translators lift distractors.
- [WorkspaceBench eval updates: harder distractors, a summarizer step, an anti-text-inversion subset; GPT Luna as a cheap judge](https://mats-program.slack.com/archives/C0B9UQLK5NX/p1794269435715829?thread_ts=1794269435.715829&cid=C0B9UQLK5NX), #research-log-o-lens, Camila Blank. E1 records the leaderboard judge as gpt-6-luna.
- [WorkspaceBench announcement thread](https://mats-program.slack.com/archives/C0B9UQLK5NX/p1787119060514409?thread_ts=1787119060.514409&cid=C0B9UQLK5NX), in which danmossing reports that the multiple-choice judge credited near-misses that were not among the options.
- [Text inversion solves much of WorkspaceBench](https://mats-program.slack.com/archives/C0B82BAETNZ/p1792549232721289), #ef-celeste-notebook.
- [H-Lens: a read-time Hessian term for J/R/J++ lenses (Google Doc)](https://docs.google.com/document/d/1ZNh1DpWP8Y7UiuwF0k-kon9WAERU04WZFDnntqMt6U0/edit), Nick Rui & Nicole Ma. It needs backward passes at read time, so it does not run on untrusted NDIF.
- [Neel asks for an O-lens on Inkling](https://mats-program.slack.com/archives/C0B9UQLK5NX/p1795380103466499?thread_ts=1795380103.466499&cid=C0B9UQLK5NX), #research-log-o-lens, 2026-11-22. Camila: "pretty sure agam already did!" No Inkling O-lens is public yet.
- [Challenge announcement in #ext-metamodels-chatter](https://mats-program.slack.com/archives/C0B8GR0BPHR/p1795464148344869?thread_ts=1795464148.344869&cid=C0B8GR0BPHR): opinions only (josh: the block-sum residual matters more than the looping).
- [Jack Lindsey on grading at a fixed token position](https://mats-program.slack.com/archives/C0B9UQLK5NX/p1792994732222929?thread_ts=1792993341.822639&cid=C0B9UQLK5NX), #research-log-o-lens.

## 6. Other repos and artifacts

- **[lbarazza/looped-jlens](https://huggingface.co/lbarazza/looped-jlens)** (verified). r6 u4 [bwd] Per-loop-end J-lenses and tuned lenses for Ouro, Dory and Huginn. On Ouro-1.4B the tuned lens beats the logit lens mid-loop (0.54 vs 0.11 top-1 agreement), and they tie at loop ends.
- [agu18dec/mOre-lenses, dory-4b](https://huggingface.co/agu18dec/mOre-lenses/tree/main/dory-4b) (unverified). The only O-lens on a looped model from the MATS group. agam found no significant uplift from looping, and same-block states on passes 2-4 are nearly identical.
- [orbita2d/filler_jlens](https://github.com/orbita2d/filler_jlens) (unverified). J-lens and logit-lens readouts on DeepSeek V4 Flash, with several ways of collapsing its multi-stream (hyper-connection) residual into one vector. It is the closest analog to choosing which Inkling stream to read.
- [sky-is-green/inkling2-loop-forensics](https://github.com/sky-is-green/inkling2-loop-forensics) (unverified). Ablations of Inkling's message gates, block-read queries and pass count, on GGUF weights.
- [AARONKANG04/quantization-interpretability](https://github.com/AARONKANG04/quantization-interpretability) (unverified). Damage from NVFP4 vs FP8 measured with tuned-lens divergence on Gemma 3 4B.

## 7. Unverified papers that may be worth a look

These were found by the searchers but not opened by a verifier, so the IDs and claims are unchecked.

- [Short Horizons and Sparse Concepts: a Mathematical View of the Readout in the J-lens](https://arxiv.org/abs/2608.25347). For Gaussian inputs, the mean Jacobian equals the least-squares slope. A verifier checked this one theorem while verifying Jump to Conclusions.
- [Hopping Too Late](https://arxiv.org/abs/2406.12775). In two-hop queries the bridge resolves at the last token in mid-upper layers.
- [Layer-Order Inversion](https://arxiv.org/abs/2601.03542). The answer can become decodable before the bridge.
- [Outlier dimensions favor frequent tokens](https://arxiv.org/abs/2503.21718).
- [Contrastive Projection: differencing logit lenses](https://arxiv.org/abs/2609.09902). Subtract a style-matched baseline state before projecting.
- [ARLoop: open looped transformers with attention residuals](https://arxiv.org/abs/2611.05234). The closest public analog to Inkling's design, at 0.6-1.2B.
- [When does routing become interpretable? Causal probes on Block AttnRes](https://arxiv.org/abs/2606.13168).
- [A Mechanistic Analysis of Looped Reasoning LMs](https://arxiv.org/abs/2604.11791). Each layer in the loop converges to its own fixed point.
- [Copied, Mixed or Computed? Minimal pairs for latent intermediates](https://arxiv.org/abs/2610.28498). Controls for readouts that are just copies of prompt tokens.
- [LoopCD: contrastive decoding against an earlier loop](https://arxiv.org/abs/2610.02185).
- [Cross-loop query handoff in Ouro](https://arxiv.org/abs/2610.34639).
- [J-Lens: a failed replication on GPT-2](https://www.lesswrong.com/posts/tgn3pD2gLpZvepkWk/j-lens-a-failed-replication-on-gpt-2). Massive-activation dimensions dominate the fitted lens.
- [a recurrent llm is quite easy to interpret but complex to steer](https://www.lesswrong.com/posts/rzcJMpnehFBD686gj/a-recurrent-llm-is-quite-easy-to-interpret-but-very-hard-to). Ouro-1.4B-Thinking.
- Classics, all r5-6 u4-5: [Patchscopes](https://arxiv.org/abs/2401.06102) (negative on Inkling per interpretune), [Future Lens](https://arxiv.org/abs/2311.04897), [Do Llamas Work in English?](https://arxiv.org/abs/2402.10588), [TwoHopFact](https://arxiv.org/abs/2402.16837), [Not All LM Features Are Linear](https://arxiv.org/abs/2405.14860) (circular days and months), [Arithmetic Without Algorithms](https://arxiv.org/abs/2410.21272), [Dissecting Recall of Factual Associations](https://arxiv.org/abs/2304.14767), [Massive Activations](https://arxiv.org/abs/2402.17762), [Rogue Dimensions](https://arxiv.org/abs/2109.04404), [Huginn](https://arxiv.org/abs/2502.05171), [Ouro](https://arxiv.org/abs/2510.25741).

## 8. Gaps nobody filled

- No paper trains a lens on intermediate-entity labels instead of KL to the output. This exists only in challenge artifacts (Ink Lens).
- No study of ensembling or voting lens readouts across layers in LLMs was found.
- Nothing outside WorkspaceBench threads and interpretune #1176 covers how LLM judges read top-k token lists (duplicate surface forms, subword fragments, translations, ordering).
- What untrusted NDIF allows inside a trace (custom torch modules, or tensor ops only) is undocumented. The limits are server-side.
- No lens work extrapolates states across passes (reading a pass-3 state from passes 1-2).
- The judge's prompt is unpublished. The scoring rule is in the challenge README.
