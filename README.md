# Looped Lens Challenge

### Literature
- Papers in ./lit

### Links
- [The Looped Lens Challenge](https://ndif.us/looped-lens-challenge/)
    - [registration form](https://docs.google.com/forms/d/e/1FAIpQLScLnePt_AZcgnfxf5q_0TG4jX7amf09Qiv1ZrUBqEMRyaz4YQ/viewform)
- [Introducing Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/)
    - [Model Card](https://thinkingmachines.ai/model-card/inkling-2-mini/)
    - [Hugging Face Model Page](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- [NDIF Inkling 2 Mini starter](https://nnsight.net/blog/2026/11/20/opening-the-box-of-inkling-2-mini-using-nnsight-ndif/)
- [Goodfire investigation](https://www.goodfire.com/research/interpreting-inkling-2-mini/)
- Lens training reference code
    - Single-token lenses
        - [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens): the official J-lens fitting code.
        - [camilablank/workspace-lenses](https://huggingface.co/camilablank/workspace-lenses): J-lens and R-lens pairs for eight models. The README has the R-lens recipe, including the MoE rules. The R-lens fitting code itself is not public.
        - [koayon/jpp-lenses](https://huggingface.co/koayon/jpp-lenses): J++ lenses. The README has the fitting recipe. It links code at [koayon/jpp_lens](https://github.com/koayon/jpp_lens), which returned 404 on 2026-11-24.
        - [camilablank/template-lens](https://github.com/camilablank/template-lens): full build code for the template lens, which needs forward passes only.
    - Multi-token lenses (a fine-tuned copy of the model decodes the activation)
        - [agu18dec/olens_draft](https://github.com/agu18dec/olens_draft): the full O-lens pipeline on Qwen3.6-27B, with runbooks in `docs/`. Data and checkpoints are in [agu18dec/local-workspace](https://huggingface.co/datasets/agu18dec/local-workspace), and O-lenses for 14 models, including the looped Dory-4B, are in [agu18dec/mOre-lenses](https://huggingface.co/agu18dec/mOre-lenses).
        - [ceselder/olens-1layer](https://github.com/ceselder/olens-1layer): small O-lens readers and closed-form affine reconstructors, with a decision log in `notes/DESIGN.md`.
        - [ceselder/skip-lens](https://github.com/ceselder/skip-lens): a reader trained to reproduce the model's own continuation from a late-layer activation.
        - [ceselder/modulation-lens](https://github.com/ceselder/modulation-lens): a four-bullet reader at layer 42.
        - [ceselder/maem](https://github.com/ceselder/maem): an activation-to-text inverter trained with LoRA SFT and RL.
        - [ceselder/nanoNLA](https://github.com/ceselder/nanoNLA) and [asherps/EasyNLA](https://github.com/asherps/EasyNLA): minimal NLA training code.
        - [ceselder/vllm-metamodels](https://github.com/ceselder/vllm-metamodels): a vllm-lens fork for fast activation injection when serving these readers.

### To do
- [ ] Build a much larger local test set than the 10 practice questions, so that fewer leaderboard submissions are needed.
    - Same row format as the practice set (`prompt`, `model_input`, `read_position`, `read_token`, `intermediate`, `options`, `task_type`, `rules`), so `score` in `play.py` runs on it unchanged.
    - More of the kinds the practice set has: athlete→sport, landmark→country, musician→instrument, one-step arithmetic, day before/after, month after.
    - Guesses at the kinds the hidden datasets measure that the practice set lacks. Read the [workspace-bench](https://github.com/camila-blank/workspace-bench) families under `evals/` and pick the likely ones. Its single-token families are `basic_readout_st`, `multihop_st`, `multilingual_st` and `typo_st`. The challenge README says some scored questions have an intermediate that is not the model's answer (for example the bridge entity of a two-hop fact).
    - Each question needs four distractor options of the same type as the gold one.
- [ ] Get trusted access on my NDIF key. Untrusted requests cannot read parameter weights or run backward passes, which fitting a Jacobian lens on NDIF needs.

### Misc
- Use this tool for converting papers to markdown, for adding them to the lit stash here: https://arxiv2md.org/
