"""Read one dataset of questions on NDIF with lenses trained on labels, one lens per kind of prompt.

The leaderboard starts this file once per dataset, with these environment variables set:

    DATASET_NAME   the dataset's name
    DATASET_PATH   a directory holding questions.jsonl, the questions to read (see questions.py)
    OUTPUT_DIR     where readouts.jsonl goes
    MODEL_ID       the model being read
    NDIF_API_KEY, NDIF_HOST, HF_TOKEN   your credentials; nnsight and huggingface_hub read them

One token position is read per question. A chat prompt ends where the model's reply starts (<|message_model|>); the token that opens
the reply's text (<|content_text|>) is appended and read, since that is where the model is about to write its answer. Plain text is
read at its last token.

Three kinds of reader, each trained to name a different thing:
    gen   unembed(alpha * norm(h) + B A rms(h) + b) on the state h entering a visit: the answer to a one-step question, or the fact a
          two-step sentence needs on the way to its answer
    a2    the same form: the value of the first step of a two-step sum (trained on one-digit to two-digit operands in 14 shapes, E31)
    rs    a restart reader: a trained edit of the state entering its visit at the read position (lenses.restart), after which the
          model's own later layers run on from the edited state; the readout is the model's final output. Trained on two-step
          sentences to name the fact on the way. It runs the model's later layers, so its output also depends on the other positions
          and on the earlier blocks of the read position, not only on the edited state.
A linear gate on the state entering visit GATE_VISIT says whether the prompt is a two-step sum; those are read with a2. Chat prompts
are read with gen, other plain text with gen and rs (ROUTES). Each question reports at most ten of the 48 layer visits.

Two forward passes per plain-text question: one on the prompt, which the gate and the gen and a2 readers read, and one on copies of
the prompt, copy j edited at the j-th restart visit, whose final outputs are the rs readouts. Chat prompts take the first pass only.
"""

import os

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

import lenses
import questions

MODEL_ID = os.environ["MODEL_ID"]
WEIGHTS = ("eekay/looplens-sup", "v4/lens.safetensors")  # keys <lens>.v<visit>.A, .B, .b, .alpha for gen and a2, rs.v<visit>.X, .Y, .z, and gate.W, gate.c
HF_TOKEN = os.environ["HF_TOKEN"]  # read here: the session block below runs on NDIF, which has no such variable. The repository is private.

# What each kind of prompt is read with: (reader, layer visit) per readout. The model has 24 layers, but layers 6-17 run three times per
# forward pass, so a token passes through 48 visits, numbered 0-47 in the order they run (lenses.visit_address). The plain-text route was
# chosen on the dev split of our local test set among ten lineups of gen and rs lines (E28); the chat and sum routes are the v2 entry's.
ROUTES = {
    "chat": [("gen", 44), ("gen", 45), ("gen", 46), ("gen", 47)],
    "plain": [("gen", 12), ("gen", 24), ("gen", 36), ("rs", 37), ("rs", 38), ("rs", 39), ("rs", 40), ("gen", 44), ("gen", 45), ("gen", 46)],
    "sum": [("a2", 42), ("a2", 43), ("a2", 44), ("a2", 45), ("a2", 46), ("a2", 47)],
}
READ = {name: sorted({v for route in ROUTES.values() for lens, v in route if lens == name}) for name in ("gen", "a2")}  # the visits each lens is applied at in the first pass
VISITS = sorted({v for visits in READ.values() for v in visits})  # every visit the first pass reads, in the order the model runs them
RESTART = sorted({v for lens, v in ROUTES["plain"] if lens == "rs"})  # the restart visits, one copy of the prompt each in the second pass
GATE_VISIT, GATE_SUM = 44, 1  # the visit whose state the gate reads, and the gate's index for a two-step sum
TOP = 10  # tokens reported per visit
QUESTIONS_PER_REQUEST = 25  # one NDIF request runs this many questions, and fetches the weights once

assert GATE_VISIT in VISITS and all(len({v for _, v in route} | {GATE_VISIT}) <= questions.MAX_LAYERS for route in ROUTES.values()), ROUTES
assert all(len({v for _, v in route}) == len(route) for route in ROUTES.values()), "one readout per visit"

nnsight.register(lenses)  # the lens functions run on NDIF, so they are shipped with each request
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
REPLY, TEXT = (tokenizer.convert_tokens_to_ids(x) for x in ("<|message_model|>", "<|content_text|>"))
items = questions.load(tokenizer)
model = TransformersModel(MODEL_ID, task="image-text-to-text")  # this task gives model.output.logits, the model's final output, which the rs readouts are
addresses = [lenses.visit_address(model.config.text_config, visit) for visit in VISITS]  # each visit as (layer, which of that layer's runs)
edit_addresses = [lenses.visit_address(model.config.text_config, visit - 1) for visit in RESTART]  # the output of visit v - 1 is the state entering v

readouts = {}
for start in range(0, len(items), QUESTIONS_PER_REQUEST):
    batch = items[start : start + QUESTIONS_PER_REQUEST]
    chat = [item.ids[-1] == REPLY for item in batch]
    inputs = [torch.tensor([item.ids + [TEXT] * c]) for item, c in zip(batch, chat)]  # the one position read is the last token of these

    # One request: everything in this block runs on NDIF. Only token ids and the gate's answer come back.
    best = []
    with model.session(remote=True):
        weights = lenses.fetch(*WEIGHTS, token=HF_TOKEN)
        for ids, c in zip(inputs, chat):
            with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                per_visit, kind = {}, None
                for (layer, run), visit in zip(addresses, VISITS):
                    # A looped layer runs three times in this one forward pass; tracer.iter picks which of its runs the next read is taken from.
                    for _ in tracer.iter[run]:
                        h = lenses.layers(model)[layer].input[0, -1]  # the state entering the visit at the last token: [hidden]
                        if visit == GATE_VISIT:
                            kind = lenses.gate(h, {k: weights[f"gate.{k}"] for k in ("W", "c")})
                        for name, visits in READ.items():
                            if visit in visits:
                                scores = lenses.sup_lens(model, h, {k: weights[f"{name}.v{visit}.{k}"] for k in ("A", "B", "b", "alpha")})
                                per_visit[name, visit] = scores.float().topk(TOP).indices.cpu()
            restart_top = None
            if not c and RESTART:  # the second pass, for plain text: copy j of the prompt is edited at RESTART[j] and the rest of the model runs on
                copies = ids.repeat(len(RESTART), 1)
                with model.trace({"input_ids": copies, "attention_mask": torch.ones_like(copies)}) as tracer:
                    for j, ((layer, run), visit) in enumerate(zip(edit_addresses, RESTART)):
                        for _ in tracer.iter[run]:
                            out = lenses.layers(model)[layer].output
                            out[j, -1] = lenses.restart(out[j, -1], {k: weights[f"rs.v{visit}.{k}"] for k in ("X", "Y", "z")})
                    restart_top = model.output.logits[:, -1].float().topk(TOP).indices.cpu()
            best.append((per_visit, kind, restart_top))
        nnsight.save(best)

    for item, c, (per_visit, kind, restart_top) in zip(batch, chat, best):
        route = ROUTES["sum" if kind == GATE_SUM else "chat" if c else "plain"]
        lines = [(visit, restart_top[RESTART.index(visit)] if lens == "rs" else per_visit[lens, visit]) for lens, visit in sorted(route, key=lambda x: x[1])]
        readouts[item.id] = [{"layer": visit, "tokens": questions.token_strings(tokenizer, top.tolist())} for visit, top in lines]
    print(f"{questions.DATASET}: read {min(start + QUESTIONS_PER_REQUEST, len(items))} of {len(items)} questions", flush=True)

questions.write(items, readouts)
print(f"{questions.DATASET}: wrote {len(readouts)} questions")
