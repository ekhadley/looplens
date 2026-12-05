"""Read one dataset of questions on NDIF with lenses trained on labels, one lens per kind of prompt.

The leaderboard starts this file once per dataset, with these environment variables set:

    DATASET_NAME   the dataset's name
    DATASET_PATH   a directory holding questions.jsonl, the questions to read (see questions.py)
    OUTPUT_DIR     where readouts.jsonl goes
    MODEL_ID       the model being read
    NDIF_API_KEY, NDIF_HOST, HF_TOKEN   your credentials; nnsight and huggingface_hub read them

One token position is read per question. A chat prompt ends where the model's reply starts (<|message_model|>); the token that opens
the reply's text (<|content_text|>) is appended and read, since that is where the model is about to write its answer. Plain text that
ends where spaced text would have a space next (its last token starts with a space, or is one of . , : ; ? !) gets that space appended,
token 220 (' '), and is read there, as the model would be about to write the next word; other plain text (ending in 220 already, in a
newline, mid-word, or in a symbol such as '=') is read at its last token. The appended token is read in place of the last token, never
beside it.

Two lenses share one form, unembed(alpha * norm(h) + B A rms(h) + b), each trained to name a different thing:
    gen   the answer to a one-step question, or the fact a two-step sentence needs on the way to its answer
    a2    the value of the first step of a two-step sum
A linear gate on the state entering visit GATE_VISIT says whether the prompt is a two-step sum; those are read with a2 and every
other prompt with gen. Each question reports at most eight of the 48 layer visits (ROUTES).
"""

import os

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

import lenses
import questions

MODEL_ID = os.environ["MODEL_ID"]
WEIGHTS = ("eekay/looplens-sup", "v2-bd-routed/lens.safetensors")  # keys <lens>.v<visit>.A, .B, .b, .alpha for each lens and visit below, and gate.W, gate.c
HF_TOKEN = os.environ["HF_TOKEN"]  # read here: the session block below runs on NDIF, which has no such variable. The repository is private.

# What each kind of prompt is read with: (lens, the layer visits reported). The model has 24 layers, but layers 6-17 run three times per
# forward pass, so a token passes through 48 visits, numbered 0-47 in the order they run (lenses.visit_address). The visits were chosen
# on kinds of question held out of the lenses' training.
ROUTES = {"chat": ("gen", [44, 45, 46, 47]), "plain": ("gen", [12, 24, 36, 43, 44, 45, 46, 47]), "sum": ("a2", [42, 43, 44, 45, 46, 47])}
READ = {name: sorted({v for lens, visits in ROUTES.values() if lens == name for v in visits}) for name in ("gen", "a2")}  # the visits each lens is applied at
VISITS = sorted({v for visits in READ.values() for v in visits})  # every visit read, in the order the model runs them
GATE_VISIT, GATE_SUM = 44, 1  # the visit whose state the gate reads, and the gate's index for a two-step sum
TOP = 10  # tokens reported per visit
QUESTIONS_PER_REQUEST = 25  # one NDIF request runs this many forward passes, and fetches the weights once

assert len(VISITS) <= questions.MAX_LAYERS and GATE_VISIT in VISITS, VISITS

nnsight.register(lenses)  # the lens functions run on NDIF, so they are shipped with each request
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
REPLY, TEXT = (tokenizer.convert_tokens_to_ids(x) for x in ("<|message_model|>", "<|content_text|>"))
SPACE = 220  # ' '
PUNCT = (".", ",", ":", ";", "?", "!")

def read_ids(ids):
    """The token ids the model runs on: the prompt, plus the one token appended to it, if any. The last of them is the position read."""
    if ids[-1] == REPLY:
        return ids + [TEXT]
    last = tokenizer.decode([ids[-1]])
    return ids + [SPACE] if ids[-1] != SPACE and ((last[:1] == " " and last.strip()) or last in PUNCT) else ids
items = questions.load(tokenizer)
model = TransformersModel(MODEL_ID)
addresses = [lenses.visit_address(model.config.text_config, visit) for visit in VISITS]  # each visit as (layer, which of that layer's runs)

readouts = {}
for start in range(0, len(items), QUESTIONS_PER_REQUEST):
    batch = items[start : start + QUESTIONS_PER_REQUEST]
    chat = [item.ids[-1] == REPLY for item in batch]
    inputs = [torch.tensor([read_ids(item.ids)]) for item in batch]  # the one position read is the last token of these

    # One request: everything in this block runs on NDIF, one forward pass per question. Only token ids and the gate's answer come back.
    best = []
    with model.session(remote=True):
        weights = lenses.fetch(*WEIGHTS, token=HF_TOKEN)
        for ids in inputs:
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
            best.append((per_visit, kind))
        nnsight.save(best)

    for item, c, (per_visit, kind) in zip(batch, chat, best):
        name, visits = ROUTES["sum" if kind == GATE_SUM else "chat" if c else "plain"]
        readouts[item.id] = [{"layer": visit, "tokens": questions.token_strings(tokenizer, per_visit[name, visit].tolist())} for visit in visits]
    print(f"{questions.DATASET}: read {min(start + QUESTIONS_PER_REQUEST, len(items))} of {len(items)} questions", flush=True)

questions.write(items, readouts)
print(f"{questions.DATASET}: wrote {len(readouts)} questions")
