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

Two kinds of reader, each trained to name a different thing, both of the form unembed(alpha * norm(h) + B A rms(h) + b) on the state h
entering a visit at the read position:
    gen   the answer to a one-step question, or the fact a two-step sentence needs on the way to its answer
    a2    the value of the first step of a two-step sum (trained on one-digit to two-digit operands in 14 shapes, E31)
A linear gate on the state entering visit GATE_VISIT says whether the prompt is a two-step sum; those are read with a2, every other
prompt with gen (ROUTES). Each question reports at most ten of the 48 layer visits. One forward pass per question; each readout is a
function of the one state it reads.
"""

import os

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

import lenses
import questions

MODEL_ID = os.environ["MODEL_ID"]
WEIGHTS = ("eekay/looplens-sup", "v4/lens.safetensors")  # keys <lens>.v<visit>.A, .B, .b, .alpha for gen and a2, and gate.W, gate.c
HF_TOKEN = os.environ["HF_TOKEN"]  # read here: the session block below runs on NDIF, which has no such variable. The repository is private.

# What each kind of prompt is read with: (reader, layer visit) per readout. The model has 24 layers, but layers 6-17 run three times per
# forward pass, so a token passes through 48 visits, numbered 0-47 in the order they run (lenses.visit_address). The chat and plain-text
# routes are the v2 entry's (E20); the sum route is E31's lens at the v2 entry's visits.
ROUTES = {
    "chat": [("gen", 44), ("gen", 45), ("gen", 46), ("gen", 47)],
    "plain": [("gen", 12), ("gen", 24), ("gen", 36), ("gen", 43), ("gen", 44), ("gen", 45), ("gen", 46), ("gen", 47)],
    "sum": [("a2", 42), ("a2", 43), ("a2", 44), ("a2", 45), ("a2", 46), ("a2", 47)],
}
READ = {name: sorted({v for route in ROUTES.values() for lens, v in route if lens == name}) for name in ("gen", "a2")}  # the visits each lens is applied at
VISITS = sorted({v for visits in READ.values() for v in visits})  # every visit read, in the order the model runs them
GATE_VISIT, GATE_SUM = 44, 1  # the visit whose state the gate reads, and the gate's index for a two-step sum
TOP = 10  # tokens reported per visit
QUESTIONS_PER_REQUEST = 100  # one NDIF request runs this many questions, and fetches the weights once: a whole scored dataset (90 or 100), since each request waits in NDIF's queue afresh

assert GATE_VISIT in VISITS and all(len({v for _, v in route} | {GATE_VISIT}) <= questions.MAX_LAYERS for route in ROUTES.values()), ROUTES
assert all(len({v for _, v in route}) == len(route) for route in ROUTES.values()), "one readout per visit"

nnsight.register(lenses)  # the lens functions run on NDIF, so they are shipped with each request
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
REPLY, TEXT = (tokenizer.convert_tokens_to_ids(x) for x in ("<|message_model|>", "<|content_text|>"))
items = questions.load(tokenizer)
model = TransformersModel(MODEL_ID, task="image-text-to-text")
addresses = [lenses.visit_address(model.config.text_config, visit) for visit in VISITS]  # each visit as (layer, which of that layer's runs)

readouts = {}
for start in range(0, len(items), QUESTIONS_PER_REQUEST):
    batch = items[start : start + QUESTIONS_PER_REQUEST]
    chat = [item.ids[-1] == REPLY for item in batch]
    inputs = [torch.tensor([item.ids + [TEXT] * c]) for item, c in zip(batch, chat)]  # the one position read is the last token of these

    # One request: everything in the session block runs on NDIF. Only token ids and the gate's answer come back.
    # A request that fails is sent once more, since an NDIF request can fail for reasons that are not the questions'. A second failure stops the run.
    # One question cannot be guarded on its own: a try/except around a trace inside the session breaks the whole request on NDIF.
    for attempt in (1, 2):
        best = []
        try:
            with model.session(remote=True):
                weights = lenses.fetch(*WEIGHTS, token=HF_TOKEN)
                for ids in inputs:
                    # logits_to_keep=1: the model computes its output logits at the last position only (none are read here), which keeps a long prompt in GPU memory
                    with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}, logits_to_keep=1) as tracer:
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
            break
        except Exception as error:
            print(f"{questions.DATASET}: REQUEST FAILED, attempt {attempt} of 2, questions {start + 1} to {start + len(batch)}: {type(error).__name__}: {str(error)[-1500:]}", flush=True)
            if attempt == 2:
                raise

    for item, c, (per_visit, kind) in zip(batch, chat, best):
        route = ROUTES["sum" if kind == GATE_SUM else "chat" if c else "plain"]
        readouts[item.id] = [{"layer": visit, "tokens": questions.token_strings(tokenizer, per_visit[lens, visit].tolist())} for lens, visit in sorted(route, key=lambda x: x[1])]
    print(f"{questions.DATASET}: read {min(start + QUESTIONS_PER_REQUEST, len(items))} of {len(items)} questions", flush=True)

questions.write(items, readouts)
print(f"{questions.DATASET}: wrote {len(readouts)} questions")
