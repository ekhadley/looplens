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
    rsg   a restart reader: a trained edit of the state entering its visit at the read position (lenses.restart), after which the
          model's own later layers run on from the edited state; the readout is the model's final output. Trained on every kind of
          prompt at once (two-step sentences, two-step sums in symbols, words and chat, one-step questions, typos, other languages, E55)
          to name the hidden intermediate, or the answer where there is none. It runs the model's later layers, so its output also
          depends on the other positions and on the earlier blocks of the read position, not only on the edited state.
Under VARIANT "A" a linear gate on the state entering visit GATE_VISIT says whether the prompt is a two-step sum; those are read with
rsg and a2. Under VARIANT "B" there is no sum route. Other chat prompts are read with gen, other plain text with gen and rsg (ROUTES).
Each question reports at most ten of the 48 layer visits.

Two forward passes per question whose route has restart lines (plain text, and under A chat prompts the gate takes for a sum): one on
the prompt, which the gate and the gen and a2 readers read, and one on copies of the prompt, copy j edited at the j-th restart visit of
its route, whose final outputs are the rsg readouts. The route is chosen on NDIF from the gate's answer in the first pass. Other chat
prompts take the first pass only.
"""

import os

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

import lenses
import questions

MODEL_ID = os.environ["MODEL_ID"]
WEIGHTS = ("eekay/looplens-sup", "v5-rsg/lens.safetensors")  # keys <lens>.v<visit>.A, .B, .b, .alpha for gen and a2, rs.v<visit>.X, .Y, .z, rsa.v<visit>.X, .Y, .z and rsg.v<visit>.X, .Y, .z, and gate.W, gate.c
VARIANT = "A"  # "A": rsg lines in place of rs on the plain route and of rsa on the sum route, gate kept. "B": no sum route, every prompt that is not chat reads the plain route, the gate is unused
HF_TOKEN = os.environ["HF_TOKEN"]  # read here: the session block below runs on NDIF, which has no such variable. The repository is private.

# What each kind of prompt is read with: (reader, layer visit) per readout. The model has 24 layers, but layers 6-17 run three times per
# forward pass, so a token passes through 48 visits, numbered 0-47 in the order they run (lenses.visit_address). The plain-text route was
# chosen on the dev split of our local test set among ten lineups of gen and rs lines (E28); the sum route on the local two-step arithmetic tests (E29); the
# chat route is the v2 entry's.
ROUTES = {
    "chat": [("gen", 44), ("gen", 45), ("gen", 46), ("gen", 47)],
    "plain": [("gen", 12), ("gen", 24), ("gen", 36), ("rsg", 37), ("rsg", 38), ("rsg", 39), ("rsg", 40), ("gen", 44), ("gen", 45), ("gen", 46)],
    "sum": [("rsg", 37), ("rsg", 38), ("rsg", 39), ("rsg", 40), ("a2", 44)],
}
if VARIANT == "B":
    del ROUTES["sum"]
READ = {name: sorted({v for route in ROUTES.values() for lens, v in route if lens == name}) for name in ("gen", "a2")}  # the visits each lens is applied at in the first pass
VISITS = sorted({v for visits in READ.values() for v in visits})  # every visit the first pass reads, in the order the model runs them
RESTART_LENSES = ("rsg",)
RESTART = {name: sorted(((lens, v) for lens, v in route if lens in RESTART_LENSES), key=lambda x: x[1]) for name, route in ROUTES.items()}  # per route, the restart lines, one copy of the prompt each in the second pass
GATE_VISIT, GATE_SUM = 44, 1  # the visit whose state the gate reads, and the gate's index for a two-step sum
TOP = 10  # tokens reported per visit
COPY_TOKENS = 2048  # at most this many tokens (copies times prompt length) in one trace of the second pass
QUESTIONS_PER_REQUEST = 100  # one NDIF request runs this many questions, and fetches the weights once: a whole scored dataset (90 or 100), since each request waits in NDIF's queue afresh

assert GATE_VISIT in VISITS and all(len({v for _, v in route} | {GATE_VISIT}) <= questions.MAX_LAYERS for route in ROUTES.values()), ROUTES
assert all(len({v for _, v in route}) == len(route) for route in ROUTES.values()), "one readout per visit"

nnsight.register(lenses)  # the lens functions run on NDIF, so they are shipped with each request
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
REPLY, TEXT = (tokenizer.convert_tokens_to_ids(x) for x in ("<|message_model|>", "<|content_text|>"))
items = questions.load(tokenizer)
model = TransformersModel(MODEL_ID, task="image-text-to-text")  # this task gives model.output.logits, the model's final output, which the rs readouts are
addresses = [lenses.visit_address(model.config.text_config, visit) for visit in VISITS]  # each visit as (layer, which of that layer's runs)
edit_address = {visit: lenses.visit_address(model.config.text_config, visit - 1) for visit in range(1, 48)}  # the output of visit v - 1 is the state entering v

def route(kind, c):
    """The route of a prompt from the gate's answer kind and whether it is chat. Under VARIANT B there is no sum route and the gate's answer is not used."""
    if VARIANT == "A" and kind == GATE_SUM: return "sum"
    return "chat" if c else "plain"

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
                for ids, c in zip(inputs, chat):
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
                    restart_top = None
                    restart = RESTART["sum" if VARIANT == "A" and kind == GATE_SUM else "chat" if c else "plain"]  # as route(); kind is the gate's answer from the trace above, a number on NDIF by now
                    if restart:  # the second pass: copy j of the prompt is edited at the j-th restart line's visit and the rest of the model runs on
                        step, tops = max(1, COPY_TOKENS // ids.shape[1]), []  # a long prompt's copies run in several traces, so that one trace's attention fits on NDIF's GPUs
                        for s in range(0, len(restart), step):
                            copies = ids.repeat(len(restart[s : s + step]), 1)
                            with model.trace({"input_ids": copies, "attention_mask": torch.ones_like(copies)}, logits_to_keep=1) as tracer:
                                for j, (lens, visit) in enumerate(restart[s : s + step]):
                                    layer, run = edit_address[visit]
                                    for _ in tracer.iter[run]:
                                        out = lenses.layers(model)[layer].output
                                        out[j, -1] = lenses.restart(out[j, -1], {k: weights[f"{lens}.v{visit}.{k}"] for k in ("X", "Y", "z")})
                                tops.append(model.output.logits[:, -1].float().topk(TOP).indices.cpu())
                        restart_top = torch.cat(tops)
                    best.append((per_visit, kind, restart_top))
                nnsight.save(best)
            break
        except Exception as error:
            print(f"{questions.DATASET}: REQUEST FAILED, attempt {attempt} of 2, questions {start + 1} to {start + len(batch)}: {type(error).__name__}: {str(error)[-1500:]}", flush=True)
            if attempt == 2:
                raise

    for item, c, (per_visit, kind, restart_top) in zip(batch, chat, best):
        name = route(kind, c)
        lines = [(visit, restart_top[RESTART[name].index((lens, visit))] if lens in RESTART_LENSES else per_visit[lens, visit]) for lens, visit in sorted(ROUTES[name], key=lambda x: x[1])]
        readouts[item.id] = [{"layer": visit, "tokens": questions.token_strings(tokenizer, top.tolist())} for visit, top in lines]
    print(f"{questions.DATASET}: read {min(start + QUESTIONS_PER_REQUEST, len(items))} of {len(items)} questions", flush=True)

questions.write(items, readouts)
print(f"{questions.DATASET}: wrote {len(readouts)} questions")
