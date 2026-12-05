"""Read one dataset of questions on NDIF with a mix of lenses: each read is one layer visit, one lens and one token position.

The leaderboard starts this file once per dataset, with these environment variables set:

    DATASET_NAME   the dataset's name
    DATASET_PATH   a directory holding questions.jsonl, the questions to read (see questions.py)
    OUTPUT_DIR     where readouts.jsonl goes
    MODEL_ID       the model being read
    NDIF_API_KEY, NDIF_HOST, HF_TOKEN   your credentials; nnsight and huggingface_hub read them

The lenses (lenses.py):
    sup     our sup lens: a J-lens with a low-rank map trained so that its readout names the answer
    ink     Peter Lu's ink lens (huggingface.co/Peterlurf/ink-lens, MIT license): the logit lens with a low-rank map trained the same way
    jlens   our J-lens: the logit lens applied to the visit's averaged Jacobian times the state
    logit   the logit lens
Their weights are on the Hugging Face Hub, fetched by NDIF once per request.
"""

import os

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

import lenses
import questions

MODEL_ID = os.environ["MODEL_ID"]
WEIGHTS = ("eekay/looplens-sup", "combo-e11-all/lens.safetensors")  # keys v<visit>.J, .A, .B, .b, .alpha for the sup reads, j<visit>.J for the jlens reads
INK = ("Peterlurf/ink-lens", "ink_lens.safetensors", "21a090e0fa0c3e10e7c4c9d4eb4500b1a573080f")  # his keys v<his visit>.A, .B, .b, .alpha; his visit v is the state leaving visit v, our visit v + 1
HF_TOKEN = os.environ["HF_TOKEN"]  # read here: the session block below runs on NDIF, which has no such variable. Our repository is private.

# The reads, as (layer visit, lens, token rule), the same for every question, chosen on the dev split of a local test set and confirmed on its holdout split.
# The model has 24 layers, but layers 6-17 run three times per forward pass, so a token passes through 48 visits, numbered 0-47 in the order they run
# (lenses.visit_address). At most ten, in ascending order of visit: a trace reads the model in the order the model runs.
READS = [(4, "sup", "before_q"), (20, "sup", "last"), (34, "sup", "last"), (36, "ink", "last"), (41, "jlens", "second_last"), (43, "sup", "qmark"), (44, "ink", "last"), (45, "sup", "last"), (46, "jlens", "second_last"), (47, "sup", "before_q")]
VISITS = [visit for visit, _, _ in READS]
TOP = 10  # tokens reported per visit
QUESTIONS_PER_REQUEST = 50  # one NDIF request runs this many forward passes, and fetches the weights once

assert VISITS == sorted(set(VISITS)) and 0 < len(VISITS) <= questions.MAX_LAYERS, VISITS

nnsight.register(lenses)  # the lens functions run on NDIF, so they are shipped with each request
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
items = questions.load(tokenizer)
model = TransformersModel(MODEL_ID)
# Each visit as (layer, which of that layer's runs): what the trace below asks NDIF for.
addresses = [lenses.visit_address(model.config.text_config, visit) for visit in VISITS]
uses_ink = any(lens == "ink" for _, lens, _ in READS)


def positions(ids):
    """The token each read is taken at, in READS order. last: the last token. qmark: the last token containing '?', else the last token.
    before_q: the token before that '?', else the last token. second_last: the token before the last."""
    marks = [i for i, token in enumerate(questions.token_strings(tokenizer, ids)) if "?" in token]
    at = {"last": len(ids) - 1, "qmark": marks[-1] if marks else len(ids) - 1, "before_q": marks[-1] - 1 if marks else len(ids) - 1, "second_last": len(ids) - 2}
    return [at[rule] for _, _, rule in READS]


readouts = {}
for start in range(0, len(items), QUESTIONS_PER_REQUEST):
    batch = items[start : start + QUESTIONS_PER_REQUEST]
    inputs = [(torch.tensor([item.ids]), positions(item.ids)) for item in batch]

    # One request: everything in this block runs on NDIF, one forward pass per question. Only the ten best token ids per visit come back.
    best = []
    with model.session(remote=True):
        ours = lenses.fetch(*WEIGHTS, token=HF_TOKEN)
        ink = lenses.fetch(*INK[:2], revision=INK[2]) if uses_ink else None
        for ids, read_at in inputs:
            with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                per_visit = []
                for (layer, run), (visit, lens, _), position in zip(addresses, READS, read_at):
                    # A looped layer runs three times in this one forward pass; tracer.iter picks which of its runs the next read is taken from.
                    for _ in tracer.iter[run]:
                        h = lenses.layers(model)[layer].input[0, position]  # the state entering the visit: [hidden]
                        if lens == "sup":
                            scores = lenses.sup_lens(model, h, {k: ours[f"v{visit}.{k}"] for k in ("J", "A", "B", "b", "alpha")})
                        elif lens == "ink":
                            scores = lenses.ink_lens(model, h, {k: ink[f"v{visit - 1}.{k}"] for k in ("A", "B", "b", "alpha")})
                        elif lens == "jlens":
                            scores = lenses.jlens(model, h, ours[f"j{visit}.J"])
                        else:
                            scores = lenses.logit_lens(model, h)
                        per_visit.append(scores.float().topk(TOP).indices.cpu())
            best.append(per_visit)
        nnsight.save(best)

    for item, per_visit in zip(batch, best):
        readouts[item.id] = [{"layer": visit, "tokens": questions.token_strings(tokenizer, token_ids.tolist())} for visit, token_ids in zip(VISITS, per_visit)]
    print(f"{questions.DATASET}: read {min(start + QUESTIONS_PER_REQUEST, len(items))} of {len(items)} questions", flush=True)

questions.write(items, readouts)
print(f"{questions.DATASET}: wrote {len(readouts)} questions at {READS}")
