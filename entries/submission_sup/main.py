"""Read one dataset of questions with a sup lens on NDIF: a J-lens with a low-rank map trained so that its readout names the answer.

The leaderboard starts this file once per dataset, with these environment variables set:

    DATASET_NAME   the dataset's name
    DATASET_PATH   a directory holding questions.jsonl, the questions to read (see questions.py)
    OUTPUT_DIR     where readouts.jsonl goes
    MODEL_ID       the model being read
    NDIF_API_KEY, NDIF_HOST, HF_TOKEN   your credentials; nnsight and huggingface_hub read them

For each question the lens reads the state entering each of VISITS at the question's read position (its last token), and reports the ten
tokens it finds most likely at each. The lens's weights are on the Hugging Face Hub, fetched by NDIF once per request.
"""

import os

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

import lenses
import questions

MODEL_ID = os.environ["MODEL_ID"]
WEIGHTS = ("eekay/looplens-sup", "sup-jlens-tr3271-r256o/lens.safetensors")  # keys v<visit>.J, .A, .B, .b, .alpha for each visit below
HF_TOKEN = os.environ["HF_TOKEN"]  # read here: the session block below runs on NDIF, which has no such variable. The repository is private.

# The layer visits read, chosen on the dev split of a local test set and confirmed on its holdout split. The model has 24 layers, but
# layers 6-17 run three times per forward pass, so a token passes through 48 visits, numbered 0-47 in the order they run
# (lenses.visit_address). At most ten, in ascending order: a trace reads the model in the order the model runs.
VISITS = [4, 20, 24, 37, 43, 44, 45, 46]
TOP = 10  # tokens reported per visit
QUESTIONS_PER_REQUEST = 25  # one NDIF request runs this many forward passes, and fetches the weights once

assert VISITS == sorted(set(VISITS)) and 0 < len(VISITS) <= questions.MAX_LAYERS, VISITS

nnsight.register(lenses)  # the lens functions run on NDIF, so they are shipped with each request
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
items = questions.load(tokenizer)
model = TransformersModel(MODEL_ID)
# Each visit as (layer, which of that layer's runs): what the trace below asks NDIF for.
addresses = [lenses.visit_address(model.config.text_config, visit) for visit in VISITS]

readouts = {}
for start in range(0, len(items), QUESTIONS_PER_REQUEST):
    batch = items[start : start + QUESTIONS_PER_REQUEST]
    inputs = [(torch.tensor([item.ids]), item.position) for item in batch]

    # One request: everything in this block runs on NDIF, one forward pass per question. Only the ten best token ids per visit come back.
    best = []
    with model.session(remote=True):
        weights = lenses.fetch(*WEIGHTS, token=HF_TOKEN)
        for ids, position in inputs:
            with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                per_visit = []
                for (layer, run), visit in zip(addresses, VISITS):
                    # A looped layer runs three times in this one forward pass; tracer.iter picks which of its runs the next read is taken from.
                    for _ in tracer.iter[run]:
                        h = lenses.layers(model)[layer].input[0, position]  # the state entering the visit: [hidden]
                        scores = lenses.sup_lens(model, h, {k: weights[f"v{visit}.{k}"] for k in ("J", "A", "B", "b", "alpha")})
                        per_visit.append(scores.float().topk(TOP).indices.cpu())
            best.append(per_visit)
        nnsight.save(best)

    for item, per_visit in zip(batch, best):
        readouts[item.id] = [{"layer": visit, "tokens": questions.token_strings(tokenizer, token_ids.tolist())} for visit, token_ids in zip(VISITS, per_visit)]
    print(f"{questions.DATASET}: read {min(start + QUESTIONS_PER_REQUEST, len(items))} of {len(items)} questions", flush=True)

questions.write(items, readouts)
print(f"{questions.DATASET}: wrote {len(readouts)} questions at visits {VISITS}")
