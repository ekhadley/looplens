"""E106's diagnostic entry (not a submission): restart lines only, each a reader's edit applied at any visit with any strength.

lines.json in this folder lists the lines: [reader, the visit its weights were trained at, the visit whose entering state is edited, strength]. Line j's readout is labelled j,
since several lines may edit the same visit. The read position is submission_e104afwp's (read_ids). One forward pass per question, on one copy of the prompt per line.
"""

import json
import os

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

import lenses
import questions

MODEL_ID = os.environ["MODEL_ID"]
WEIGHTS = ("eekay/looplens-sup", "e104/e104afwp/lens.safetensors")  # <reader>.v<visit>.X, .Y, .z for rsp (26, 29), rsw (37, 38) and rsn (39, 40)
HF_TOKEN = os.environ["HF_TOKEN"]
LINES = [tuple(x) for x in json.load(open("lines.json"))]
TOP = 10
COPY_TOKENS = 2048
QUESTIONS_PER_REQUEST = 100
assert len(LINES) <= questions.MAX_LAYERS

nnsight.register(lenses)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
REPLY, TEXT, END, USER = (tokenizer.convert_tokens_to_ids(x) for x in ("<|message_model|>", "<|content_text|>", "<|end_message|>", "<|message_user|>"))
OPENERS = set(tokenizer.convert_tokens_to_ids(["<|message_system|>", "<|message_user|>", "<|message_model|>", "<|message_tool|>"]))
items = questions.load(tokenizer)


def read_ids(ids: list[int]) -> list[int]:
    """The ids to run, whose last token is the one position read: submission_e104afwp's rule."""
    if ids[-1] == REPLY:
        return ids + [TEXT]
    if ids[-2:] == [REPLY, TEXT]:
        return ids
    if ids[-1] == END and [i for i in ids if i in OPENERS][-1:] == [USER]:
        return ids + [REPLY, TEXT]
    piece = lambda i: tokenizer.decode([ids[i]])
    j = len(ids) - 1
    if not piece(j)[:1].isalnum():
        return ids
    while j > 0 and not piece(j)[:1].isspace() and piece(j - 1)[-1:].isalnum():
        j -= 1
    if j == 0 or not (piece(j)[:1].isspace() or piece(j - 1)[-1:].isspace()):
        return ids
    return ids[: j + 1]


model = TransformersModel(MODEL_ID, task="image-text-to-text")
edit_address = {visit: lenses.visit_address(model.config.text_config, visit - 1) for visit in range(1, 48)}  # the output of visit v - 1 is the state entering v

readouts = {}
for start in range(0, len(items), QUESTIONS_PER_REQUEST):
    batch = items[start : start + QUESTIONS_PER_REQUEST]
    inputs = [torch.tensor([read_ids(item.ids)]) for item in batch]
    for attempt in (1, 2):
        best = []
        try:
            with model.session(remote=True):
                weights = lenses.fetch(*WEIGHTS, token=HF_TOKEN)
                for ids in inputs:
                    step, tops = max(1, COPY_TOKENS // ids.shape[1]), []
                    for s in range(0, len(LINES), step):
                        chunk = LINES[s : s + step]
                        copies = ids.repeat(len(chunk), 1)
                        with model.trace({"input_ids": copies, "attention_mask": torch.ones_like(copies)}, logits_to_keep=1) as tracer:
                            for visit in sorted({edited for _, _, edited, _ in chunk}):  # in the order the model runs them; one read of a layer's output per visit
                                layer, run = edit_address[visit]
                                for _ in tracer.iter[run]:
                                    out = lenses.layers(model)[layer].output
                                    for j, (reader, trained, edited, strength) in enumerate(chunk):
                                        if edited == visit:
                                            out[j, -1] = lenses.restart(out[j, -1], {k: weights[f"{reader}.v{trained}.{k}"] for k in ("X", "Y", "z")}, strength)
                            tops.append(model.output.logits[:, -1].float().topk(TOP).indices.cpu())
                    best.append(torch.cat(tops))
                nnsight.save(best)
            break
        except Exception as error:
            print(f"{questions.DATASET}: REQUEST FAILED, attempt {attempt} of 2, questions {start + 1} to {start + len(batch)}: {type(error).__name__}: {str(error)[-1500:]}", flush=True)
            if attempt == 2:
                raise
    for item, top in zip(batch, best):
        readouts[item.id] = [{"layer": j, "tokens": questions.token_strings(tokenizer, row.tolist())} for j, row in enumerate(top)]
    print(f"{questions.DATASET}: read {min(start + QUESTIONS_PER_REQUEST, len(items))} of {len(items)} questions", flush=True)

questions.write(items, readouts)
print(f"{questions.DATASET}: wrote {len(readouts)} questions")
