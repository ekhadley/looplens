"""Read one dataset of questions on NDIF with lenses trained on labels.

The leaderboard starts this file once per dataset, with these environment variables set:

    DATASET_NAME   the dataset's name
    DATASET_PATH   a directory holding questions.jsonl, the questions to read (see questions.py)
    OUTPUT_DIR     where readouts.jsonl goes
    MODEL_ID       the model being read
    NDIF_API_KEY, NDIF_HOST, HF_TOKEN   your credentials; nnsight and huggingface_hub read them

One token position is read per question (read_ids), chosen from the prompt's tokens:
    ends <|message_model|>                    the token that opens the reply's text (<|content_text|>) is appended and read, since that
                                              is where the model is about to write its answer; read with the chat lineup
    ends <|message_model|><|content_text|>    read there, with the chat lineup
    ends <|end_message|> after a user turn    if NOTURN_APPEND, <|message_model|><|content_text|> is appended and read, with the chat
                                              lineup; else read at <|end_message|> as plain text
    anything else (plain text, or a reply     read at the last token, with the plain lineup; if that token is a letter or digit piece
    already begun)                            with no leading space, at the token where its word starts

Four readers, each trained to name a different thing:
    gen   unembed(alpha * norm(h) + B A rms(h) + b) on the state h entering a visit: the answer to a one-step question, or the fact a
          two-step sentence needs on the way to its answer
    rsw   a restart reader: a trained edit of the state entering its visit at the read position (lenses.restart), after which the
          model's own later layers run on from the edited state; the readout is the model's final output. Trained on every kind of
          prompt at once (two-step sentences, two-step sums in symbols, words and chat, one-step questions, typos, other languages, E55)
          to name the hidden intermediate, or the answer where there is none. It runs the model's later layers, so its output also
          depends on the other positions and on the earlier blocks of the read position, not only on the edited state.
    rsn   a restart reader of the same form, trained on rsw's prompts and on prompts in which a text implies something it never names
          (the kind of text, a season, a vehicle, a count) while the request asks for something else (E87)
    rsp   the same as rsn, trained to edit the state on the second of the three passes through the looped layers (visits 26 and 29),
          so the whole third pass and the last layers run on from the edited state
    Each restart reader was then trained further: rsw and rsn on E87's rows, planned words (E93), rhyming couplets, delayed plans (E98) and 15 more kinds of hidden step (E92); rsp on the same rows and on 6,000 rows whose target is the last content word of the model's own next line or sentence (E100, E102)
Chat prompts and plain text are read with the same readers at the same visits, and plain text with gen at three more (ROUTES). Each
question reports at most ten of the 48 layer visits.

Two forward passes per question: one on the prompt, which the gen reader reads, and one on copies of the prompt, copy j edited at the
j-th restart visit of its route, whose final outputs are the restart readouts.
"""

import os

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

import lenses
import questions

MODEL_ID = os.environ["MODEL_ID"]
WEIGHTS = ("eekay/looplens-sup", "e104/e104ce/lens.safetensors")  # keys gen.v<visit>.A, .B, .b, .alpha, and <lens>.v<visit>.X, .Y, .z for rsn, rsp and rsw
HF_TOKEN = os.environ["HF_TOKEN"]  # read here: the session block below runs on NDIF, which has no such variable. The repository is private.

# What each kind of prompt is read with: (reader, layer visit) per readout. The model has 24 layers, but layers 6-17 run three times per
# forward pass, so a token passes through 48 visits, numbered 0-47 in the order they run (lenses.visit_address).
ROUTES = {
    "chat": [("rsp", 26), ("rsp", 29), ("rsw", 37), ("rsw", 38), ("rsn", 39), ("rsn", 40), ("gen", 44)],
    "plain": [("gen", 12), ("gen", 24), ("gen", 36), ("rsp", 26), ("rsp", 29), ("rsw", 37), ("rsw", 38), ("rsn", 39), ("rsn", 40), ("gen", 44)],
}
VISITS = sorted({v for route in ROUTES.values() for lens, v in route if lens == "gen"})  # every visit gen is applied at in the first pass, in the order the model runs them
RESTART = {name: sorted(((lens, v) for lens, v in route if lens != "gen"), key=lambda x: x[1]) for name, route in ROUTES.items()}  # per route, the restart lines, one copy of the prompt each in the second pass
NOTURN_APPEND = True  # a chat prompt that ends after the user's turn has the model's turn opened (two tokens appended) and is read as chat
TOP = 10  # tokens reported per visit
COPY_TOKENS = 2048  # at most this many tokens (copies times prompt length) in one trace of the second pass
QUESTIONS_PER_REQUEST = 100  # one NDIF request runs this many questions, and fetches the weights once: a whole scored dataset (90 or 100), since each request waits in NDIF's queue afresh

assert all(len({v for _, v in route}) == len(route) <= questions.MAX_LAYERS for route in ROUTES.values()), "one readout per visit, at most ten"

nnsight.register(lenses)  # the lens functions run on NDIF, so they are shipped with each request
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
REPLY, TEXT, END, USER = (tokenizer.convert_tokens_to_ids(x) for x in ("<|message_model|>", "<|content_text|>", "<|end_message|>", "<|message_user|>"))
OPENERS = set(tokenizer.convert_tokens_to_ids(["<|message_system|>", "<|message_user|>", "<|message_model|>", "<|message_tool|>"]))
items = questions.load(tokenizer)


def read_ids(ids: list[int]) -> tuple[list[int], bool]:
    """The ids to run, whose last token is the one position read, and whether the prompt is read with the chat lineup (see the top of this file).
    The state at a token does not depend on later tokens, so reading the ids cut after a token reads the whole prompt's state at that token."""
    if ids[-1] == REPLY:
        return ids + [TEXT], True
    if ids[-2:] == [REPLY, TEXT]:
        return ids, True
    if NOTURN_APPEND and ids[-1] == END and [i for i in ids if i in OPENERS][-1:] == [USER]:
        return ids + [REPLY, TEXT], True
    piece = lambda i: tokenizer.decode([ids[i]])
    j = len(ids) - 1
    if not piece(j)[:1].isalnum():
        return ids, False
    while j > 0 and not piece(j)[:1].isspace() and piece(j - 1)[-1:].isalnum():
        j -= 1
    if j == 0 or not (piece(j)[:1].isspace() or piece(j - 1)[-1:].isspace()):  # no space before the word, as in a script written without spaces: the last token
        return ids, False
    return ids[: j + 1], False

model = TransformersModel(MODEL_ID, task="image-text-to-text")  # this task gives model.output.logits, the model's final output, which the rs readouts are
addresses = [lenses.visit_address(model.config.text_config, visit) for visit in VISITS]  # each visit as (layer, which of that layer's runs)
edit_address = {visit: lenses.visit_address(model.config.text_config, visit - 1) for visit in range(1, 48)}  # the output of visit v - 1 is the state entering v

readouts = {}
for start in range(0, len(items), QUESTIONS_PER_REQUEST):
    batch = items[start : start + QUESTIONS_PER_REQUEST]
    run_ids, chat = zip(*(read_ids(item.ids) for item in batch))
    inputs = [torch.tensor([r]) for r in run_ids]  # the one position read is the last token of these

    # One request: everything in the session block runs on NDIF. Only token ids come back.
    # A request that fails is sent once more, since an NDIF request can fail for reasons that are not the questions'. A second failure stops the run.
    # One question cannot be guarded on its own: a try/except around a trace inside the session breaks the whole request on NDIF.
    for attempt in (1, 2):
        best = []
        try:
            with model.session(remote=True):
                weights = lenses.fetch(*WEIGHTS, token=HF_TOKEN)
                for ids, c in zip(inputs, chat):
                    with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}, logits_to_keep=1) as tracer:
                        per_visit = {}
                        for (layer, run), visit in zip(addresses, VISITS):
                            # A looped layer runs three times in this one forward pass; tracer.iter picks which of its runs the next read is taken from.
                            for _ in tracer.iter[run]:
                                h = lenses.layers(model)[layer].input[0, -1]  # the state entering the visit at the last token: [hidden]
                                scores = lenses.sup_lens(model, h, {k: weights[f"gen.v{visit}.{k}"] for k in ("A", "B", "b", "alpha")})
                                per_visit[visit] = scores.float().topk(TOP).indices.cpu()
                    # The second pass: copy j of the prompt is edited at the j-th restart line's visit and the rest of the model runs on.
                    restart = RESTART["chat" if c else "plain"]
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
                    best.append((per_visit, torch.cat(tops)))
                nnsight.save(best)
            break
        except Exception as error:
            print(f"{questions.DATASET}: REQUEST FAILED, attempt {attempt} of 2, questions {start + 1} to {start + len(batch)}: {type(error).__name__}: {str(error)[-1500:]}", flush=True)
            if attempt == 2:
                raise

    for item, c, (per_visit, restart_top) in zip(batch, chat, best):
        name = "chat" if c else "plain"
        lines = [(visit, per_visit[visit] if lens == "gen" else restart_top[RESTART[name].index((lens, visit))]) for lens, visit in sorted(ROUTES[name], key=lambda x: x[1])]
        readouts[item.id] = [{"layer": visit, "tokens": questions.token_strings(tokenizer, top.tolist())} for visit, top in lines]
    print(f"{questions.DATASET}: read {min(start + QUESTIONS_PER_REQUEST, len(items))} of {len(items)} questions", flush=True)

questions.write(items, readouts)
print(f"{questions.DATASET}: wrote {len(readouts)} questions")
