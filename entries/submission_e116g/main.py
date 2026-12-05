"""Read one dataset of questions on NDIF with lenses trained on labels.

The leaderboard starts this file once per dataset, with these environment variables set:

    DATASET_NAME   the dataset's name
    DATASET_PATH   a directory holding questions.jsonl, the questions to read (see questions.py)
    OUTPUT_DIR     where readouts.jsonl goes
    MODEL_ID       the model being read
    NDIF_API_KEY, NDIF_HOST, HF_TOKEN   your credentials; nnsight and huggingface_hub read them

One token position is read per question (read_ids), chosen from the prompt's tokens:
    ends <|message_model|>                    the token that opens the reply's text (<|content_text|>) is appended and read, since that
                                              is where the model is about to write its answer
    ends <|message_model|><|content_text|>    read there
    ends <|end_message|> after a user turn    <|message_model|><|content_text|> is appended and read
    anything else (plain text, or a reply     read at the last token; if that token is a letter or digit piece with no leading space,
    already begun)                            at the token where its word starts

Every question is read with ten lines: one stored-state reader and nine restart readers. Which nine depends on the prompt (ROUTES).
A two-step sentence whose hidden step is a fact is read with the readers trained to name a hidden step (fa, fb) beside rsw: plain
text that opens with "Fact:", or any prompt that a linear detector on the state entering visit 44 (lenses.gate; one of the visits
reported) takes for such a sentence. Any other prompt is read with rsp, rsn, na and nb beside rsw, most of which were trained on
words the model writes later.
    gen   unembed(alpha * norm(h) + B A rms(h) + b) on the state h entering visit 44: the answer to a one-step question, or the fact a
          two-step sentence needs on the way to its answer
    A restart reader is a trained edit of the state entering its visit at the read position (lenses.restart), after which the model's
    own later layers run on from the edited state; the readout is the model's final output. It runs the model's later layers, so its
    output also depends on the other positions and on the earlier blocks of the read position, not only on the edited state.
    rsw   trained on every kind of prompt at once (two-step sentences, two-step sums in symbols, words and chat, one-step questions,
          typos, other languages; E55) to name the hidden intermediate, or the answer where there is none; then on rhyming couplets,
          with the rhyme word as the target (E96). Visits 37 and 38.
    rsn   the same, trained also on prompts in which a text implies something it never names (the kind of text, a season, a vehicle,
          a count) while the request asks for something else (E87), then on couplets (E96). Visits 39 and 40.
    rsp   rsn's prompts, trained to edit the state on the second of the three passes through the looped layers, so the whole third
          pass and the last layers run on from the edited state (E87), then on 6,000 rows whose target is the last content word of
          the model's own next line or sentence (E100). Visits 26 and 29.
    fa    one reader trained from scratch in a single run on 65 kinds of prompt at once, to name the hidden intermediate (or the answer
          where there is none): the kinds above, words the model writes a few tokens later (planned line ends, rhymes, corrected
          facts, translations), and hidden steps of many small kinds (who holds a thing, what a person who missed a change
          believes, the bridge of a two-hop question over facts stated in the prompt, the conclusion of a rule or an elimination,
          the moral issue of a scenario, the state a cause leads to, the fact a yes-or-no question turns on, where a writer is
          from, what a speaker is doing with their words, the last item of a list the model is about to write, a word it has
          been told to keep in mind, the role of a person in a story, the category of a list, the first value a short program
          computes). Visits 26, 28, 39 and 41.
    fb    the same rows and recipe from another random start. Visits 27, 29 and 40.
    na    fa's rows and recipe, trained at visits 34 and 36.
    nb    the same from another random start. Visit 35.

Two forward passes per question: one on the prompt, which the gen reader and the detector read, and one on nine copies of the prompt, copy j edited
at the visit of its route's j-th restart line, whose final outputs are the restart readouts.
"""

import os

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

import lenses
import questions

MODEL_ID = os.environ["MODEL_ID"]
WEIGHTS = ("eekay/looplens-sup", "e116/e116g/lens.safetensors")  # keys gen.v44.A, .B, .b, .alpha, <reader>.v<visit>.X, .Y, .z for the restart readers, and gate.W, gate.c
HF_TOKEN = os.environ["HF_TOKEN"]  # read here: the session block below runs on NDIF, which has no such variable. The repository is private.

# The readout lines, (reader, layer visit) each. The model has 24 layers, but layers 6-17 run three times per forward pass, so a token
# passes through 48 visits, numbered 0-47 in the order they run (lenses.visit_address).
ROUTES = {
    "fact": [("fa", 26), ("fb", 27), ("fa", 28), ("fb", 29), ("rsw", 37), ("rsw", 38), ("fa", 39), ("fb", 40), ("fa", 41), ("gen", 44)],
    "other": [("rsp", 26), ("rsp", 29), ("na", 34), ("nb", 35), ("na", 36), ("rsw", 37), ("rsw", 38), ("rsn", 39), ("rsn", 40), ("gen", 44)],
}
RESTART = {name: [(reader, visit) for reader, visit in lines if reader != "gen"] for name, lines in ROUTES.items()}  # per route, one copy of the prompt each in the second pass, in the order the model runs their visits
GEN = 44
TOP = 10  # tokens reported per visit
COPY_TOKENS = 2048  # at most this many tokens (copies times prompt length) in one trace of the second pass
QUESTIONS_PER_REQUEST = 100  # one NDIF request runs this many questions, and fetches the weights once: a whole scored dataset (90 or 100), since each request waits in NDIF's queue afresh

assert all(len({v for _, v in lines}) == len(lines) <= questions.MAX_LAYERS and lines == sorted(lines, key=lambda x: x[1]) for lines in ROUTES.values()), "one readout per visit, at most ten, in the order the model runs them"

nnsight.register(lenses)  # the lens functions run on NDIF, so they are shipped with each request
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
REPLY, TEXT, END, USER = (tokenizer.convert_tokens_to_ids(x) for x in ("<|message_model|>", "<|content_text|>", "<|end_message|>", "<|message_user|>"))
OPENERS = set(tokenizer.convert_tokens_to_ids(["<|message_system|>", "<|message_user|>", "<|message_model|>", "<|message_tool|>"]))
items = questions.load(tokenizer)


def read_ids(ids: list[int]) -> list[int]:
    """The ids to run, whose last token is the one position read (see the top of this file).
    The state at a token does not depend on later tokens, so reading the ids cut after a token reads the whole prompt's state at that token."""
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
    if j == 0 or not (piece(j)[:1].isspace() or piece(j - 1)[-1:].isspace()):  # no space before the word, as in a script written without spaces: the last token
        return ids
    return ids[: j + 1]

model = TransformersModel(MODEL_ID, task="image-text-to-text")  # this task gives model.output.logits, the model's final output, which the restart readouts are
gen_layer, gen_run = lenses.visit_address(model.config.text_config, GEN)  # the visit as (layer, which of that layer's runs)
edit_address = {visit: lenses.visit_address(model.config.text_config, visit - 1) for visit in range(1, 48)}  # the output of visit v - 1 is the state entering v

readouts = {}
for start in range(0, len(items), QUESTIONS_PER_REQUEST):
    batch = items[start : start + QUESTIONS_PER_REQUEST]
    inputs = [torch.tensor([read_ids(item.ids)]) for item in batch]  # the one position read is the last token of these
    opens = [tokenizer.decode(item.ids).lstrip().startswith("Fact:") for item in batch]

    # One request: everything in the session block runs on NDIF. Only token ids and the detector's answer come back.
    # A request that fails is sent once more, since an NDIF request can fail for reasons that are not the questions'. A second failure stops the run.
    # One question cannot be guarded on its own: a try/except around a trace inside the session breaks the whole request on NDIF.
    for attempt in (1, 2):
        best = []
        try:
            with model.session(remote=True):
                weights = lenses.fetch(*WEIGHTS, token=HF_TOKEN)
                for ids, fact in zip(inputs, opens):
                    with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}, logits_to_keep=1) as tracer:
                        # A looped layer runs three times in one forward pass; tracer.iter picks which of its runs the read is taken from.
                        for _ in tracer.iter[gen_run]:
                            h = lenses.layers(model)[gen_layer].input[0, -1]  # the state entering the visit at the last token: [hidden]
                            gen_top = lenses.sup_lens(model, h, {k: weights[f"gen.v{GEN}.{k}"] for k in ("A", "B", "b", "alpha")}).float().topk(TOP).indices.cpu()
                            kind = lenses.gate(h, {k: weights[f"gate.{k}"] for k in ("W", "c")})  # 1 for a two-step fact sentence
                    # The second pass: copy j of the prompt is edited at the j-th restart line's visit and the rest of the model runs on.
                    restart, step, tops = RESTART["fact" if fact or kind == 1 else "other"], max(1, COPY_TOKENS // ids.shape[1]), []  # a long prompt's copies run in several traces, so that one trace's attention fits on NDIF's GPUs
                    for s in range(0, len(restart), step):
                        copies = ids.repeat(len(restart[s : s + step]), 1)
                        with model.trace({"input_ids": copies, "attention_mask": torch.ones_like(copies)}, logits_to_keep=1) as tracer:
                            for j, (reader, visit) in enumerate(restart[s : s + step]):
                                layer, run = edit_address[visit]
                                for _ in tracer.iter[run]:
                                    out = lenses.layers(model)[layer].output
                                    out[j, -1] = lenses.restart(out[j, -1], {k: weights[f"{reader}.v{visit}.{k}"] for k in ("X", "Y", "z")})
                            tops.append(model.output.logits[:, -1].float().topk(TOP).indices.cpu())
                    best.append((gen_top, torch.cat(tops), kind))
                nnsight.save(best)
            break
        except Exception as error:
            print(f"{questions.DATASET}: REQUEST FAILED, attempt {attempt} of 2, questions {start + 1} to {start + len(batch)}: {type(error).__name__}: {str(error)[-1500:]}", flush=True)
            if attempt == 2:
                raise

    for item, fact, (gen_top, restart_top, kind) in zip(batch, opens, best):
        name = "fact" if fact or kind == 1 else "other"
        lines = [(visit, gen_top if reader == "gen" else restart_top[RESTART[name].index((reader, visit))]) for reader, visit in ROUTES[name]]
        readouts[item.id] = [{"layer": visit, "tokens": questions.token_strings(tokenizer, top.tolist())} for visit, top in lines]
    print(f"{questions.DATASET}: read {min(start + QUESTIONS_PER_REQUEST, len(items))} of {len(items)} questions", flush=True)

questions.write(items, readouts)
print(f"{questions.DATASET}: wrote {len(readouts)} questions")
