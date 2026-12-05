"""Read one dataset of questions on NDIF with lenses trained on labels, one lens per kind of prompt.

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

Three kinds of reader, each trained to name a different thing:
    gen   unembed(alpha * norm(h) + B A rms(h) + b) on the state h entering a visit: the answer to a one-step question, or the fact a
          two-step sentence needs on the way to its answer
    a2    the same form: the value of the first step of a two-step sum (trained on one-digit to two-digit operands in 14 shapes, E31)
    rsg   a restart reader: a trained edit of the state entering its visit at the read position (lenses.restart), after which the
          model's own later layers run on from the edited state; the readout is the model's final output. Trained on every kind of
          prompt at once (two-step sentences, two-step sums in symbols, words and chat, one-step questions, typos, other languages, E55)
          to name the hidden intermediate, or the answer where there is none. It runs the model's later layers, so its output also
          depends on the other positions and on the earlier blocks of the read position, not only on the edited state.
A linear gate on the state entering visit GATE_VISIT says whether the prompt is a two-step sum; those are read with rsg and a2. Other
chat prompts and other plain text are read with gen and rsg, at different visits (ROUTES). Each question reports at most ten of the 48
layer visits.

    p2    the model's own output after two passes of the loop instead of three (E66, E75): one more copy of the prompt in the second
          pass, in which the coda (layers 18-23 and the final block mix) runs on pass 2's finished blocks in place of pass 3's: the
          active block leaving visit 29 (layer 17's output on its 2nd run) and pass 2's block-2 sum (layer 12's input on its 2nd run).
          With P2_WHERE = "all" this is done at every position, which is exactly the model run with two passes; every state it uses
          is from visit 29 or earlier. With "read" only the read position's blocks are replaced. Labelled 29. On same-type two-step
          questions it names the first step where the three-pass lines name the final answer.

Two forward passes per question: one on the prompt, which the gate and the gen and a2 readers read, and one on copies of the prompt,
copy j edited at the j-th restart visit of its route, whose final outputs are the rsg readouts, plus the p2 copy. The route is chosen
on NDIF from the gate's answer in the first pass.
"""

import os

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

import lenses
import questions

MODEL_ID = os.environ["MODEL_ID"]
WEIGHTS = ("eekay/looplens-sup", "v9/lens.safetensors")  # keys <lens>.v<visit>.A, .B, .b, .alpha for gen and a2, rsg.v<visit>.X, .Y, .z, and gate.W, gate.c
HF_TOKEN = os.environ["HF_TOKEN"]  # read here: the session block below runs on NDIF, which has no such variable. The repository is private.

# What each kind of prompt is read with: (reader, layer visit) per readout. The model has 24 layers, but layers 6-17 run three times per
# forward pass, so a token passes through 48 visits, numbered 0-47 in the order they run (lenses.visit_address). The plain-text route was
# chosen on the dev split of our local test set among ten lineups of gen and restart lines (E28); the sum route on the local two-step arithmetic tests (E29); the
# chat route is the v2 entry's with rsg lines added. The restart lines are rsg's (E55).
# p2 takes the place of gen 45 on the plain route, which has ten lines, and is added to the other two (E75, E78). Gen 45 was the plain line whose replacement by p2 scored best,
# chosen on either half of the plain-route questions of our local sets and the same on both (E78); gen 44 stays, since the gate reads visit 44, which counts toward the ten.
ROUTES = {
    "chat": [("rsg", 37), ("rsg", 38), ("rsg", 39), ("rsg", 40), ("gen", 44), ("gen", 45), ("gen", 46), ("gen", 47), ("p2", 29)],
    "plain": [("gen", 12), ("gen", 24), ("gen", 36), ("p2", 29), ("rsg", 37), ("rsg", 38), ("rsg", 39), ("rsg", 40), ("gen", 44), ("gen", 46)],
    "sum": [("p2", 29), ("rsg", 37), ("rsg", 38), ("rsg", 39), ("rsg", 40), ("a2", 44)],
}
P2_WHERE = {"p2": "all"}  # the p2 lines and where each patches the coda: "all" positions or the "read" position only
TEST_ALL_LINES = False  # for local tests only (E78): every route reads v10's lines and both p2 forms (p2 at every position as 29, p2r at the read position as 1029); more than ten lines
if TEST_ALL_LINES:
    ROUTES = {name: [x for x in route if x[0] != "p2"] for name, route in ROUTES.items()}
    ROUTES["plain"].append(("gen", 45))
    ROUTES = {name: route + [("p2", 29), ("p2r", 1029)] for name, route in ROUTES.items()}
    P2_WHERE = {"p2": "all", "p2r": "read"}
    questions.MAX_LAYERS = 20
READ = {name: sorted({v for route in ROUTES.values() for lens, v in route if lens == name}) for name in ("gen", "a2")}  # the visits each lens is applied at in the first pass
VISITS = sorted({v for visits in READ.values() for v in visits})  # every visit the first pass reads, in the order the model runs them
RESTART_LENSES = ("rsg", *P2_WHERE)  # the readers whose readout is the final output of a copy of the prompt in the second pass
RESTART = {name: sorted(((lens, v) for lens, v in route if lens in RESTART_LENSES), key=lambda x: x[1]) for name, route in ROUTES.items()}  # per route, the restart lines, one copy of the prompt each in the second pass
GATE_VISIT, GATE_SUM = 44, 1  # the visit whose state the gate reads, and the gate's index for a two-step sum
NOTURN_APPEND = True  # a chat prompt that ends after the user's turn has the model's turn opened (two tokens appended) and is read as chat
TOP = 10  # tokens reported per visit
COPY_TOKENS = 2048  # at most this many tokens (copies times prompt length) in one trace of the second pass
QUESTIONS_PER_REQUEST = 100  # one NDIF request runs this many questions, and fetches the weights once: a whole scored dataset (90 or 100), since each request waits in NDIF's queue afresh

assert GATE_VISIT in VISITS and all(len({v for _, v in route} | {GATE_VISIT}) <= questions.MAX_LAYERS for route in ROUTES.values()), ROUTES
assert all(len({v for _, v in route}) == len(route) for route in ROUTES.values()), "one readout per visit"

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
                    restart = RESTART["sum" if kind == GATE_SUM else "chat" if c else "plain"]  # kind is the gate's answer from the trace above, a number on NDIF by now
                    if restart:  # the second pass: copy j of the prompt is edited at the j-th restart line's visit and the rest of the model runs on
                        step, tops = max(1, COPY_TOKENS // ids.shape[1]), []  # a long prompt's copies run in several traces, so that one trace's attention fits on NDIF's GPUs
                        for s in range(0, len(restart), step):
                            copies = ids.repeat(len(restart[s : s + step]), 1)
                            chunk = restart[s : s + step]
                            p2 = [(j, P2_WHERE[lens]) for j, (lens, _) in enumerate(chunk) if lens in P2_WHERE]
                            with model.trace({"input_ids": copies, "attention_mask": torch.ones_like(copies)}, logits_to_keep=1) as tracer:
                                if p2:  # pass 2's finished blocks, read in the order the model runs: layer 12's input and layer 17's output on their 2nd run
                                    for _ in tracer.iter[1]:
                                        block2 = lenses.layers(model)[12].inputs[0][0].clone()
                                    for _ in tracer.iter[1]:
                                        block3 = lenses.layers(model)[17].output.clone()
                                for j, (lens, visit) in enumerate(chunk):
                                    if lens in P2_WHERE: continue
                                    layer, run = edit_address[visit]
                                    for _ in tracer.iter[run]:
                                        out = lenses.layers(model)[layer].output
                                        out[j, -1] = lenses.restart(out[j, -1], {k: weights[f"{lens}.v{visit}.{k}"] for k in ("X", "Y", "z")})
                                if p2:  # the coda's input, edited in place: the forward pass keeps these same tensors as its active block and block list, so the rest of the coda and the final block mix see pass 2's blocks too
                                    for _ in tracer.iter[0]:
                                        for j, where in p2:
                                            lenses.two_pass(lenses.layers(model)[18].inputs[0], j, block2, block3, where)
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
        name = "sum" if kind == GATE_SUM else "chat" if c else "plain"
        lines = [(visit, restart_top[RESTART[name].index((lens, visit))] if lens in RESTART_LENSES else per_visit[lens, visit]) for lens, visit in sorted(ROUTES[name], key=lambda x: x[1])]
        readouts[item.id] = [{"layer": visit, "tokens": questions.token_strings(tokenizer, top.tolist())} for visit, top in lines]
    print(f"{questions.DATASET}: read {min(start + QUESTIONS_PER_REQUEST, len(items))} of {len(items)} questions", flush=True)

questions.write(items, readouts)
print(f"{questions.DATASET}: wrote {len(readouts)} questions")
