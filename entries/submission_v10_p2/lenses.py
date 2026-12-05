"""A token lens, written as functions that run inside an NDIF trace.

A lens here takes ``h``, the state entering one layer visit at the read position (a tensor of
shape [hidden]), and returns scores over the vocabulary ([vocabulary]). Everything in these
functions executes on NDIF; only the top ten token ids per visit are sent back.
"""


def layers(model):
    """The decoder layers: 24 of them, of which 6 to 17 run three times per forward pass."""
    return model.model.language_model.layers


def visit_address(config, visit: int) -> tuple[int, int]:
    """Where a layer visit happens: which layer, and which of that layer's runs (0, 1 or 2).

    One token passes through 48 visits, numbered 0 to 47 in the order they run: layers 0-5 once,
    then layers 6-17 three times over, then layers 18-23 once. ``config`` is the model's text
    configuration, which holds those numbers.
    """
    start, end, passes = config.loop_layer_index_start, config.loop_layer_index_end, config.loop_num_passes
    looped = end - start
    if not 0 <= visit < config.num_hidden_layers + looped * (passes - 1):
        raise ValueError(f"there is no layer visit {visit}")
    if visit < start:
        return visit, 0
    if visit < start + looped * passes:
        return start + (visit - start) % looped, (visit - start) // looped
    return visit - looped * (passes - 1), 0


def logit_lens(model, h):
    """The model's own final norm and unembedding, applied early. No trained weights.

    The model also soft-caps its logits, which does not change their order, so it is left out.
    """
    return model.lm_head(model.model.language_model.norm(h))


def fetch(repository: str, filename: str, token: str | None = None) -> dict:
    """A lens's published weights, downloaded by NDIF itself: a dict of tensors.

    The starter lens has no weights and does not call this. A lens that does publishes them to
    the Hugging Face Hub as a safetensors file and calls this at the top of the session, before
    any trace, so that they are fetched once per request and never travel in it. The file is read
    straight into memory and nothing is left on NDIF's disk. NDIF has no Hugging Face token of
    its own, so a private repository needs yours passed as ``token``.
    """
    import urllib.request

    import safetensors.torch

    request = urllib.request.Request(f"https://huggingface.co/{repository}/resolve/main/{filename}")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=600) as response:
        return safetensors.torch.load(response.read())


def sup_lens(model, h, w):
    """A lens trained on labels, on top of the logit lens: unembed(alpha * norm(h) + B A rms(h) + b).

    ``w`` holds one visit's weights, on the CPU as ``fetch`` returns them: ``A`` [rank, hidden] and
    ``B`` [hidden, rank], a low-rank map trained so that the readout names the answer; ``b`` [hidden];
    ``alpha`` [1].
    """
    base = model.model.language_model.norm(h).float()
    # NDIF spreads the model over several GPUs, and the norm's output is on the norm's GPU, which need not be h's.
    A, B, b, alpha = (w[k].to(base.device).float() for k in ("A", "B", "b", "alpha"))
    x = h.float().to(base.device)
    rms = x * x.pow(2).mean().rsqrt()
    return model.lm_head((alpha * base + B @ (A @ rms) + b).to(h.dtype))


def gate(h, w):
    """Which kind of prompt this is, from the state at one visit: the index of the largest of ``W rms(h) + c``.

    ``w`` holds ``W`` [kinds, hidden] and ``c`` [kinds], a logistic regression trained on prompts of known kind.
    """
    x = h.float().cpu()
    return int(((w["W"].float() @ (x * x.pow(2).mean().rsqrt())) + w["c"].float()).argmax())


def restart(h, w):
    """A restart reader's edit of the state entering its visit, at the read position: h + rms(h) ((h / rms(h)) X Y + z).

    The model's own later layers then run on from the edited state, and the readout is the model's
    final output, labelled with the visit. ``w`` holds ``X`` [hidden, 16], ``Y`` [16, hidden] and
    ``z`` [hidden], trained so that the output names the fact a two-step sentence needs on the way
    to its answer. h is a state of one row: [hidden].
    """
    x = h.float()
    X, Y, z = (w[k].to(x.device).float() for k in ("X", "Y", "z"))
    s = x.pow(2).mean().sqrt()
    return (x + s * ((x / s) @ X @ Y + z)).to(h.dtype)


def two_pass(coda_args, j, block2, block3, where):
    """Make the coda read pass 2's finished blocks instead of pass 3's, on row j, in place.

    ``coda_args`` are the first coda layer's positional inputs: the active block [batch, seq, hidden] (here pass 3's block-3 sum) and
    the completed blocks [batch, seq, 3, hidden] (the embedding, the prelude's sum and pass 3's block-2 sum). ``block2`` and ``block3``
    are pass 2's block-2 sum (layer 12's input on its 2nd run) and active block leaving visit 29 (layer 17's output on its 2nd run).
    The forward pass keeps these two tensors as its own state, so the change reaches every later coda layer and the final block mix.
    ``where`` is "all" (every position: the model run with two passes) or "read" (the last position only).
    """
    active, blocks = coda_args[0], coda_args[1]
    positions = slice(None) if where == "all" else slice(-1, None)
    active[j, positions] = block3[j, positions].to(active.device)
    blocks[j, positions, 2] = block2[j, positions].to(blocks.device)
