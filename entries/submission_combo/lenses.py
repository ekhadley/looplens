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


def fetch(repository: str, filename: str, token: str | None = None, revision: str = "main") -> dict:
    """A lens's published weights, downloaded by NDIF itself: a dict of tensors.

    The starter lens has no weights and does not call this. A lens that does publishes them to
    the Hugging Face Hub as a safetensors file and calls this at the top of the session, before
    any trace, so that they are fetched once per request and never travel in it. The file is read
    straight into memory and nothing is left on NDIF's disk. NDIF has no Hugging Face token of
    its own, so a private repository needs yours passed as ``token``.
    """
    import urllib.request

    import safetensors.torch

    request = urllib.request.Request(f"https://huggingface.co/{repository}/resolve/{revision}/{filename}")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=600) as response:
        return safetensors.torch.load(response.read())


def sup_lens(model, h, w):
    """A lens trained on labels, on top of a J-lens: unembed(alpha * norm(J h) + B A rms(h) + b).

    ``w`` holds one visit's weights, on the CPU as ``fetch`` returns them: ``J`` [hidden, hidden],
    the visit's averaged Jacobian to the final state; ``A`` [rank, hidden] and ``B`` [hidden, rank],
    a low-rank map trained so that the readout names the answer; ``b`` [hidden]; ``alpha`` [].
    """
    x = h.float()
    base = model.model.language_model.norm((w["J"].to(h.device).float() @ x).to(h.dtype)).float()
    # NDIF spreads the model over several GPUs, and the norm's output is on the norm's GPU, which need not be h's.
    A, B, b, alpha = (w[k].to(base.device).float() for k in ("A", "B", "b", "alpha"))
    x = x.to(base.device)
    rms = x * x.pow(2).mean().rsqrt()
    return model.lm_head((alpha * base + B @ (A @ rms) + b).to(h.dtype))


def ink_lens(model, h, w):
    """Peter Lu's ink lens (huggingface.co/Peterlurf/ink-lens, MIT license): lm_head(alpha * norm(h) + B A rms(h) + b).

    A low-rank map trained on labels and added to the logit lens. ``w`` holds one visit's weights as ``fetch`` returns them:
    ``A`` [rank, hidden], ``B`` [hidden, rank], ``b`` [hidden], ``alpha`` [].
    """
    base = model.model.language_model.norm(h).float()
    A, B, b, alpha = (w[k].to(base.device).float() for k in ("A", "B", "b", "alpha"))
    x = h.float().to(base.device)
    rms = x * x.pow(2).mean().rsqrt()
    return model.lm_head((alpha * base + B @ (A @ rms) + b).to(h.dtype))


def jlens(model, h, J):
    """A J-lens: the logit lens applied to J h, where J [hidden, hidden] is the visit's averaged Jacobian to the final state."""
    return logit_lens(model, (J.to(h.device).float() @ h.float()).to(h.dtype))
