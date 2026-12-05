"""E106's diagnostic entry: submission_e104afwp's restart edit with a strength, for lines that edit a visit other than the one their reader was trained at."""


def layers(model):
    return model.model.language_model.layers


def visit_address(config, visit: int) -> tuple[int, int]:
    """Where a layer visit happens: which layer, and which of that layer's runs (0, 1 or 2)."""
    start, end, passes = config.loop_layer_index_start, config.loop_layer_index_end, config.loop_num_passes
    looped = end - start
    if visit < start:
        return visit, 0
    if visit < start + looped * passes:
        return start + (visit - start) % looped, (visit - start) // looped
    return visit - looped * (passes - 1), 0


def fetch(repository: str, filename: str, token: str | None = None) -> dict:
    import urllib.request

    import safetensors.torch

    request = urllib.request.Request(f"https://huggingface.co/{repository}/resolve/main/{filename}")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=600) as response:
        return safetensors.torch.load(response.read())


def restart(h, w, strength):
    """A restart reader's edit of the state h entering a visit, times a strength: h + strength * rms(h) ((h / rms(h)) X Y + z)."""
    x = h.float()
    X, Y, z = (w[k].to(x.device).float() for k in ("X", "Y", "z"))
    s = x.pow(2).mean().sqrt()
    return (x + strength * s * ((x / s) @ X @ Y + z)).to(h.dtype)
