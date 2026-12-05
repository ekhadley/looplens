import sys

import torch as t
from safetensors.torch import load_file
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask, create_sliding_window_causal_mask
from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance

from mechtools import *

from e91_box import CODA, D, by_length, cfg, ids_of, llm, model, readout, step, top_tokens, trunk  # loads the model; e91_box's own stages do not run for the stage name "arms"

# E114: what E91's swap-trained coda reader (e91-codas) needs in order to work. From the repo root on a box with the weights:
#   python e114_box.py arms <set> ...    top 10 of every arm of ARMS at visits 42-46 on data/<set>.jsonl (E92: its test split only) -> runs/e114/<set>_<arm>_tokens.json {id: {visit: top 10}},
#                                        and the coda block's mean weight in the final mix per arm and visit -> runs/e114/<set>_alpha.json
# Every arm reads the state entering visit u at the read position, may edit it, runs the rest of the coda and reads the model's output. An arm is (edit, window, zero, mix):
#   edit    None; "full": the reader's edit; "mean": rms(h) times the reader's mean edit direction on data/clean.jsonl, one fixed vector per visit (data/e114_mean.safetensors);
#           "noq": the reader's edit with its component along the final mix's query removed
#   window  the number of last positions the coda runs on (None: all of them; 1: the read position alone, so nothing but that position's state reaches the readout)
#   zero    {layer: paths} whose write at the read position is zeroed, "a" the attention path and "m" the MoE path (each after its short convolution)
#   mix     the final mix's weights: None, the model's own; "coda": all on the coda block; "nat": the unedited model's weights on the same prompt
ARMS = {
    "model": (None, None, {}, None), "codas": ("full", None, {}, None),
    "iso1-model": (None, 1, {}, None), "iso1-codas": ("full", 1, {}, None), "iso4-codas": ("full", 4, {}, None), "iso16-codas": ("full", 16, {}, None),
    "model-nomoe20": (None, None, {20: "m"}, None), "codas-nomoe19": ("full", None, {19: "m"}, None), "codas-nomoe20": ("full", None, {20: "m"}, None), "codas-nomoe21": ("full", None, {21: "m"}, None),
    "codas-noattn20": ("full", None, {20: "a"}, None), "codas-no20": ("full", None, {20: "am"}, None), "iso1-codas-nomoe20": ("full", 1, {20: "m"}, None),
    "codas-mean": ("mean", None, {}, None), "codas-noq": ("noq", None, {}, None), "model-codamix": (None, None, {}, "coda"), "codas-natmix": ("full", None, {}, "nat"),
}
OUT = "runs/e114"
os.makedirs(OUT, exist_ok=True)
P = {k: v.cuda().float() for k, v in load_file("runs/e91/e91-codas.safetensors").items()}
MEAN = load_file("data/e114_mean.safetensors")["mean"].cuda().float()  # [5 visits, d]
QHAT = llm.final_input.query.float() / llm.final_input.query.float().norm()
ZERO = {}  # layer -> the paths whose output at the read position the hooks below zero; set by tail for the length of one call

def zero_last(layer: int, path: str):
    def hook(module, args, out):
        if path in ZERO.get(layer, ""):
            out = out.clone()
            out[:, -1] = 0
            return out
    return hook

for layer in (19, 20, 21):
    llm.layers[layer].post_attention_convolution.register_forward_hook(zero_last(layer, "a"))
    llm.layers[layer].post_mlp_convolution.register_forward_hook(zero_last(layer, "m"))

def kw_for(x: t.Tensor, pos: t.Tensor):
    """Each layer's keyword arguments for a sequence shaped like x [b, n, d] at position ids pos [1, n], with no cache (e91_box.prep's, with the positions given)."""
    mk = dict(config=cfg, inputs_embeds=x, attention_mask=None, cache=None, position_ids=pos)
    masks = {"full_attention": create_causal_mask(**mk), "sliding_attention": create_sliding_window_causal_mask(**mk), "linear_attention": create_recurrent_attention_mask(**mk)}
    rel = {"full_attention": get_relative_distance(x, None, is_sliding=False), "sliding_attention": get_relative_distance(x, None, is_sliding=True)}
    return lambda L: dict(attention_mask=masks[L.attention_type], relative_distance=rel[L.attention_type], conv_mask=masks["linear_attention"], cache=None, position_ids=pos)

def edited(hs: t.Tensor, j: int, kind: str | None) -> t.Tensor:
    """hs with the read position's state edited by the reader's edit j, in the form kind."""
    if kind is None: return hs
    x = hs[:, -1].float()
    s = x.pow(2).mean(-1, keepdim=True).sqrt()
    e = s * (MEAN[j] if kind == "mean" else (x / s) @ P["X"][j] @ P["Y"][j] + P["z"][j])
    if kind == "noq": e = e - (e @ QHAT)[:, None] * QHAT
    hs = hs.clone()
    hs[:, -1] = (x + e).to(hs.dtype)
    return hs

def tail(hs: t.Tensor, bs: t.Tensor, u: int, window: int | None = None, zero: dict = {}) -> tuple[t.Tensor, t.Tensor]:
    """(active block, completed blocks) after the coda run from the state entering visit u, on the last `window` positions only, at their own position ids."""
    n = hs.shape[1]
    k = min(window or n, n)
    hs, bs = hs[:, n - k:], bs[:, n - k:]
    kw = kw_for(hs, t.arange(n - k, n, device=hs.device)[None])
    ZERO.update(zero)
    for L in range(u - 24, 24): hs, bs = step(llm.layers[L], hs, bs, kw)
    ZERO.clear()
    return hs, bs

def mix(hs: t.Tensor, bs: t.Tensor, weights: t.Tensor | None = None) -> tuple[t.Tensor, t.Tensor]:
    """llm.final_input at the last position, by hand: (the model's logits there [b, vocab], the mix weights [b, blocks], the coda block last). weights replaces the softmax weights."""
    S = llm.final_input.norm(t.cat([bs[:, -1], hs[:, -1, None]], -2).float())
    w = (S @ llm.final_input.query.float() / D ** 0.5).softmax(-1) if weights is None else weights
    h = (w[..., None] * S).sum(-2)
    return model.logit_softcap(model.lm_head(llm.norm(h).to(hs.dtype)).float()), w

if sys.argv[1] == "arms":
    for s in sys.argv[2:]:
        items = [(q, ids_of(q)) for q in map(json.loads, open(f"data/{s}.jsonl")) if s != "e92" or q["split"] == "test"]
        outs, alpha = {a: {} for a in ARMS}, {a: defaultdict(list) for a in ARMS}
        checked = False
        with t.no_grad():
            for ks in pbar(by_length([len(ids) for _, ids in items], 16, 6000), desc=s):
                got, ref, _ = trunk(t.tensor([items[k][1] for k in ks]), set(CODA))
                final = tail(*got[46], 46)
                mine, nat = mix(*final)
                if not checked:
                    by_module, by_hand = float((readout(*final) - ref).abs().max()), float((mine - ref).abs().max())
                    print(f"{cyan}{s}: max |logit diff| to the trunk's output: this tail with llm.final_input {by_module:.4f}, with the mix by hand {by_hand:.4f}{endc}", flush=True)
                    assert by_module < 0.1 and by_hand < 0.1
                    checked = True
                only_coda = t.zeros_like(nat)
                only_coda[:, -1] = 1
                forced = {None: None, "coda": only_coda, "nat": nat}
                for a, (ed, window, zero, mx) in ARMS.items():
                    for j, u in enumerate(CODA):
                        logits, w = mix(*tail(edited(got[u][0], j, ed), got[u][1], u, window, zero), forced[mx])
                        alpha[a][u] += w[:, -1].tolist()
                        top = top_tokens(logits)
                        for r, k in enumerate(ks): outs[a].setdefault(items[k][0]["id"], {})[u] = top[r]
        for a, out in outs.items(): json.dump(out, open(f"{OUT}/{s}_{a}_tokens.json", "w"), ensure_ascii=False)
        json.dump({a: {u: float(np.mean(v)) for u, v in d.items()} for a, d in alpha.items()}, open(f"{OUT}/{s}_alpha.json", "w"), indent=1)
        print(f"{green}{s}: {len(items)} questions read with {len(ARMS)} arms; coda weight in the final mix, model {np.mean(alpha['model'][44]):.3f}, codas by visit {[round(float(np.mean(alpha['codas'][u])), 3) for u in CODA]}{endc}", flush=True)
