#%% E86: top 10 token ids of three lenses at all 48 visits and every token, for the visible questions of data/e84.jsonl and the user-modelling sets (states from e86_box.py).
#   python e86_tops.py [family ...]   -> runs/e86/tops/<family>.pt = {question id: int32 [lens, 48, tokens, 10]}, lenses in LENSES order
# Lenses: logit, jlens-final-fw160.mean, gen2-L-a1 (sup-logit-tr21522-r256oa, the general lens of every entry since v2). A chat prompt was harvested with <|content_text|> appended,
# so its last token is the entries' read position and the one before it is <|message_model|>.
import sys

from safetensors import safe_open

from mechtools import *

from utils import local, logit_lens, fitted_jlens
from lineups import sup_lens

LENSES = ["logit", "jmean", "gen"]
CHUNK = 24  # token positions per pass over the vocabulary
norm = local.model.language_model.norm
with safe_open(hf_hub_download("eekay/looplens-jlens", "jlens-final-fw160/jlens.safetensors"), "pt") as f:
    J = t.stack([f.get_slice("J_mean")[6 if u in (18, 30) else u] for u in range(48)]).cuda().float()
with safe_open("runs/sup/gen2-L-a1.safetensors", "pt", device="cuda") as f:
    P = {k: f.get_tensor(k).float() for k in ("A", "B", "b", "alpha")}
    assert json.loads(f.metadata()["cfg"])["base"] == "logit"

def scores(name: str, h: t.Tensor) -> t.Tensor:
    """h [48, p, d] -> [48, p, vocab]: utils.logit_lens, utils.fitted_jlens and lineups.sup_lens over several positions at once."""
    if name == "logit": return local.lm_head(norm(h))
    if name == "jmean": return local.lm_head(norm(t.einsum("vij,vpj->vpi", J, h.float()).bfloat16()))
    h = h.float()
    rms = h * h.pow(2).mean(-1, keepdim=True).rsqrt()
    return local.lm_head((P["alpha"][:, None, None] * norm(h.bfloat16()).float() + t.einsum("vdr,vre,vpe->vpd", P["B"], P["A"], rms) + P["b"][:, None]).bfloat16())

def tops(acts: t.Tensor) -> t.Tensor:
    with t.no_grad():
        return t.stack([t.cat([scores(name, acts[:, p:p + CHUNK].cuda()).float().topk(10).indices.int().cpu() for p in range(0, acts.shape[1], CHUNK)], 1) for name in LENSES])

if __name__ == "__main__":
    os.makedirs("runs/e86/tops", exist_ok=True)
    ref = {"logit": logit_lens, "jmean": fitted_jlens(range(48)), "gen": sup_lens("gen2-L-a1")[0]}
    for fam in sys.argv[1:] or sorted(f[:-12] for f in os.listdir("acts/e84") if f.endswith(".safetensors")):
        if os.path.exists(f"runs/e86/tops/{fam}.pt"): continue
        out = {}
        with safe_open(f"acts/e84/{fam}.safetensors", "pt") as f:
            for k, i in enumerate(pbar(list(f.keys()), desc=fam)):
                acts = f.get_tensor(i)
                out[i] = tops(acts)
                if k == 0:  # the batched lenses against the per-position ones they copy
                    for j, name in enumerate(LENSES):
                        want = ref[name](local, acts[:, -1].cuda()).float().topk(10).indices.int().cpu()
                        assert (out[i][j, :, -1] == want).float().mean() > 0.99, (fam, name)
        t.save(out, f"runs/e86/tops/{fam}.pt")
