#%% E81: the shippable mean vectors for E70's subtraction on the general lens (gen2-L-a1, sup-logit-tr21522-r256oa), which needs no test question.
#   python e81_vec.py    -> runs/e81/means.safetensors: keys tr.chat, tr.plain, fw, each [len(VISITS), 200058] fp32, the mean log-probabilities of the lens at each visit
# tr: the lens's own training prompts (data/train.jsonl, v2a, v2h; states from eekay/looplens-acts sup2/, cstates: the appended <|content_text|> for chat, the last token for plain text),
#     split by format; no label is used. fw: 3,008 FineWeb positions of cache shard 8 (E70's fw_states), one vector for both formats.
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file

from mechtools import *

from utils import local, norm, data

VISITS = [12, 24, 36, 42, 43, 44, 45, 46, 47]  # every visit any route of v8_plain or v10 reads with gen
TR = ("train", "v2a", "v2h")
with safe_open("runs/sup/gen2-L-a1.safetensors", "pt", device="cuda") as f:
    P = {k: f.get_tensor(k).float()[VISITS] for k in ("A", "B", "b", "alpha")}

def gen_lp(H):
    """[n, len(VISITS), vocab] log-probabilities of the general lens for states H [n, len(VISITS), d] (bf16), as lineups.sup_lens computes them."""
    h = H.cuda().float()
    rms = h * h.pow(2).mean(-1, keepdim=True).rsqrt()
    x = P["alpha"][:, None] * norm(H.cuda()).float() + t.einsum("vdr,vre,nve->nvd", P["B"], P["A"], rms) + P["b"]
    return local.lm_head(x.bfloat16()).float().log_softmax(-1)

def mean_lp(H, batch=16):
    with t.inference_mode():
        return sum(gen_lp(H[i:i + batch]).sum(0) for i in pbar(range(0, len(H), batch))) / len(H)

if __name__ == "__main__":
    ref = {"chat": [], "plain": []}
    for s in TR:
        qs = data.read_questions(f"data/{s}.jsonl")
        with safe_open(hf_hub_download("eekay/looplens-acts", f"sup2/{s}_states.safetensors", repo_type="dataset"), "pt") as f:
            ids, H = json.loads(f.metadata()["ids"]), f.get_tensor("cstates")[:, VISITS]
        chat = t.tensor([qs[i]["model_input"].endswith("<|message_model|>") for i in ids])
        ref["chat"].append(H[chat]); ref["plain"].append(H[~chat])
        print(f"{s}: {len(ids)} states, chat {int(chat.sum())}", flush=True)
    out = {f"tr.{c}": mean_lp(t.cat(ref[c])).cpu() for c in ref}
    with safe_open("acts/fwcache/cache/shard_008_out.safetensors", "pt") as f:  # as e70_contrast.fw_states: cache source u is the state entering visit u
        FW = f.get_slice("sources")[:188][:, :, VISITS].flatten(0, 1)
    out["fw"] = mean_lp(FW).cpu()
    save_file(out, "runs/e81/means.safetensors", metadata={"visits": json.dumps(VISITS), "n": json.dumps({"chat": sum(map(len, ref["chat"])), "plain": sum(map(len, ref["plain"])), "fw": len(FW)})})
    print({k: v.shape for k, v in out.items()})
