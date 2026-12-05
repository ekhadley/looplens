import torch as t
from huggingface_hub import HfApi
from safetensors.torch import save_file

from mechtools import *

from box_utils import SEQ_LEN, SKIP_FIRST, load_model, fineweb_ids, run_visits

# A forward-only cache of the model's states over FineWeb, for training lenses without the model. On a box with the weights: python harvest_acts.py
# The 145 sources are those of box_utils.run_visits: index 0 is the embedding, 1+v the active block leaving visit v, 49+v the attention input at visit v, 97+v the MoE input at visit v. The final state is the output of llm.final_input.
# Shards keep the states at N_POS random positions per document, in three files: _out (sources 0 to 48, with the final state, positions and token ids), _attn (49 to 96) and _moe (97 to 144). stats.safetensors holds sums over every position from SKIP_FIRST on: enough for a least-squares map from any source to the final state.

FIRST_DOC = 160  # documents before this one are the J-lens fit's
N_SHARDS = 20
SHARD = 1024  # documents per shard
BATCH = 16
N_POS = 16
OUT = "runs/cache"
ACTS_REPO = "eekay/looplens-acts"

model, llm, tok = load_model()
os.makedirs(OUT, exist_ok=True)
api = HfApi()
api.create_repo(ACTS_REPO, repo_type="dataset", private=True, exist_ok=True)
ids = fineweb_ids(tok, FIRST_DOC, N_SHARDS * SHARD)
gen = t.Generator().manual_seed(0)
d = llm.config.hidden_size
xtx, xty = t.zeros(145, d, d, dtype=t.float64, device="cuda"), t.zeros(145, d, d, dtype=t.float64, device="cuda")
yty, sum_x, sum_y, n = t.zeros(d, d, dtype=t.float64, device="cuda"), t.zeros(145, d, dtype=t.float64, device="cuda"), t.zeros(d, dtype=t.float64, device="cuda"), 0

for s in range(N_SHARDS):
    sources, finals, positions = [], [], []
    for b in pbar(range(s * SHARD, (s + 1) * SHARD, BATCH), desc=f"shard {s}"):
        with t.no_grad(): srcs, final = run_visits(llm, ids[b:b + BATCH].cuda())
        x = t.stack([h.float() for h in srcs], 1)  # [batch, 145, seq, d]
        pos = t.stack([t.randperm(SEQ_LEN - SKIP_FIRST, generator=gen)[:N_POS].sort().values + SKIP_FIRST for _ in range(BATCH)])  # [batch, N_POS]
        rows = t.arange(BATCH)[:, None]
        sources.append(x[rows, :, pos].to(t.bfloat16).cpu())  # [batch, N_POS, 145, d]
        finals.append(final[rows, pos].cpu())
        positions.append(pos)
        xf, yf = x[:, :, SKIP_FIRST:].float(), final[:, SKIP_FIRST:].float()
        xtx += t.einsum("bvsd,bvse->vde", xf, xf)
        xty += t.einsum("bvsd,bse->vde", xf, yf)
        yty += t.einsum("bsd,bse->de", yf, yf)
        sum_x += xf.sum((0, 2))
        sum_y += yf.sum((0, 1))
        n += yf.shape[0] * yf.shape[1]
    x = t.cat(sources)
    files = {"out": {"sources": x[:, :, :49].contiguous(), "final": t.cat(finals), "pos": t.cat(positions), "ids": ids[s * SHARD:(s + 1) * SHARD]}, "attn": {"sources": x[:, :, 49:97].contiguous()}, "moe": {"sources": x[:, :, 97:].contiguous()}}
    for name, tensors in files.items():
        save_file(tensors, f"{OUT}/shard_{s:03d}_{name}.safetensors")
        api.upload_file(path_or_fileobj=f"{OUT}/shard_{s:03d}_{name}.safetensors", path_in_repo=f"cache/shard_{s:03d}_{name}.safetensors", repo_id=ACTS_REPO, repo_type="dataset")
        os.remove(f"{OUT}/shard_{s:03d}_{name}.safetensors")
    print(f"{green}shard {s} uploaded{endc}", flush=True)

save_file({"xtx": xtx.cpu(), "xty": xty.cpu(), "yty": yty.cpu(), "sum_x": sum_x.cpu(), "sum_y": sum_y.cpu()}, f"{OUT}/stats.safetensors", metadata={"n": str(n)})
api.upload_file(path_or_fileobj=f"{OUT}/stats.safetensors", path_in_repo="cache/stats.safetensors", repo_id=ACTS_REPO, repo_type="dataset")
print(f"{green}stats over {n} positions uploaded{endc}")
