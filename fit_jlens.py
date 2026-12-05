import sys
import time
import types

import torch as t
from huggingface_hub import HfApi
from safetensors.torch import load_file, save_file

from mechtools import *

from box_utils import SKIP_FIRST, load_model, fineweb_ids, run_visits, jacobian, experts_forward

# Fits a J-lens with the final state as its target, on a box with the model's weights. From the repo root:
#   python fit_jlens.py check    the load, the hooks and the estimator against known answers, then timing
#   python fit_jlens.py fit      the fit, uploaded chunk by chunk
# The 145 sources are those of box_utils.run_visits: index 0 is the embedding, 1+v the active block leaving visit v, 49+v the attention input at visit v, 97+v the MoE input at visit v.

STAGE = sys.argv[1]
N_PROMPTS = 160
CHUNK = 16  # prompts per saved sum
COT_BATCH = 128  # output dimensions per backward pass
NAME = f"jlens-final-fw{N_PROMPTS}"  # the lens name, and its folder in both Hub repos
OUT = f"runs/{NAME}"
JLENS_REPO = "eekay/looplens-jlens"
ACTS_REPO = "eekay/looplens-acts"

api = HfApi()
api.create_repo(JLENS_REPO, private=True, exist_ok=True)  # before the model loads, so a token that cannot write fails at once
api.create_repo(ACTS_REPO, repo_type="dataset", private=True, exist_ok=True)
model, llm, tok = load_model()
for layer in llm.layers: layer.mlp.experts.forward = types.MethodType(experts_forward, layer.mlp.experts)
print(f"{cyan}weights on the GPU: {t.cuda.memory_allocated() / 1e9:.1f} GB{endc}")

if STAGE == "check":
    # the model predicts a sensible next token, and the hooked final state gives back its logits
    ids = tok("The capital of France is", return_tensors="pt", add_special_tokens=False)["input_ids"].cuda()
    with t.no_grad():
        logits = model(input_ids=ids).logits[0, -1].float()
        srcs, final = run_visits(llm, ids)
        mine = model.logit_softcap(model.lm_head(llm.norm(final).to(t.bfloat16)).float())[0, -1]
    print(f"{cyan}next tokens: {[tok.decode([i]) for i in logits.topk(5).indices.tolist()]} | logits from the hooked final state differ by at most {(mine - logits).abs().max().item():.3f}{endc}")

    # the states match NDIF's. runs/ndif_check.pt holds one practice question from acts/practice.pt: the input to each visit, where visits 18 and 30 get the same tensor as visit 6
    chk = t.load("runs/ndif_check.pt")
    with t.no_grad(): srcs, final = run_visits(llm, chk["ids"].cuda())
    mine = t.stack(srcs[:48])[:, 0].float().cpu()  # the embedding, then the outputs of visits 0 to 46
    mine[18] = mine[30] = mine[6]
    theirs = chk["acts"].float()
    rel = (mine - theirs).norm(dim=(1, 2)) / theirs.norm(dim=(1, 2))
    print(f"{cyan}visit inputs against NDIF: relative difference median {rel.median().item():.4f}, max {rel.max().item():.4f} at visit {rel.argmax().item()}{endc}")

    # the batched backward against the J-lens reference code's method, which replicates the prompt and gives each copy its own one-hot
    ids = fineweb_ids(tok, 0, 1).cuda()
    srcs, final = run_visits(llm, ids.expand(4, -1), grad=True)
    valid = t.arange(SKIP_FIRST, ids.shape[1] - 1, device="cuda")
    cot = t.zeros_like(final)
    cot[t.arange(4, device="cuda")[:, None], valid[None, :], t.arange(4, device="cuda")[:, None]] = 1
    t0 = time.perf_counter()
    grads = t.autograd.grad(final, srcs, cot)
    replicated = t.stack([g[:, valid].float().mean(1) for g in grads]).cpu()
    print(f"{cyan}replicated: {(time.perf_counter() - t0) / 4:.3f} s per row, peak {t.cuda.max_memory_allocated() / 1e9:.1f} GB{endc}")
    del srcs, final, grads, cot
    for cot_batch in (4, 32, 128):  # ascending, so running out of memory ends the check with the smaller sizes already printed
        t.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        J_mean, J_last, srcs, final = jacobian(llm, ids, cot_batch, n_rows=cot_batch)
        per_row = (time.perf_counter() - t0) / cot_batch
        diff = ((J_mean[:, :4] - replicated).norm() / replicated.norm()).item()
        print(f"{cyan}batched, {cot_batch} rows per backward: {per_row:.3f} s per row, {per_row * 2304 / 60:.1f} min per prompt, {per_row * 2304 * N_PROMPTS / 3600:.1f} h for {N_PROMPTS} prompts, peak {t.cuda.max_memory_allocated() / 1e9:.1f} GB | first 4 rows differ from replicated by {diff:.1e}{endc}")

if STAGE == "fit":
    os.makedirs(OUT, exist_ok=True)
    ids = fineweb_ids(tok, 0, N_PROMPTS)
    for c in range(N_PROMPTS // CHUNK):
        if os.path.exists(f"{OUT}/sums_{c:03d}.safetensors"): continue  # a restarted run picks up at the first chunk without a sums file
        sum_mean, sum_last, sources, finals = 0, 0, [], []
        for i in range(c * CHUNK, (c + 1) * CHUNK):
            t0 = time.perf_counter()
            J_mean, J_last, srcs, final = jacobian(llm, ids[i:i + 1].cuda(), COT_BATCH)
            sum_mean, sum_last = sum_mean + J_mean, sum_last + J_last
            sources.append(srcs)
            finals.append(final)
            print(f"{gray}prompt {i + 1}/{N_PROMPTS}  {time.perf_counter() - t0:.0f} s  largest |J_mean| over sources {J_mean.norm(dim=(1, 2)).max().item() / 48:.3f} (Frobenius over sqrt d){endc}", flush=True)
        save_file({"sources": t.stack(sources), "final": t.stack(finals), "ids": ids[c * CHUNK:(c + 1) * CHUNK]}, f"{OUT}/acts_{c:03d}.safetensors")
        save_file({"J_mean": sum_mean, "J_last": sum_last}, f"{OUT}/sums_{c:03d}.safetensors", metadata={"n_prompts": str(CHUNK)})
        api.upload_folder(folder_path=OUT, path_in_repo=NAME, repo_id=ACTS_REPO, repo_type="dataset", allow_patterns="acts_*")  # every chunk on disk that the repo lacks, so a restart also sends what an earlier run saved
        api.upload_folder(folder_path=OUT, path_in_repo=NAME, repo_id=JLENS_REPO, allow_patterns="sums_*")
        print(f"{green}chunk {c} saved and uploaded{endc}", flush=True)

    # the lens: the mean over every prompt, in fp16
    total_mean, total_last = 0, 0
    for c in range(N_PROMPTS // CHUNK):
        sums = load_file(f"{OUT}/sums_{c:03d}.safetensors")
        total_mean, total_last = total_mean + sums["J_mean"], total_last + sums["J_last"]
    save_file({"J_mean": (total_mean / N_PROMPTS).half(), "J_last": (total_last / N_PROMPTS).half()}, f"{OUT}/jlens.safetensors", metadata={"n_prompts": str(N_PROMPTS)})
    api.upload_file(path_or_fileobj=f"{OUT}/jlens.safetensors", path_in_repo=f"{NAME}/jlens.safetensors", repo_id=JLENS_REPO)
    print(f"{green}lens saved and uploaded: {JLENS_REPO} {NAME}/jlens.safetensors{endc}")
