#%% E55, the entry looped-lens-challenge/submission_v5_rsg (v5 with rs-gen in place of rs and rsa; VARIANT A keeps the gate's sum route, B drops it).
#   python e55_entry.py export    v5's lens file (eekay/looplens-sup v5-rsa2/lens.safetensors) plus rsg-r16 at 37-41 (fp16, keys rsg.v<visit>.X, .Y, .z) as weights/e55_v5-rsg.safetensors,
#                                 uploaded to eekay/looplens-sup v5-rsg/lens.safetensors (private)
#   python e55_entry.py compare   per family, each variant's harness run (runs/e55{A,B}_<set>) against v5's (runs/e48_v5{A,B,C}, cand_v5-rsa2_ndif, cand2_v5, shift_v5): passes, v5-only, new-only,
#                                 by one-token and multi-token gold (E53's n_any), and NDIF minutes per 100 questions; runs/e55_compare.json
#   python e55_entry.py rejudge   a second gpt-6-luna draw on cand's mlh, mlt and typoh for v5, A and B, and the paired counts where both draws agree; runs/e55_rejudge.json
import sys

from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from mechtools import *

from utils import tok, data
from lens_eval.run import evaluate

STAGE = sys.argv[1]

def n_any(g):
    return min(len(tok(v, add_special_tokens=False)["input_ids"]) for s in {g, g.lower(), g.title()} for v in (s, " " + s))

if STAGE == "export":
    W = load_file(hf_hub_download("eekay/looplens-sup", "v5-rsa2/lens.safetensors"))
    f = "runs/e55_box/rsg-r16.safetensors"
    P, visits = load_file(f), json.loads(safe_open(f, "pt").metadata()["visits"])
    for k, v in enumerate(visits):
        W |= {f"rsg.v{v}.{x}": P[x][k].half().contiguous() for x in ("X", "Y", "z")}
    save_file(W, "weights/e55_v5-rsg.safetensors", metadata={"from": "v5-rsa2/lens.safetensors (E29) and E55's rsg-r16, rsg maps in fp16"})
    HfApi().upload_file(path_or_fileobj="weights/e55_v5-rsg.safetensors", path_in_repo="v5-rsg/lens.safetensors", repo_id="eekay/looplens-sup", repo_type="model")
    print(f"{green}uploaded weights/e55_v5-rsg.safetensors ({os.path.getsize('weights/e55_v5-rsg.safetensors') / 1e6:.1f} MB) as eekay/looplens-sup v5-rsg/lens.safetensors{endc}")

if STAGE == "compare":
    V5 = {"A": "e48_v5A", "B": "e48_v5B", "C": "e48_v5C", "cand": "cand_v5-rsa2_ndif", "cand2": "cand2_v5", "shift": "shift_v5"}
    out = {}
    for s, old in V5.items():
        rows = {q["id"]: q for q in map(json.loads, open(f"runs/e55A_{s}/rows.jsonl"))}
        res = {"v5": {r["id"]: r["pass"] for r in map(json.loads, open(f"runs/{old}/results.jsonl")) if r["id"] in rows}}
        for v in "AB":
            if os.path.exists(f"runs/e55{v}_{s}/results.jsonl"):
                res[v] = {r["id"]: r["pass"] for r in map(json.loads, open(f"runs/e55{v}_{s}/results.jsonl"))}
                meta = json.load(open(f"runs/e55{v}_{s}/entry.json"))
                mins = (os.path.getmtime(f"runs/e55{v}_{s}/out/readouts.jsonl") - meta["started"]) / 60
                print(f"{gray}{s} variant {v}: {len(res[v])} questions in {mins:.1f} min ({mins / len(res[v]) * 100:.1f} min per 100, queue included){endc}")
        assert all(set(r) == set(rows) for r in res.values()), s
        for fam in dict.fromkeys(q["family"] for q in rows.values()):
            for part, keep in [("all", lambda g: True), ("one-token", lambda g: n_any(g) == 1), ("multi-token", lambda g: n_any(g) > 1)]:
                ids = [i for i, q in rows.items() if q["family"] == fam and keep(q["intermediate"])]
                if not ids: continue
                cell = {"n": len(ids), "v5": sum(res["v5"][i] for i in ids)}
                for v in "AB":
                    if v in res:
                        cell[v] = sum(res[v][i] for i in ids)
                        cell[f"v5only_{v}"] = sum(res["v5"][i] and not res[v][i] for i in ids)
                        cell[f"{v}only"] = sum(res[v][i] and not res["v5"][i] for i in ids)
                out[f"{s}|{fam}|{part}"] = cell
                print(f"{s:6s} {fam:12s} {part:11s} n {cell['n']:4d}  v5 {cell['v5']:4d}  " + "  ".join(f"{v} {cell[v]:4d} (v5-only {cell[f'v5only_{v}']}, {v}-only {cell[f'{v}only']})" for v in "AB" if v in cell))
    json.dump(out, open("runs/e55_compare.json", "w"), indent=1)

if STAGE == "rejudge":  # python e55_entry.py rejudge: a second gpt-6-luna draw on the noisy families (mlh, mlt, typoh) of cand, for v5 and both variants, into runs/e55_rejudge_<run>/; then
    # per family the passes in each draw and the paired counts on the questions where both of each entry's draws agree
    runs = {"v5": "cand_v5-rsa2_ndif", "A": "e55A_cand", "B": "e55B_cand"}
    qs = {i: q for i, q in data.read_questions("runs/e55A_cand/rows.jsonl").items() if q["family"] in ("mlh", "mlt", "typoh")}
    draws = {}
    for k, run in runs.items():
        got = {r["id"]: r["readouts"] for r in map(json.loads, open(f"runs/{run}/out/readouts.jsonl")) if r["id"] in qs}
        if not os.path.exists(f"runs/e55_rejudge_{run}/results.jsonl"):
            evaluate([{"id": i, "readouts": got[i]} for i in qs], name=f"e55_rejudge_{run}", model="gpt-6-luna", questions=qs, out_dir=f"runs/e55_rejudge_{run}")
        draws[k] = [{r["id"]: r["pass"] for r in map(json.loads, open(f)) if r["id"] in qs} for f in (f"runs/{run}/results.jsonl", f"runs/e55_rejudge_{run}/results.jsonl")]
    out = {}
    for fam in ("mlh", "mlt", "typoh"):
        ids = [i for i, q in qs.items() if q["family"] == fam]
        flips = {k: sum(d[0][i] != d[1][i] for i in ids) for k, d in draws.items()}
        for v in "AB":
            agree = [i for i in ids if draws["v5"][0][i] == draws["v5"][1][i] and draws[v][0][i] == draws[v][1][i]]
            cell = dict(n=len(ids), v5=[sum(d[i] for i in ids) for d in draws["v5"]], new=[sum(d[i] for i in ids) for d in draws[v]], flips_v5=flips["v5"], flips_new=flips[v], n_agree=len(agree),
                        v5only=sum(draws["v5"][0][i] and not draws[v][0][i] for i in agree), newonly=sum(draws[v][0][i] and not draws["v5"][0][i] for i in agree))
            out[f"{fam}|{v}"] = cell
            print(f"{fam:6s} variant {v}: v5 draws {cell['v5']}, {v} draws {cell['new']}; flips v5 {cell['flips_v5']}, {v} {cell['flips_new']}; on {len(agree)} questions where both draws of both agree: v5-only {cell['v5only']}, {v}-only {cell['newonly']}")
    json.dump(out, open("runs/e55_rejudge.json", "w"), indent=1)
