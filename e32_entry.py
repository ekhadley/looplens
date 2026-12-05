#%% E32: the v4 entry (looped-lens-challenge/submission_v4): the v3 entry (submission_v3_rs) with E31's two-step arithmetic lens and gate.
# a2 is sup-logit-a2wtr119318-r256o (box run e31w-c) at visits 42-47 and the gate is gate44w-c, both trained at the last token; gen and rs are v3's.
#   python e32_entry.py export          weights/v4.safetensors, uploaded to the private repo eekay/looplens-sup as v4/lens.safetensors
#   python e32_entry.py ndif <dir>      a few test questions in the entry's question format under <dir>/in, to run with the entry on NDIF
#   python e32_entry.py compare <dir>   the NDIF readouts against the local ones, and the route taken
import sys

from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from mechtools import *

from utils import tok

PATH = "weights/v4.safetensors"
A2, GATE = "e31w-c", "gate44w-c"
A2_VISITS = list(range(42, 48))

if sys.argv[1] == "export":
    W = load_file(hf_hub_download("eekay/looplens-sup", "v3-rs/lens.safetensors"))
    old = sorted(k for k in W if k.startswith("a2.") or k.startswith("gate."))
    W = {k: v for k, v in W.items() if k not in old}
    with safe_open(f"runs/sup/{A2}.safetensors", "pt") as f:
        assert json.loads(f.metadata()["cfg"])["base"] == "logit", A2
        P = {k: f.get_tensor(k) for k in ("A", "B", "b", "alpha")}
    for v in A2_VISITS:
        W |= {f"a2.v{v}.A": P["A"][v].half().contiguous(), f"a2.v{v}.B": P["B"][v].half().contiguous(), f"a2.v{v}.b": P["b"][v].half().contiguous(), f"a2.v{v}.alpha": P["alpha"][v].reshape(1).half()}
    with safe_open(f"runs/sup/{GATE}.safetensors", "pt") as f:
        groups = json.loads(f.metadata()["groups"])
        W |= {"gate.W": f.get_tensor("W").cpu().float().contiguous(), "gate.c": f.get_tensor("c").cpu().float().contiguous()}
    assert groups.index("arith2") == 1, groups  # the entry's GATE_SUM
    new = sorted(k for k in W if k.startswith("a2.") or k.startswith("gate."))
    assert new == old, (new, old)
    save_file(W, PATH, metadata={"from": f"v3-rs/lens.safetensors with a2 from {A2} (fp16) and the gate {GATE}", "gate_groups": json.dumps(groups)})
    HfApi().upload_file(path_or_fileobj=PATH, path_in_repo="v4/lens.safetensors", repo_id="eekay/looplens-sup")
    print(f"{green}uploaded {PATH} ({os.path.getsize(PATH) / 1e6:.0f} MB) to eekay/looplens-sup/v4/lens.safetensors; replaced {len(old)} keys; gate groups {groups}{endc}")

#%% ndif <dir>: small-operand and bank arithmetic in the renders E23 keeps for A, plus plain two-hop, typo and chat readout questions, which must not take the a2 route
PICK = [("arith2s", "arith2s-eq", 3), ("arith2s", "arith2s-eqnl", 3), ("arith2s", "arith2s-teq", 2), ("arith2s", "arith2s-tight", 2), ("arith2", "arith2-eq", 2), ("arith2t", "arith2t-eqnl", 2), ("arith2b", "arith2-tight", 2), ("clean", "multihop", 4), ("clean", "typo", 2), ("clean", "readout", 2)]
if sys.argv[1] == "ndif":
    os.makedirs(f"{sys.argv[2]}/in", exist_ok=True)
    rows = []
    for s, fam, n in PICK:
        qs = [q for q in map(json.loads, open(f"data/{s}.jsonl")) if q["family"] == fam]
        for q in qs[::max(1, len(qs) // n)][:n]:
            ids = tok(q["model_input"], add_special_tokens=False)["input_ids"]
            rows.append(q | {"read_position": len(ids) - 1, "read_token": tok.decode([ids[-1]]) or tok.convert_ids_to_tokens(ids[-1]), "e32_set": s})
    with open(f"{sys.argv[2]}/in/questions.jsonl", "w") as f:
        f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in rows)
    print(f"{len(rows)} questions: {Counter((q['e32_set'], q['family']) for q in rows)}")

#%% compare <dir>: arithmetic questions must take the a2 route (visits 42-47) and match E31's local e31w-c readouts at the last token; the others must not take it
if sys.argv[1] == "compare":
    qs = {q["id"]: q for q in map(json.loads, open(f"{sys.argv[2]}/in/questions.jsonl"))}
    got = {r["id"]: {x["layer"]: x["tokens"] for x in r["readouts"]} for r in map(json.loads, open(f"{sys.argv[2]}/out/readouts.jsonl"))}
    assert set(got) == set(qs), (len(got), len(qs))
    same, top, ok = [], [], 0
    for i, per_visit in got.items():
        s = qs[i]["e32_set"]
        arith = s.startswith("arith2")
        is_a2 = sorted(per_visit) == A2_VISITS
        ok += is_a2 == arith
        line = f"{i:50s} {'a2 ' if is_a2 else 'not a2'} {'ok' if is_a2 == arith else 'WRONG ROUTE'}"
        if arith and is_a2:
            local_toks = json.load(open(f"runs/lineups/{s}_e31c_{A2}_tokens.json"))[i]
            sh = [len(set(per_visit[v]) & set(local_toks[str(v)])) / 10 for v in A2_VISITS]
            tp = [per_visit[v][0] == local_toks[str(v)][0] for v in A2_VISITS]
            same += sh; top += tp
            line += f"; shared top-10 {np.mean(sh):.0%}, same top {np.mean(tp):.0%}; v45 NDIF {per_visit[45][:3]} local {local_toks['45'][:3]}; gold {qs[i].get('gold', qs[i].get('answer'))}"
        print(line)
    print(f"{len(got)} questions: expected route on {ok}; a2 readouts share {np.mean(same):.1%} of top-10 tokens with the local ones, same top token {np.mean(top):.1%}")
