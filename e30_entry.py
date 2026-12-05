#%% E30: the boundary-rule entry (looped-lens-challenge/submission_v2_sp): its weights, a check of its lens code and read rule against e30_score.py's readouts, and NDIF checks.
# The entry is the v2 entry (routes, visits, gate visit) with lenses and gate retrained under the boundary rule (gen2bdnl-L-a1, a2xbd-L, gate44bd; box_sup.py on e30_box.py trainbd states).
#   python e30_entry.py export          runs/sup/v2-bd-routed.safetensors, uploaded to the private repo eekay/looplens-sup as v2-bd-routed/lens.safetensors
#   python e30_entry.py check           the entry's read rule against e30_score.py's, and its fp16 lens code on the box states against lineups.py's readouts
#   python e30_entry.py ndif <dir>      a few test questions in the entry's question format under <dir> (dataset folders), to run with the entry on NDIF
#   python e30_entry.py compare <dir>   the NDIF readouts against the local ones
import sys

from huggingface_hub import HfApi
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from mechtools import *

from utils import tok, U, local
sys.path.insert(0, "looped-lens-challenge/submission_v2_sp")
import lenses as entry_lenses  # the entry's lens functions

LENSES = {"gen": ("gen2bdnl-L-a1", [12, 24, 36, 43, 44, 45, 46, 47]), "a2": ("a2xbd-L", [42, 43, 44, 45, 46, 47])}  # the entry's name for a lens -> (box run in runs/sup/, the visits it reads)
GATE = "gate44bd"
PATH = "runs/sup/v2-bd-routed.safetensors"
SPACE, PUNCT = 220, (".", ",", ":", ";", "?", "!")
REPLY, TEXT = (tok.convert_tokens_to_ids(x) for x in ("<|message_model|>", "<|content_text|>"))

def read_ids(ids):
    """The entry's read rule (submission_v2_sp/main.py), copied: the ids the model runs on, whose last is read."""
    if ids[-1] == REPLY: return ids + [TEXT]
    last = tok.decode([ids[-1]])
    return ids + [SPACE] if ids[-1] != SPACE and ((last[:1] == " " and last.strip()) or last in PUNCT) else ids

if sys.argv[1] == "export":
    out = {}
    for name, (run, visits) in LENSES.items():
        with safe_open(f"runs/sup/{run}.safetensors", "pt") as f:
            assert json.loads(f.metadata()["cfg"])["base"] == "logit", run
            P = {k: f.get_tensor(k) for k in ("A", "B", "b", "alpha")}
        for v in visits:
            out |= {f"{name}.v{v}.A": P["A"][v].half().contiguous(), f"{name}.v{v}.B": P["B"][v].half().contiguous(), f"{name}.v{v}.b": P["b"][v].half().contiguous(), f"{name}.v{v}.alpha": P["alpha"][v].reshape(1).half()}
    with safe_open(f"runs/sup/{GATE}.safetensors", "pt") as f:
        groups = json.loads(f.metadata()["groups"])
        out |= {"gate.W": f.get_tensor("W").cpu().contiguous(), "gate.c": f.get_tensor("c").cpu().contiguous()}
    assert groups.index("arith2") == 1, groups  # the entry's GATE_SUM
    save_file(out, PATH, metadata={"lenses": json.dumps(LENSES), "gate": GATE, "gate_groups": json.dumps(groups)})
    api = HfApi()
    api.upload_file(path_or_fileobj=PATH, path_in_repo="v2-bd-routed/lens.safetensors", repo_id="eekay/looplens-sup")
    print(f"{green}uploaded {PATH} ({os.path.getsize(PATH) / 1e6:.0f} MB) to eekay/looplens-sup/v2-bd-routed/lens.safetensors; gate groups {groups}{endc}")

if sys.argv[1] == "check":
    # the rule: the entry's read_ids against the e30_box.py boundary rule's choice of the space-rule or current-rule token, on every test prompt
    for s in ["clean", "cand", "arith2", "arith2b", "arith2t", "e30nlsel"]:
        rows = [json.loads(l) for l in open(f"data/{s}.jsonl")]
        n_app = 0
        for q in rows:
            ids = tok(q["model_input"], add_special_tokens=False)["input_ids"]
            got = read_ids(ids)
            last = tok.decode([ids[-1]])
            box = ids[-1] == REPLY or ids[-1] == SPACE or (last[:1] == " " and last.strip() != "") or last in PUNCT  # e30_box.py boundary(), with chat
            assert (len(got) > len(ids)) == (box and ids[-1] != SPACE), q["id"]
            n_app += len(got) > len(ids) and ids[-1] != REPLY
        print(f"{s}: the entry's rule matches e30_box.py's on all {len(rows)} prompts; it appends 220 to {n_app}")
    # the lens code: fp16 weights through the entry's sup_lens on the states read under the boundary rule, against lineups.py's full-precision readouts
    W, VOCAB = load_file(PATH), tok.batch_decode([[i] for i in range(len(U))])
    for s in ["clean", "arith2b"]:
        rows = [json.loads(l) for l in open(f"data/{s}.jsonl")]
        files = {tag: safe_open(f"runs/sup/{s}_{tag}_states.safetensors", "pt") for tag in ("e30c", "e30s")}
        for name, (run, visits) in LENSES.items():
            same, top = [], []
            for tag in ("e30c", "e30s"):
                if not os.path.exists(f"runs/lineups/{s}_{tag}_{run}_tokens.json"): continue  # a2 is never read on clean: the gate takes none of it
                ours = json.load(open(f"runs/lineups/{s}_{tag}_{run}_tokens.json"))
                H = files[tag].get_slice("cstates")
                for k in range(0, len(rows), 9):
                    ids = tok(rows[k]["model_input"], add_special_tokens=False)["input_ids"]
                    appended = len(read_ids(ids)) > len(ids) or ids[-1] == SPACE
                    if (tag == "e30s") != appended: continue
                    for v in visits:
                        got = entry_lenses.sup_lens(local, H[k:k + 1][0, v].cuda(), {key: W[f"{name}.v{v}.{key}"] for key in ("A", "B", "b", "alpha")}).float().topk(10).indices.tolist()
                        got, want = [VOCAB[j] for j in got], ours[rows[k]["id"]][str(v)]
                        same.append(len(set(got) & set(want)) / 10); top.append(got[0] == want[0])
            print(f"{s} {name}: the entry's top 10 shares {np.mean(same):.1%} of its tokens with lineups.py's, same top token {np.mean(top):.1%} (over {len(same)} readouts)")

#%% ndif <dir>: 32 test questions in the entry's question format, as <dir>/in/questions.jsonl: chat readouts, plain two-hop (220 appended), typo (mostly not), other
# languages, `{e} =` (appended), `{t}=` (not), `{e} =\n` (not) and `{e} = ` (already 220). Run the entry on them with run_ndif.sh-style environment variables (see the log).
PICK = [("clean", "readout", 4), ("clean", "multihop", 6), ("clean", "typo", 6), ("clean", "multilingual", 3), ("arith2b", "arith2-eqn", 4), ("arith2b", "arith2-tight", 3), ("arith2t", "arith2t-eqnl", 4), ("arith2", "arith2-eq", 2)]
if sys.argv[1] == "ndif":
    os.makedirs(f"{sys.argv[2]}/in", exist_ok=True)
    rows = []
    for s, fam, n in PICK:
        qs = [q for q in map(json.loads, open(f"data/{s}.jsonl")) if q["family"] == fam]
        for q in qs[::max(1, len(qs) // n)][:n]:
            ids = tok(q["model_input"], add_special_tokens=False)["input_ids"]
            rows.append(q | {"read_position": len(ids) - 1, "read_token": tok.decode([ids[-1]]) or tok.convert_ids_to_tokens(ids[-1]), "e30_set": s})
    with open(f"{sys.argv[2]}/in/questions.jsonl", "w") as f:
        f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in rows)
    print(f"{len(rows)} questions: {Counter((q['e30_set'], q.get('render', q['family'])) for q in rows)}")

#%% compare <dir>: the NDIF readouts in <dir>/out/readouts.jsonl against the local readouts of the same lens at the same token (the boundary rule's), and the route taken
if sys.argv[1] == "compare":
    qs = {q["id"]: q for q in map(json.loads, open(f"{sys.argv[2]}/in/questions.jsonl"))}
    got = {r["id"]: {x["layer"]: x["tokens"] for x in r["readouts"]} for r in map(json.loads, open(f"{sys.argv[2]}/out/readouts.jsonl"))}
    gates = {}
    same, top, routes = [], [], 0
    for i, per_visit in got.items():
        q, s = qs[i], qs[i]["e30_set"]
        ids = tok(q["model_input"], add_special_tokens=False)["input_ids"]
        tag = "e30s" if len(read_ids(ids)) > len(ids) or ids[-1] == SPACE else "e30c"
        if (s, tag) not in gates:
            with safe_open(f"runs/sup/{GATE}.safetensors", "pt") as f:
                W, c = f.get_tensor("W"), f.get_tensor("c")
            with safe_open(f"runs/sup/{s}_{tag}_states.safetensors", "pt") as f:
                order, x = json.loads(f.metadata()["ids"]), f.get_tensor("cstates")[:, 44].float()
            gates[s, tag] = dict(zip(order, ((x * x.pow(2).mean(-1, keepdim=True).rsqrt()) @ W.T + c).argmax(-1).tolist()))
        chat = ids[-1] == REPLY
        name = "a2" if gates[s, tag][i] == 1 else "gen"
        want_visits = LENSES["a2"][1] if name == "a2" else [44, 45, 46, 47] if chat else LENSES["gen"][1]
        routes += sorted(per_visit) == want_visits
        local_toks = json.load(open(f"runs/lineups/{s}_{tag}_{LENSES[name][0]}_tokens.json"))[i]
        sh = [len(set(per_visit[v]) & set(local_toks[str(v)])) / 10 for v in per_visit if str(v) in local_toks]
        tp = [per_visit[v][0] == local_toks[str(v)][0] for v in per_visit if str(v) in local_toks]
        same += sh; top += tp
        print(f"{i:50s} {tag} {name:3s} route {'ok' if sorted(per_visit) == want_visits else 'DIFFERENT'}; shared top-10 {np.mean(sh):.0%}, same top {np.mean(tp):.0%}; v45 NDIF {per_visit.get(45, [])[:3]} local {local_toks.get('45', [])[:3]}")
    print(f"{len(got)} questions: expected route on {routes}; shared top-10 {np.mean(same):.1%}, same top token {np.mean(top):.1%}")
