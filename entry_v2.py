#%% The v2 entry (looped-lens-challenge/submission_v2): its weights, a check of its lens code against lineups.py's, and its readouts on the test sets.
# The entry reads one position per question (for a chat prompt the <|content_text|> token appended after <|message_model|>, for plain text the last token) with two
# sup lenses on the logit lens (box_sup.py): a general one, and one for two-step arithmetic that a linear gate on the state entering visit 44 switches to.
#   python entry_v2.py export    runs/sup/v2-routed.safetensors, uploaded to the private repo eekay/looplens-sup as v2-routed/lens.safetensors
#   python entry_v2.py check     the entry's lens functions on the box's test states against lineups.py's readouts
import json
import sys

from huggingface_hub import HfApi
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from mechtools import *

from utils import tok, U, local
sys.path.insert(0, "looped-lens-challenge/submission_v2")
import lenses as entry_lenses  # the entry's lens functions

LENSES = {"gen": ("gen2-L-a1", [12, 24, 36, 43, 44, 45, 46, 47]), "a2": ("a2x-L", [42, 43, 44, 45, 46, 47])}  # the entry's name for a lens -> (box run in runs/sup/, the visits the entry may read with it)
GATE = "gate44"
PATH = "runs/sup/v2-routed.safetensors"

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
    save_file(out, PATH, metadata={"lenses": json.dumps(LENSES), "gate": GATE, "gate_groups": json.dumps(groups)})
    print(f"gate groups {groups}: the entry's GATE_A2 is {groups.index('arith2')}")
    api = HfApi()
    api.create_repo("eekay/looplens-sup", private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=PATH, path_in_repo="v2-routed/lens.safetensors", repo_id="eekay/looplens-sup")
    print(f"{green}uploaded {PATH} ({os.path.getsize(PATH) / 1e6:.0f} MB) to eekay/looplens-sup/v2-routed/lens.safetensors{endc}")

if sys.argv[1] == "check":  # the entry's fp16 lens code on the box's states at the read position, against the tokens lineups.py read with the full-precision lens
    W, VOCAB = load_file(PATH), tok.batch_decode([[i] for i in range(len(U))])
    for s in ["clean", "arith2"]:
        with safe_open(f"runs/sup/{s}_states.safetensors", "pt") as f:
            ids, H = json.loads(f.metadata()["ids"]), f.get_tensor("cstates")
        for name, (run, visits) in LENSES.items():
            ours = json.load(open(f"runs/lineups/{s}_{run}_tokens.json"))
            same, top = [], []
            for k in range(0, len(ids), 7):
                for v in visits:
                    got = entry_lenses.sup_lens(local, H[k, v].cuda(), {key: W[f"{name}.v{v}.{key}"] for key in ("A", "B", "b", "alpha")}).float().topk(10).indices.tolist()
                    got = [VOCAB[j] for j in got]
                    want = ours[ids[k]][str(v)]
                    same.append(len(set(got) & set(want)) / 10); top.append(got[0] == want[0])
            print(f"{s} {name}: the entry's top 10 shares {np.mean(same):.1%} of its tokens with lineups.py's, same top token {np.mean(top):.1%} (over {len(same)} readouts)")
        if s == "arith2":
            x = H[:, 44].float()
            kinds = ((x * x.pow(2).mean(-1, keepdim=True).rsqrt()) @ W["gate.W"].T + W["gate.c"]).argmax(-1)
            print(f"gate on arith2: {dict(Counter(kinds.tolist()))}; entry gate on the first state: {entry_lenses.gate(H[0, 44], {'W': W['gate.W'], 'c': W['gate.c']})}")
