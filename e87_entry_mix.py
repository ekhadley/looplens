#%% E87: the entry with restart readers mixed by visit, looped-lens-challenge/submission_<tag>, built from submission_v11cut (v10 with the cut lineup).
#   python e87_entry_mix.py <tag> <new reader file> <pass-2 reader file>
# Restart lines on the chat and plain routes: rsg (v10's reader) at 37 and 38, rsn (the new reader's maps) at 39 and 40, rsp (the pass-2 reader's maps) at 26 and 29. The sum route is v10's.
# The lens file is v10's (eekay/looplens-sup v9/lens.safetensors) plus the rsn and rsp maps in fp16 -> weights/e87_<tag>.safetensors and eekay/looplens-sup e87/<tag>/lens.safetensors (private).
import shutil
import sys

from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from mechtools import *

TAG, NEW, P2 = sys.argv[1:4]
W = load_file(hf_hub_download("eekay/looplens-sup", "v9/lens.safetensors"))
for name, f, use in [("rsn", NEW, (39, 40)), ("rsp", P2, (26, 29))]:
    P, visits = load_file(f), json.loads(safe_open(f, "pt").metadata()["visits"])
    W |= {f"{name}.v{v}.{x}": P[x][visits.index(v)].half().contiguous() for v in use for x in ("X", "Y", "z")}
out = f"weights/e87_{TAG}.safetensors"
save_file(W, out, metadata={"from": f"v9/lens.safetensors with rsn from {os.path.basename(NEW)} and rsp from {os.path.basename(P2)}, fp16"})
HfApi().upload_file(path_or_fileobj=out, path_in_repo=f"e87/{TAG}/lens.safetensors", repo_id="eekay/looplens-sup", repo_type="model")
src, dst = "looped-lens-challenge/submission_v11cut", f"looped-lens-challenge/submission_{TAG}"
shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True)
main = open(f"{dst}/main.py").read()
EDITS = [
    ('"e87/v11cut/lens.safetensors")  # keys <lens>.v<visit>.A, .B, .b, .alpha for gen and a2, rsg.v<visit>.X, .Y, .z, and gate.W, gate.c',
     f'"e87/{TAG}/lens.safetensors")  # keys <lens>.v<visit>.A, .B, .b, .alpha for gen and a2, <lens>.v<visit>.X, .Y, .z for rsg, rsn and rsp, and gate.W, gate.c'),
    ('    "chat": [("rsg", 37), ("rsg", 38), ("rsg", 39), ("rsg", 40), ("gen", 44)],', '    "chat": [("rsp", 26), ("rsp", 29), ("rsg", 37), ("rsg", 38), ("rsn", 39), ("rsn", 40), ("gen", 44)],'),
    ('    "plain": [("gen", 12), ("gen", 24), ("gen", 36), ("rsg", 37), ("rsg", 38), ("rsg", 39), ("rsg", 40), ("gen", 44)],',
     '    "plain": [("gen", 12), ("gen", 24), ("gen", 36), ("rsp", 26), ("rsp", 29), ("rsg", 37), ("rsg", 38), ("rsn", 39), ("rsn", 40), ("gen", 44)],'),
    ('RESTART_LENSES = ("rsg",)', 'RESTART_LENSES = ("rsg", "rsn", "rsp")'),
    ("Three kinds of reader, each trained to name a different thing:", "Five readers, each trained to name a different thing:"),
    ("          depends on the other positions and on the earlier blocks of the read position, not only on the edited state.\n",
     "          depends on the other positions and on the earlier blocks of the read position, not only on the edited state.\n"
     "    rsn   a restart reader of the same form, trained on rsg's prompts and on prompts in which a text implies something it never names\n"
     "          (the kind of text, a season, a vehicle, a count) while the request asks for something else (E87)\n"
     "    rsp   the same as rsn, trained to edit the state on the second of the three passes through the looped layers (visits 26 and 29),\n"
     "          so the whole third pass and the last layers run on from the edited state\n"),
    ("chat prompts and other plain text are read with gen and rsg, at different visits (ROUTES).", "chat prompts and other plain text are read with gen, rsg, rsn and rsp, at different visits (ROUTES)."),
    ("copy j edited at the j-th restart visit of its route, whose final outputs are the rsg readouts.", "copy j edited at the j-th restart visit of its route, whose final outputs are the restart readouts."),
]
for a, b in EDITS:
    assert main.count(a) == 1, a
    main = main.replace(a, b)
open(f"{dst}/main.py", "w").write(main)
print(f"{green}{out} ({os.path.getsize(out) / 1e6:.1f} MB) uploaded as eekay/looplens-sup e87/{TAG}/lens.safetensors; entry {dst}{endc}")
