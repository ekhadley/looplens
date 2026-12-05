#%% E91: the entry with coda readers in place of restart lines, looped-lens-challenge/submission_<tag>, built from submission_v11cut.
#   python e91_entry.py <tag> <reader file>      e.g. python e91_entry.py v12coda runs/e91/box/e91-coda.safetensors
# Lines: chat rsc 42-46; plain gen 12, 24, 36 and rsc 42-46; sum rsc 42-46 (E91's "coda 42-46 + stored" lineup: gen 44 and a2 44 drop out because rsc takes visit 44).
# rsc is the coda reader: the restart edit (lenses.restart) applied to the state entering visits 42-46, after which the rest of the coda runs, so main.py runs it on its
# restart path unchanged. The gate still reads the state entering 44 in the first pass.
# The lens file is v11cut's (eekay/looplens-sup e87/v11cut/lens.safetensors) plus the reader's maps as rsc.v<visit>.X, .Y, .z in fp16 -> weights/e91_<tag>.safetensors and
# eekay/looplens-sup e91/<tag>/lens.safetensors (private).
import shutil
import sys

from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from mechtools import *

TAG, READER = sys.argv[1:3]
W = load_file(hf_hub_download("eekay/looplens-sup", "e87/v11cut/lens.safetensors"))
P, meta = load_file(READER), json.loads(safe_open(READER, "pt").metadata()["cfg"])
assert meta["kind"] == "coda" and meta["visits"] == [42, 43, 44, 45, 46], meta
W |= {f"rsc.v{v}.{x}": P[x][meta["visits"].index(v)].half().contiguous() for v in meta["visits"] for x in ("X", "Y", "z")}
out = f"weights/e91_{TAG}.safetensors"
save_file(W, out, metadata={"from": f"e87/v11cut/lens.safetensors with rsc from {os.path.basename(READER)} (arm {meta['arm']}), fp16"})
HfApi().upload_file(path_or_fileobj=out, path_in_repo=f"e91/{TAG}/lens.safetensors", repo_id="eekay/looplens-sup", repo_type="model")
src, dst = "looped-lens-challenge/submission_v11cut", f"looped-lens-challenge/submission_{TAG}"
shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True)
main = open(f"{dst}/main.py").read()
EDITS = [
    ('WEIGHTS = ("eekay/looplens-sup", "e87/v11cut/lens.safetensors")  # keys <lens>.v<visit>.A, .B, .b, .alpha for gen and a2, rsg.v<visit>.X, .Y, .z, and gate.W, gate.c',
     f'WEIGHTS = ("eekay/looplens-sup", "e91/{TAG}/lens.safetensors")  # keys <lens>.v<visit>.A, .B, .b, .alpha for gen and a2, rsc.v<visit>.X, .Y, .z, and gate.W, gate.c'),
    ('    "chat": [("rsg", 37), ("rsg", 38), ("rsg", 39), ("rsg", 40), ("gen", 44)],', '    "chat": [("rsc", 42), ("rsc", 43), ("rsc", 44), ("rsc", 45), ("rsc", 46)],'),
    ('    "plain": [("gen", 12), ("gen", 24), ("gen", 36), ("rsg", 37), ("rsg", 38), ("rsg", 39), ("rsg", 40), ("gen", 44)],',
     '    "plain": [("gen", 12), ("gen", 24), ("gen", 36), ("rsc", 42), ("rsc", 43), ("rsc", 44), ("rsc", 45), ("rsc", 46)],'),
    ('    "sum": [("rsg", 37), ("rsg", 38), ("rsg", 39), ("rsg", 40), ("a2", 44)],', '    "sum": [("rsc", 42), ("rsc", 43), ("rsc", 44), ("rsc", 45), ("rsc", 46)],'),
    ('VISITS = sorted({v for visits in READ.values() for v in visits})  # every visit the first pass reads, in the order the model runs them',
     'VISITS = sorted({v for visits in READ.values() for v in visits} | {44})  # every visit the first pass reads, in the order the model runs them; 44 is the gate\'s'),
    ('RESTART_LENSES = ("rsg",)', 'RESTART_LENSES = ("rsc",)'),
    ('# chat route is the v2 entry\'s with rsg lines added. The restart lines are rsg\'s (E55).',
     '# chat route is the v2 entry\'s with rsg lines added. E91 replaced every rsg line and the stored lines at 44 with rsc\'s lines at 42-46.'),
    ('''Three kinds of reader, each trained to name a different thing:''', '''Two kinds of reader, each trained to name a different thing:'''),
    ('''    a2    the same form: the value of the first step of a two-step sum (trained on one-digit to two-digit operands in 14 shapes, E31)\n''', ''),
    ('''    rsg   a restart reader: a trained edit of the state entering its visit at the read position (lenses.restart), after which the
          model's own later layers run on from the edited state; the readout is the model's final output. Trained on every kind of
          prompt at once (two-step sentences, two-step sums in symbols, words and chat, one-step questions, typos, other languages, E55)
          to name the hidden intermediate, or the answer where there is none. It runs the model's later layers, so its output also
          depends on the other positions and on the earlier blocks of the read position, not only on the edited state.''',
     '''    rsc   a coda reader: a trained edit of the state entering a visit of the last block (42-46) at the read position (lenses.restart),
          after which the rest of the last block runs on from the edited state; the readout is the model's final output. Trained on
          rs-gen's prompts (two-step sentences, two-step sums in symbols, words and chat, one-step questions, typos, other languages,
          implied facts; E87, E91) to name the hidden intermediate, or the answer where there is none. With another prompt's state
          swapped in at the read position, its readout names that prompt's intermediate (E91's swap test).'''),
    ('''chat prompts and other plain text are read with gen and rsg, at different visits (ROUTES).''', '''chat prompts and other plain text are read with rsc, plain text also with gen, at different visits (ROUTES).'''),
    ('''copy j edited at the j-th restart visit of its route, whose final outputs are the rsg readouts.''', '''copy j edited at the j-th rsc visit of its route, whose final outputs are the rsc readouts.'''),
    ('A linear gate on the state entering visit GATE_VISIT says whether the prompt is a two-step sum; those are read with rsg and a2.', 'A linear gate on the state entering visit GATE_VISIT says whether the prompt is a two-step sum; those are read with rsc alone.'),
]
for a, b in EDITS:
    assert main.count(a) == 1, a
    main = main.replace(a, b)
open(f"{dst}/main.py", "w").write(main)
print(f"{green}{dst}: weights {out}, eekay/looplens-sup e91/{TAG}/lens.safetensors; {len(W)} tensors{endc}")
