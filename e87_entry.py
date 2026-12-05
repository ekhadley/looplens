#%% E87: an entry that is submission_v10 with another restart reader.
#   python e87_entry.py <reader file> <tag> [cut]   v10's lens file (eekay/looplens-sup v9/lens.safetensors) with its rsg maps replaced by the reader's (a file of e87_box_restart.py or its
#                                              ancestors: X, Y, z stacked over the visits in its metadata; fp16) -> weights/e87_<tag>.safetensors, uploaded to eekay/looplens-sup
#                                              e87/<tag>/lens.safetensors (private), and looped-lens-challenge/submission_<tag>: v10's folder with WEIGHTS pointing at that file.
#                                              With cut, the chat and plain routes lose their stored-state lines at 45, 46 and 47 (E88's lineup).
import shutil
import sys

from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from mechtools import *

READER, TAG, CUT = sys.argv[1], sys.argv[2], sys.argv[3:] == ["cut"]
W = load_file(hf_hub_download("eekay/looplens-sup", "v9/lens.safetensors"))
P, visits = load_file(READER), json.loads(safe_open(READER, "pt").metadata()["visits"])
old = sorted(k for k in W if k.startswith("rsg."))
new = {f"rsg.v{v}.{x}": P[x][k].half().contiguous() for k, v in enumerate(visits) for x in ("X", "Y", "z")}
assert set(old) <= set(new) and all(W[k].shape == new[k].shape for k in old), (old, {k: tuple(v.shape) for k, v in new.items()})
W |= {k: new[k] for k in old}
out = f"weights/e87_{TAG}.safetensors"
save_file(W, out, metadata={"from": f"v9/lens.safetensors with rsg from {os.path.basename(READER)}, fp16"})
HfApi().upload_file(path_or_fileobj=out, path_in_repo=f"e87/{TAG}/lens.safetensors", repo_id="eekay/looplens-sup", repo_type="model")
src, dst = "looped-lens-challenge/submission_v10", f"looped-lens-challenge/submission_{TAG}"
shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True)
main = open(f"{dst}/main.py").read()
assert main.count('"v9/lens.safetensors"') == 1
main = main.replace('"v9/lens.safetensors"', f'"e87/{TAG}/lens.safetensors"')
if CUT:
    for line in ['("gen", 44), ("gen", 45), ("gen", 46), ("gen", 47)],', '("gen", 44), ("gen", 45), ("gen", 46)],']:
        assert main.count(line) == 1, line
        main = main.replace(line, '("gen", 44)],')
open(f"{dst}/main.py", "w").write(main)
print(f"{green}{out} ({os.path.getsize(out) / 1e6:.1f} MB) uploaded as eekay/looplens-sup e87/{TAG}/lens.safetensors; entry {dst}{endc}")
