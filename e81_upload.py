#%% E81: the chat vector of runs/e81/means.safetensors (tr.chat) at visits 44-47 as the entry reads it, padded to the model's 201,024 unembedding rows with zeros,
# -> runs/e81/ms_chat.safetensors (keys chat.v<visit>, fp32) and the private Hub repo eekay/looplens-sup e81-ms/means.safetensors.
from huggingface_hub import HfApi
from safetensors import safe_open
from safetensors.torch import save_file

from mechtools import *

with safe_open("runs/e81/means.safetensors", "pt") as f:
    m, visits = f.get_tensor("tr.chat"), json.loads(f.metadata()["visits"])
out = {f"chat.v{v}": t.cat([m[visits.index(v)], t.zeros(201024 - m.shape[1])]).contiguous() for v in (44, 45, 46, 47)}
save_file(out, "runs/e81/ms_chat.safetensors", metadata={"source": "e81_vec.py tr.chat: mean log-probabilities of gen2-L-a1 over 6,809 chat training prompts at the appended <|content_text|>"})
HfApi().upload_file(path_or_fileobj="runs/e81/ms_chat.safetensors", path_in_repo="e81-ms/means.safetensors", repo_id="eekay/looplens-sup", repo_type="model")
print({k: v.shape for k, v in out.items()})
