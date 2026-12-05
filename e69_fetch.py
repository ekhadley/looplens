#%% Fetch the trunk tensors the MTP head needs that weights/ lacks (llm.norm, embed_norm and the embedding table) by HTTP range from the 19.5 GB checkpoint
from mechtools import *
import json, struct, requests
from huggingface_hub import hf_hub_url
from safetensors.torch import save_file

url = hf_hub_url("thinkingmachines/Inkling-2-Mini", "model-00001-of-00001.safetensors")
hdr = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"}
get = lambda a, b: requests.get(url, headers={**hdr, "Range": f"bytes={a}-{b}"}, allow_redirects=True).content
n = struct.unpack("<Q", get(0, 7))[0]
meta = json.loads(get(8, 8 + n - 1))
out = {}
for name in ["model.llm.norm.weight", "model.llm.embed_norm.weight", "model.llm.embed.weight"]:
    m = meta[name]; a, b = m["data_offsets"]
    print(name, m["dtype"], m["shape"])
    out[name] = t.frombuffer(bytearray(get(8 + n + a, 8 + n + b - 1)), dtype=t.bfloat16).reshape(m["shape"]).clone()
save_file(out, "runs/e69/trunk_norms.safetensors")
