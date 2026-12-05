# Print the keys, shapes and metadata of a Hub safetensors file from its header only (two range requests).
import json, struct, sys, urllib.request
from collections import Counter
def hdr(repo, f):
    url = f"https://huggingface.co/{repo}/resolve/main/{f}"
    n = struct.unpack("<Q", urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-7"})).read())[0]
    h = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes=8-{7+n}"})).read())
    meta = h.pop("__metadata__", {})
    pat = Counter()
    for k, v in h.items():
        pat[("".join("#" if c.isdigit() else c for c in k), tuple(v["shape"]))] += 1
    print(f"== {repo}/{f}  {len(h)} tensors")
    for (k, s), c in sorted(pat.items()): print(f"   {c:4d} x {k} {list(s)}")
    for k, v in meta.items(): print(f"   meta {k}: {str(v)[:600]}")
for a in sys.argv[1:]:
    repo, f = a.rsplit(":", 1); hdr(repo, f)
