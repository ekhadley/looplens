# Downloads the text files of the three looplens Hub repos (logs, scripts, notes, and json outside runs/ and data/) to runs/public/hubscan/<repo>/ and scans them,
# and the local runs/ and data/ (which scratch/hub_sync.py uploads), for values from ~/.env, token patterns and personal details. Prints file: kind, never the value.
import os, re, subprocess, sys, huggingface_hub
token = open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
TEXT = (".log", ".py", ".md", ".txt", ".id", ".sh", "")
for repo, kind in (("eekay/looplens-sup", "model"), ("eekay/looplens-jlens", "model"), ("eekay/looplens-acts", "dataset")):
    rows = [l.split("\t") for l in open(f"runs/public/hub_{repo.split('/')[1]}.tsv").read().split("\n")]
    want = [p for p, s in rows if os.path.splitext(p)[1] in TEXT or (p.endswith((".json", ".jsonl")) and not p.startswith(("runs/", "data/")))]
    huggingface_hub.snapshot_download(repo, repo_type=kind, allow_patterns=want, local_dir=f"runs/public/hubscan/{repo.split('/')[1]}", token=token, max_workers=16)
    print(repo, len(want), "files downloaded", flush=True)
secrets = {l.split("=", 1)[0].strip(): l.split("=", 1)[1].strip().strip('"').strip("'") for l in open(os.path.expanduser("~/.env")) if "=" in l and not l.startswith("#")}
secrets["hf token file"] = token
EMAIL = re.escape(subprocess.run(["git", "config", "user.email"], capture_output=True, check=True).stdout.strip().split(b"@")[0] + b"@")
PAT = {"hf token": rb"hf_[A-Za-z0-9]{30,}", "openai key": rb"sk-(?:proj-)?[A-Za-z0-9_]{40,}", "github token": rb"gh[pousr]_[A-Za-z0-9]{30,}", "private key": rb"BEGIN [A-Z ]*PRIVATE KEY", "user email": EMAIL, "tailnet": rb"tail[0-9a-f]{6}\.ts\.net", "ndif key header": rb"ndif-api-key", "bearer": rb"Bearer [A-Za-z0-9_\-\.]{20,}", "vast key": rb"VASTAI_API_KEY=\S{10,}|api_key=[0-9a-f]{32,}",
       "discord": rb"[Dd]iscord", "gray area": rb"gray area", "disqualif": rb"disqualif", "the user said": rb"the user (said|chose|decided|asked|approved)"}
n = hits = 0
for root in ("runs", "data"):
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            if p.endswith((".safetensors", ".pt", ".npz", ".gz", ".pkl", ".png")) or os.path.islink(p): continue
            body = open(p, "rb").read(); n += 1
            for name, v in secrets.items():
                if len(v) >= 8 and v.encode() in body: print(f"{p}: value of {name}"); hits += 1
            for name, pat in PAT.items():
                k = len(re.findall(pat, body))
                if k: print(f"{p}: {name} x{k}"); hits += 1
print(f"{n} files scanned, {hits} hits")
