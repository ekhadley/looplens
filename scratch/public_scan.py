# Scans the files git would publish in the current folder (tracked and untracked, not ignored; claudelog/ left out) for values from ~/.env, token patterns and personal details.
#   python scratch/public_scan.py    -> prints every hit as file: kind (never the value), and fails if there is one
import os, re, subprocess, sys
files = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], capture_output=True, text=True, check=True).stdout.split("\n")
files = [f for f in files if f and not f.startswith("claudelog/") and os.path.isfile(f)]
secrets = {l.split("=", 1)[0].strip(): l.split("=", 1)[1].strip().strip('"').strip("'") for l in open(os.path.expanduser("~/.env")) if "=" in l and not l.startswith("#")}
secrets["hf token file"] = open(os.path.expanduser("~/.cache/huggingface/token")).read().strip()
EMAIL = re.escape(subprocess.run(["git", "config", "user.email"], capture_output=True, check=True).stdout.strip().split(b"@")[0] + b"@")
PAT = {"hf token": rb"hf_[A-Za-z0-9]{30,}", "openai key": rb"sk-(?:proj-)?[A-Za-z0-9_]{40,}", "github token": rb"gh[pousr]_[A-Za-z0-9]{30,}", "private key": rb"BEGIN [A-Z ]*PRIVATE KEY", "user email": EMAIL, "tailnet": rb"tail[0-9a-f]{6}\.ts\.net", "aws": rb"AKIA[0-9A-Z]{16}"}
hits = 0
for f in files:
    body = open(f, "rb").read()
    for name, v in secrets.items():
        if len(v) >= 8 and v.encode() in body: print(f"{f}: value of {name}"); hits += 1
    for name, p in PAT.items():
        n = len(re.findall(p, body))
        if n: print(f"{f}: {name} x{n}"); hits += 1
print(f"{len(files)} files, {sum(os.path.getsize(f) for f in files) / 1e6:.0f} MB, {hits} hits; largest: {sorted(((os.path.getsize(f) // 1000000, f) for f in files), reverse=True)[:5]}")
assert hits == 0, f"{hits} hits"
