#!/usr/bin/env python3
"""Watch one public signal that dataset D of the Looped Lens Challenge is live: `d_watch.py board|space|github`.

The systemd timer ll-d-watch runs it for each signal every 2 minutes. A signal's value is kept in runs/d_watch/<signal>.txt. When the
value changes, a camp session is started with scratch/d_live_prompt.md and a line saying what changed; that session decides whether D
is live, emails the user and submits the frozen entry in runs/d_watch/entry. The first run of a signal only stores its value.

    board    the leaderboard's phase, its dataset names and its columns. A change here means a new dataset or a new phase.
    space    the commit of the leaderboard's Hugging Face Space, which changes on every redeploy
    github   the head commit of ndif-team/looped-lens-challenge

A space or github change starts no session within 15 minutes of the last one started (the value is left as it was, so the change
fires afterwards). The session that finds D live makes runs/d_watch/golive.lock, and from then on this script does nothing."""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path("/home/ek/wgmn/looplens")
STATE = ROOT / "runs/d_watch"
BOARD = "https://ndif-looped-lens-challenge.hf.space/api"
get = lambda url: json.load(urllib.request.urlopen(url, timeout=60))


def board() -> str:
    lb = get(f"{BOARD}/leaderboard")
    return json.dumps({"phase": lb["phase"], "phases": lb["phases"], "datasets": sorted({b["name"] for r in lb["rows"] for b in r["breakdown"]}), "columns": get(f"{BOARD}/config")["columns"]})


def space() -> str:
    return get("https://huggingface.co/api/spaces/NDIF/looped-lens-challenge")["sha"]


def github() -> str:
    return subprocess.run(["git", "ls-remote", "https://github.com/ndif-team/looped-lens-challenge", "HEAD"], check=True, capture_output=True, text=True, timeout=60).stdout.split()[0]


signal = sys.argv[1]
if (STATE / "golive.lock").exists():
    sys.exit(0)
new, file, started = {"board": board, "space": space, "github": github}[signal](), STATE / f"{signal}.txt", STATE / "started"
if not file.exists():
    file.write_text(new)
    sys.exit(0)
old = file.read_text()
if new == old or (signal != "board" and started.exists() and time.time() - started.stat().st_mtime < 900):
    sys.exit(0)
prompt = (ROOT / "scratch/d_live_prompt.md").read_text() + f"\n\nThe signal that started you: `{signal}` changed at {time.strftime('%Y-%m-%d %H:%M %Z')}.\nBefore: {old}\nNow: {new}\n"
link = subprocess.run(["/home/ek/.local/bin/camp", "run", "--cwd", str(ROOT), "--name", f"D watch: {signal} changed"], input=prompt, check=True, capture_output=True, text=True, timeout=120).stderr.strip()
file.write_text(new)
started.touch()
print(f"{signal} changed, started {link}\nbefore: {old}\nnow: {new}")
