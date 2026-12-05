# Emails the user when a submission of scratch/final_queue.sh is scored (a new line in runs/final/queue.txt) and when the top three of the public leaderboard changes.
# An email is sent by a camp session started with `camp run`, which has the Gmail connector. State is in runs/final/watch_state.json, so a restart sends nothing twice.
# Run as the systemd unit ll-final-watch with Restart=always: a failed request or send stops the script and the unit starts it again.
import glob, json, os, subprocess, sys, time, urllib.request

ROOT = "/home/ek/wgmn/looplens"
STATE, QUEUE = f"{ROOT}/runs/final/watch_state.json", f"{ROOT}/runs/final/queue.txt"
TO = sys.argv[1]

def email(subject, body):
    prompt = f"Send exactly one email with the Gmail tool mcp__claude_ai_Gmail__send_message (load it with ToolSearch if needed), then stop. Do nothing else and do not read any files.\nto: {TO}\nsubject: {subject}\nbody (plain text, send as given):\n{body}\n\nReply in one line: the id of the sent message, or the word FAILED and the error if the send failed."
    out = subprocess.run(["/home/ek/.local/bin/camp", "run", "--cwd", ROOT, "--name", "ll-email", "--wait"], input=prompt, capture_output=True, text=True, timeout=600, check=True).stdout
    assert "FAILED" not in out, out
    print(time.strftime("%F %T"), subject, "|", out.strip(), flush=True)

def board():
    rows = json.load(urllib.request.urlopen("https://ndif-looped-lens-challenge.hf.space/api/leaderboard", timeout=60))["rows"]
    best = sorted((r for r in rows if r["best"] and not r["baseline"]), key=lambda r: r["rank"])
    return [f"{r['rank']}. {r['team']}  {r['metrics']['pass_rate']:.4f}  ({' '.join(b['name'][-1] + ' ' + format(b['metrics']['pass_rate'], '.2f') for b in r['breakdown'])})  {r['submitted_at'][:16]} UTC" for r in best[:6]]

def queue(): return [l for l in open(QUEUE).read().split("\n") if l.strip()]

if not os.path.exists(STATE): json.dump({"queue": len(queue()), "top": board()}, open(STATE, "w"))
while True:
    state = json.load(open(STATE))
    lines, top = queue(), board()
    for line in lines[state["queue"]:]:
        log = open(max(glob.glob(f"{ROOT}/runs/final/submit_*.txt"), key=os.path.getmtime)).read().split("\n")
        email(f"[looplens] submission: {' '.join(line.split()[7:])[:90]}", line + "\n\nEnd of the newest submit log:\n" + "\n".join(log[-16:]) + "\n\nBoard now:\n" + "\n".join(top))
        state["queue"] += 1
        json.dump(state, open(STATE, "w"))
    if [t.split("  ")[:2] for t in top[:3]] != [t.split("  ")[:2] for t in state["top"][:3]]:
        email(f"[looplens] top three changed: {'; '.join(' '.join(t.split('  ')[:2]) for t in top[:3])}"[:150], "Now:\n" + "\n".join(top) + "\n\nBefore:\n" + "\n".join(state["top"]))
        state["top"] = top
        json.dump(state, open(STATE, "w"))
    time.sleep(180)
