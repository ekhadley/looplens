#%% E44: run an entry's main.py on NDIF over several harness run folders one after another, in one process per dataset, as the leaderboard's runner does (runner/run.py).
#   python e44_timing.py <entry folder> <run name>...    each run folder must be made by harness.py make. Snapshot in runs/<name>/entry, readouts in runs/<name>/out,
#                                                         log logs/e44_<name>.log with every output line (split at \r too) prefixed by seconds since that dataset started.
#   Summary lines (dataset, exit code, seconds) go to stdout.
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = f"{ROOT}/looped-lens-challenge/.venv/bin/python"
entry = os.path.abspath(sys.argv[1])
env = dict(os.environ, MODEL_ID="thinkingmachines/Inkling-2-Mini", NDIF_HOST="https://api.ndif.us", PYTHONUNBUFFERED="1", NDIF_API_KEY=os.environ["NDIF_KEY"])
t_all = time.time()
for name in sys.argv[2:]:
    D = f"{ROOT}/runs/{name}"
    assert os.path.exists(f"{D}/questions.jsonl") and not os.path.exists(f"{D}/entry"), D
    shutil.copytree(entry, f"{D}/entry", ignore=shutil.ignore_patterns("__pycache__"))
    os.makedirs(f"{D}/out")
    t0 = time.time()
    p = subprocess.Popen([PY, "main.py"], cwd=f"{D}/entry", env=env | {"DATASET_NAME": name, "DATASET_PATH": D, "OUTPUT_DIR": f"{D}/out"}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    last, buf = None, ""  # nnsight redraws its status line every 0.1 s with \r: write a status's first and last line, each with the time it arrived
    with open(f"{ROOT}/logs/e44_{name}.log", "w") as log:
        while chunk := p.stdout.read1(65536):
            parts = re.split(r"[\r\n]", buf + chunk.decode(errors="replace"))
            buf = parts.pop()
            for part in parts:
                part = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", part).strip()
                if not part: continue
                key = re.sub(r"^\W+|\(\d+\.\d+s\)", "", part)  # the spinner glyph and the elapsed time change on every redraw
                if key != (last or ("",))[0]:
                    if last and last[2]: log.write(f"{last[1]:8.1f} {last[2]}\n")  # the status's last redraw
                    log.write(f"{time.time() - t0:8.1f} {part}\n"); log.flush()
                    last = (key, 0, None)
                else:
                    last = (key, time.time() - t0, part)
        if last and last[2]: log.write(f"{last[1]:8.1f} {last[2]}\n")
    code = p.wait()
    print(f"{name}: exit {code}, {time.time() - t0:.1f} s (total so far {time.time() - t_all:.1f} s)", flush=True)
    assert code == 0, f"{name} failed, see logs/e44_{name}.log"
print(f"all: {time.time() - t_all:.1f} s", flush=True)
