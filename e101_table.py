#%% E101, Tav side: the held-out gold-vote rate of each leave-kinds-out reader on every kind, from the box logs (eekay/looplens-acts e101/box -> runs/e101/).
#   python e101_table.py [visits, default 37,38,39,40]
# Each visit's epoch is the one the trainer kept (the first epoch with the best mean over the trained kinds). A cell is the mean over the visits; a kind the run left out is marked *.
# The cost of leaving a group out is e101-all's rate minus the run's on that group.
import subprocess
import sys

from mechtools import *

VIS = [int(v) for v in (sys.argv[1] if len(sys.argv) > 1 else "37,38,39,40").split(",")]
RUNS = {"e101-all": "", "e101-noplan": "dplan,plan", "e101-noctx": "ctx", "e101-noarith": "a2,a2c,wp,chain", "e101-nohop": "hop", "e101-nosurf": "one,typo,multi"}
subprocess.run([".venv/bin/hf", "download", "eekay/looplens-acts", "--repo-type", "dataset", "--include", "e101/box/e101-*.json", "--local-dir", "runs/e101_dl"], check=True, capture_output=True)
rates = {}
for run in RUNS:
    f = f"runs/e101_dl/e101/box/{run}-r16.json"
    if not os.path.exists(f): continue
    J = json.load(open(f))
    log, visits = J["log"], [37, 38, 39, 40, 41]
    kinds = sorted(log[0]["plain"])
    trained = [k for k in kinds if k not in RUNS[run].split(",") and not k.startswith("x-")]
    macro = np.array([[np.mean([e["plain"][k][v] for k in trained]) for v in range(len(visits))] for e in log])  # [epochs, visits]
    best = [int(np.argmax(macro[:, v])) for v in range(len(visits))]  # argmax takes the first maximum, as the trainer's strict ">" does
    assert np.allclose([macro[best[v], v] for v in range(len(visits))], J["kept"], atol=1e-6), (run, J["kept"])
    rates[run] = {k: np.mean([log[best[visits.index(v)]]["plain"][k][visits.index(v)] for v in VIS]) for k in kinds}
    rates[run]["epochs"] = len(log) - 1
base = json.load(open(f"runs/e101_dl/e101/box/{next(iter(rates))}-r16.json"))["log"][0]["plain"] if rates else {}
kinds = sorted(base)
print(f"{bold}held-out gold-vote rate, mean over visits {VIS} (* = left out of that run's training){endc}")
print(f"{'kind':10s} {'no edit':>8s} " + " ".join(f"{r.removeprefix('e101-'):>8s}" for r in rates))
for k in kinds:
    print(f"{k:10s} {np.mean([base[k][[37, 38, 39, 40, 41].index(v)] for v in VIS]):8.2f} " + " ".join(f"{rates[r][k]:7.2f}{'*' if k in RUNS[r].split(',') else ' '}" for r in rates))
print(f"{'epochs':10s} {'':8s} " + " ".join(f"{rates[r]['epochs']:8d}" for r in rates))
if "e101-all" in rates:
    print(f"\n{bold}cost of leaving a group out (all - run, on the group's kinds), and the change on the never-trained kinds (run - all){endc}")
    for r, drop in RUNS.items():
        if r == "e101-all" or r not in rates: continue
        print(f"{r:13s} " + ", ".join(f"{k} {rates['e101-all'][k] - rates[r][k]:+.2f}" for k in drop.split(",")) + "  |  " + ", ".join(f"{k[2:]} {rates[r][k] - rates['e101-all'][k]:+.2f}" for k in kinds if k.startswith("x-")))
json.dump({"visits": VIS, "rates": rates}, open("runs/e101_table.json", "w"), indent=1)
