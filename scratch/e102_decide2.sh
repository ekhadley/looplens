#!/bin/bash
# E102: score every candidate lineup once the E102 readouts are in runs/e96/box/box_e102*/ (sly-egret downloads them), then write the decision table.
#   systemd-run --user --unit=ll-e102-decide --working-directory=/home/ek/wgmn/looplens bash scratch/e102_decide.sh "v11m-box,A,C,D,C+E,D+E"
# One utils-importing scorer at a time. Step 2 judges with gpt-6-luna only the families where some lineup moves by 3 or more questions on the luna table, plus g-poem, poem and g-lang.
set -euo pipefail
cd /home/ek/wgmn/looplens
L="$1"; LOG=logs/e102_decide2.log
.venv/bin/python e96_lineup.py luna-table "$L" >> $LOG 2>&1
FAMS=$(.venv/bin/python - "$L" <<'PY'
import glob, json, os, sys
names = sys.argv[1].split(",")
f = max((f for f in glob.glob("runs/e96/lineup_luna-table_*_all.json") if all(n in v for v in json.load(open(f)).values() for n in names)), key=os.path.getmtime)
c = json.load(open(f))
fams = {k for k, v in c.items() if max(abs(v[n] - v[names[0]]) for n in names) >= 3 and k != "g-poem-hard"} | {"g-poem", "poem", "g-lang"}
print(",".join(sorted(fams)))
PY
)
echo "gpt-6-luna on $FAMS" >> $LOG
FAMS=$FAMS .venv/bin/python e96_lineup.py gpt-6-luna "v11m-ndif,${L#v11m-box,}" >> $LOG 2>&1
.venv/bin/python e102_table.py "$L" >> $LOG 2>&1
echo done >> $LOG
