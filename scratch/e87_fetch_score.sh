# bash scratch/e87_fetch_score.sh <box alias suffix> <reader> [judge]: fetch a reader's box readouts and weights, then score it against v10's reader under both lineups, set groups in parallel.
set -e
A=$1; R=$2; J=${3:-luna-table}
scp -q -F /tmp/${A}_ssh.conf "ll-$A:looplens/runs/restart/*_${R}_tokens.json" runs/e87/box/
scp -q -F /tmp/${A}_ssh.conf "ll-$A:looplens/runs/restart/${R}.safetensors" "ll-$A:looplens/runs/restart/${R}.json" runs/e87/
mkdir -p logs/e87
for L in full cut; do
  for G in "abc broad shift" "cand cand2 um umgen" "e84" "ans chain"; do
    N=$(echo $G | tr ' ' '-')
    LINEUP=$L .venv/bin/python e87_score.py $J rsg-r16,$R $G > logs/e87/score_${J}_${L}_${R}_${N}.log 2>&1 &
  done
done
wait
for L in full cut; do echo "=== $J $L"; cat logs/e87/score_${J}_${L}_${R}_*.log | grep -a -v 'Warning\|judged (\|readouts to judge\|never judged\|new judge calls\|^\[1mfamily\|over '; done
