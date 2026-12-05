# luna-table scores of the three retrained readers against v10's, cut lineup, three set groups in parallel
cd /home/ek/wgmn/looplens
R=rsg-r16,rsg-e87w-r16,rsg-e87v-r16,rsg-e87-r16
for G in "abc broad shift ans" "cand cand2 um umgen chain" "e84"; do
  N=$(echo $G | tr ' ' '-')
  LINEUP=cut .venv/bin/python e87_score.py luna-table $R $G > logs/e87/score3_cut_${N}.log 2>&1 &
done
wait
echo SCORE3_DONE
