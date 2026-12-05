cd /home/ek/wgmn/looplens
for R in rsg-r16 rsg-e87w-r16 rsg-e87v-r16; do .venv/bin/python e87_mix.py lines $R > logs/e87/lines_$R.log 2>&1 & done
wait
for R in rsg-e87-r16 rsg-e87p2-r16; do .venv/bin/python e87_mix.py lines $R > logs/e87/lines_$R.log 2>&1 & done
wait
echo LINES_DONE
