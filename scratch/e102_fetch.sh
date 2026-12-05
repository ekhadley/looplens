# fetch each E102 reader's upload (eekay/looplens-acts e102/<name>/) into runs/e96/box/box_<name>/ for e96_lineup.py, printing one line per reader as it lands; args: the readers to wait for (default all seven)
cd /home/ek/wgmn/looplens
left="${*:-e102c-w e102c-n e102c-p e102d-w e102d-n e102d-p e102e-p}"
while [ -n "$left" ]; do
  have=$(.venv/bin/python -c "
from huggingface_hub import list_repo_files
fs = list_repo_files('eekay/looplens-acts', repo_type='dataset')
print(' '.join(n for n in '$left'.split() if f'e102/{n}/e98_{n}-r16_c0_tokens.json' in fs))" 2>/dev/null)
  for n in $have; do
    .venv/bin/hf download eekay/looplens-acts --repo-type dataset --include "e102/$n/*" --local-dir runs/e102_dl > /dev/null 2>&1 && mkdir -p runs/e96/box/box_$n && cp runs/e102_dl/e102/$n/* runs/e96/box/box_$n/ && echo "$n landed: $(ls runs/e96/box/box_$n | grep -c _tokens.json) readout files; kept $(python3 -c "import json; print([round(x,3) for x in json.load(open('runs/e96/box/box_$n/$n-r16.json'))['kept']])" 2>&1 | head -c 200)"
    left=$(echo $left | tr ' ' '\n' | grep -vx $n | tr '\n' ' ' | sed 's/ *$//')
  done
  [ -n "$left" ] && sleep 60
done
echo ALL_LANDED
