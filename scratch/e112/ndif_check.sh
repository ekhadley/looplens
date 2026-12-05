# bash scratch/e112/ndif_check.sh: waits until NDIF's cluster has nodes, then starts the three judged-run entries of E112 together on data/e112_check.jsonl's questions and waits for them;
# starts over (up to 20 times) while any of the three ends without all its readouts.
cd /home/ek/wgmn/looplens
N=$(wc -l < runs/e112_check_board/questions.jsonl)
up() { curl -s -m 20 https://api.ndif.us/status | python3 -I -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if d['cluster']['nodes'] else 1)"; }
full() { [ "$(wc -l < runs/e112_check_$1/out/readouts.jsonl 2>/dev/null)" = "$N" ]; }
for try in $(seq 20); do
  until up; do sleep 120; done
  for p in "board e110k" "e112j e112j" "e112k e112k"; do
    n=${p% *}; e=${p#* }
    full $n && continue
    rm -rf runs/e112_check_$n/entry runs/e112_check_$n/out runs/e112_check_$n/entry.json; systemctl --user reset-failed ll-s2-h-e112_check_$n 2>/dev/null
    .venv/bin/python harness.py run e112_check_$n looped-lens-challenge/submission_$e | tail -1 | cut -c1-60
  done
  echo "try $try started $(date)"
  sleep 60
  while systemctl --user is-active -q ll-s2-h-e112_check_board || systemctl --user is-active -q ll-s2-h-e112_check_e112j || systemctl --user is-active -q ll-s2-h-e112_check_e112k; do sleep 30; done
  full board && full e112j && full e112k && echo "ALL_READ $(date)" && exit 0
  sleep 120
done
echo GAVE_UP; exit 1
