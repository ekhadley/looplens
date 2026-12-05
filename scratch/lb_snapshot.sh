#!/bin/sh
# Save the public leaderboard JSON to data/leaderboard/lb_<date>_<time>.json when it differs from the newest saved one. Run by the systemd timer ll-lb-snapshot every 10 minutes.
set -eu
dir=/home/ek/wgmn/looplens/data/leaderboard
new=$(mktemp)
curl -sS --fail --max-time 60 https://ndif-looped-lens-challenge.hf.space/api/leaderboard -o "$new"
python3 -c "import json,sys; json.load(open(sys.argv[1]))" "$new"
last=$(ls -t "$dir"/lb_*.json | head -1)
if cmp -s "$new" "$last"; then rm "$new"; echo "no change"; else install -m 644 "$new" "$dir/lb_$(date +%Y%m%d_%H%M).json"; rm "$new"; echo "saved"; fi
