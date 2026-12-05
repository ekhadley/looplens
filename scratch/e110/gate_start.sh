# bash scratch/e110/gate_start.sh: the gate box's watchdog, files and first job (8 sampled poems per stanza prompt, then the greedy replies of data/e110/asks.json)
set -e
S="/usr/bin/ssh -F /tmp/e110g_ssh.conf ll-e110g"
C="scp -q -F /tmp/e110g_ssh.conf"
$S 'mkdir -p ~/looplens/runs/e110 ~/looplens/data/e110 ~/looplens/logs; tmux new -d -s watchdog "sleep 10800; curl -s -X DELETE https://console.vast.ai/api/v0/instances/\$(cat /root/.vast_id)/ -H \"Authorization: Bearer \$(cat /root/.vast_key)\""; tmux ls'
$C e110_box.py box_utils.py ll-e110g:looplens/
$C data/e110/asks.json data/e110/sample_asks.json ll-e110g:looplens/data/e110/
$S "cd ~/looplens && tmux new -d -s job 'until grep -q BOX_SETUP_DONE ~/setup.log; do sleep 5; done; (.venv/bin/python e110_box.py samples data/e110/sample_asks.json runs/e110/samples.json 8 && .venv/bin/python e110_box.py replies data/e110/asks.json runs/e110/replies.json) 2>&1 | tee logs/job.log'"
$S 'tail -c 200 ~/setup.log; tmux ls'
