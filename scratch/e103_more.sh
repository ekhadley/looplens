# E103, second job on the box (after the fwp guard reads): A's readers e96-wp-r16 (26-29) and e96-wn-r16 (37-41) on data/e93tr.jsonl, for the 14-kind E93 plurality of A and A+FWp.
set -e
cd /home/ek/wgmn/looplens
A=e103
S="/usr/bin/ssh -F /tmp/${A}_ssh.conf ll-$A"
C="scp -q -F /tmp/${A}_ssh.conf"
$C data/e93tr.jsonl ll-$A:looplens/data/
$C runs/e96/box/box_c_on_d/e96-wp-r16.safetensors runs/e96/box/box_c_on_d/e96-wp-r16.json runs/e96/box/box_c_on_d/e96-wn-r16.safetensors runs/e96/box/box_c_on_d/e96-wn-r16.json ll-$A:looplens/runs/restart/
$S "cd ~/looplens && tmux new -d -s job2 'until [ -f logs/READ_DONE ]; do sleep 5; done; VISITS=26,27,28,29 .venv/bin/python e100_box_restart.py read e96-wp-r16 e93tr 2>&1 | tee logs/read_wp.log; VISITS=37,38,39,40,41 .venv/bin/python e100_box_restart.py read e96-wn-r16 e93tr 2>&1 | tee logs/read_wn.log; touch logs/READ2_DONE'"
echo ARMED2
