set -e
for A in e87 e87b; do
  C="scp -q -F /tmp/${A}_ssh.conf"
  $C e87_box_restart.py ll-$A:looplens/
  $C data/e87rs_tr.jsonl.gz data/e87rs_targets.json.gz data/e84.jsonl data/um.jsonl data/umgen.jsonl data/cand.jsonl data/cand2.jsonl data/shift.jsonl data/broad.jsonl data/e62_chain.jsonl data/e62_abc.jsonl ll-$A:looplens/data/
  /usr/bin/ssh -F /tmp/${A}_ssh.conf ll-$A 'cd ~/looplens/data && gunzip -f e87rs_tr.jsonl.gz e87rs_targets.json.gz && wc -l e87rs_tr.jsonl'
done
/usr/bin/ssh -F /tmp/e87_ssh.conf ll-e87 'cd ~/looplens && cat > job.sh <<"EOF"
set -e -o pipefail
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python e87_box_restart.py train rsg-e87 ranks=16 tokens=480 2>&1 | tee logs/train_rsg-e87.log
.venv/bin/python e87_box_restart.py read rsg-e87-r16 e84 um umgen cand cand2 shift broad e62_abc e62_chain 2>&1 | tee logs/read_rsg-e87.log
echo JOB_DONE
EOF
tmux new -d -s job "bash job.sh 2>&1 | tee logs/job.log"'
/usr/bin/ssh -F /tmp/e87b_ssh.conf ll-e87b 'cd ~/looplens && cat > job.sh <<"EOF"
set -e -o pipefail
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/hf download eekay/looplens-sup e62/rsg-e62-r16.safetensors --local-dir dl
cp dl/e62/rsg-e62-r16.safetensors runs/restart/
.venv/bin/python e87_box_restart.py train rsg-e87w ranks=16 tokens=480 init=rsg-e62-r16 sub=8000 lr=3e-4 2>&1 | tee logs/train_rsg-e87w.log
.venv/bin/python e87_box_restart.py read rsg-e87w-r16 e84 um umgen cand cand2 shift broad e62_abc e62_chain 2>&1 | tee logs/read_rsg-e87w.log
echo JOB_DONE
EOF
tmux new -d -s job "bash job.sh 2>&1 | tee logs/job.log"'
