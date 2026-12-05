set -e
C="scp -q -F /tmp/e87_ssh.conf"
S="/usr/bin/ssh -F /tmp/e87_ssh.conf ll-e87"
$C box_utils.py e84_box.py e87_box_restart.py ll-e87:looplens/
$C data/e84.jsonl data/um.jsonl data/umgen.jsonl data/cand.jsonl data/cand2.jsonl data/shift.jsonl data/broad.jsonl data/e62_chain.jsonl data/e62_abc.jsonl ll-e87:looplens/data/
$S 'cd ~/looplens && cat > base_reads.sh <<"EOF"
set -e -o pipefail
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/hf download eekay/looplens-sup e62/rsg-e62-r16.safetensors e55-rsg/rsg-r16.safetensors --local-dir dl
cp dl/e62/rsg-e62-r16.safetensors dl/e55-rsg/rsg-r16.safetensors runs/restart/
.venv/bin/python e87_box_restart.py read rsg-r16,rsg-e62-r16 e84 um umgen cand cand2 2>&1 | tee logs/read_base.log
echo BASE_READS_DONE
EOF
tmux new -d -s base "bash base_reads.sh 2>&1 | tee logs/base.log"; sleep 50; tail -c 500 logs/base.log'
