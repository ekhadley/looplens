# rent E107's six boxes and arm each once it runs: per box one kind of run for both leave-kinds-out splits (A leaves out the later-word and context kinds, B the hidden-step kinds).
cd /home/ek/wgmn/looplens
DA=plan,dplan,poem,ctx,alphafirst,color,heavier,opposite,place,riddle,seqnum,unscramble
DB=a2,a2c,wp,chain,hop,animal,count,numfact,pass,pronoun,row,sport
gzip -kf data/e107_tr.jsonl data/e107_targets.json
arm() {  # <box letter> <offer> <run> <visits> <ranks>
  ID=$(~/.local/bin/vastai create instance $2 --image nvidia/cuda:12.4.1-runtime-ubuntu22.04 --disk 150 --ssh --direct --label ll-e107$1 --raw | python3 -I -c "import json,sys; print(json.load(sys.stdin)['new_contract'])")
  echo "box $1: instance $ID"
  until [ "$(~/.local/bin/vastai show instance $ID --raw | python3 -I -c "import json,sys; print(json.load(sys.stdin).get('actual_status'))")" = "running" ]; do sleep 15; done; sleep 20
  bash scratch/e107_arm.sh $1 $ID e107-A-$3:$4:$5:$DA e107-B-$3:$4:$5:$DB || (sleep 30; bash scratch/e107_arm.sh $1 $ID e107-A-$3:$4:$5:$DA e107-B-$3:$4:$5:$DB)
}
arm a 44105437 v1 6,11 16 > logs/e107/arm_a.log 2>&1 &
arm b 63126603 v2 14,17,18 16 > logs/e107/arm_b.log 2>&1 &
arm c 62059917 v3 20,23,26,29 16 > logs/e107/arm_c.log 2>&1 &
arm d 62308936 v4 32,35,38,41,42,44 16 > logs/e107/arm_d.log 2>&1 &
arm e 33595319 r1 29,38 0,1,4 > logs/e107/arm_e.log 2>&1 &
arm f 59687723 r2 17 0,1,4 > logs/e107/arm_f.log 2>&1 &
wait
echo LAUNCH_DONE
