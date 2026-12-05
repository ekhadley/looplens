# rent E101's three boxes and arm each once it runs
cd /home/ek/wgmn/looplens
arm() {  # <suffix> <offer> <runs...>
  S=$1; O=$2; shift 2
  ID=$(~/.local/bin/vastai create instance $O --image nvidia/cuda:12.4.1-runtime-ubuntu22.04 --disk 150 --ssh --direct --label ll-e101$S --raw | python3 -I -c "import json,sys; print(json.load(sys.stdin)['new_contract'])")
  echo "box $S: instance $ID"
  until [ "$(~/.local/bin/vastai show instance $ID --raw | python3 -I -c "import json,sys; print(json.load(sys.stdin).get('actual_status'))")" = "running" ]; do sleep 15; done; sleep 20
  bash scratch/e101_arm.sh e101$S $ID "$@" || (sleep 30; bash scratch/e101_arm.sh e101$S $ID "$@")
}
arm a 60788693 e101-all= e101-noplan=dplan,plan > logs/e101/arm_a.log 2>&1 &
arm b 50546268 e101-noctx=ctx e101-noarith=a2,a2c,wp,chain > logs/e101/arm_b.log 2>&1 &
arm c 58597867 e101-nohop=hop e101-nosurf=one,typo,multi > logs/e101/arm_c.log 2>&1 &
wait
echo LAUNCH_DONE
