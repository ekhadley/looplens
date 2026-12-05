# rent E102's six boxes (arm C: every new kind; arm D: the same without E93's plan rows) and arm each once it runs
cd /home/ek/wgmn/looplens
arm() {  # <suffix> <offer> <job args...>
  S=$1; O=$2; shift 2
  ID=$(~/.local/bin/vastai create instance $O --image nvidia/cuda:12.4.1-runtime-ubuntu22.04 --disk 150 --ssh --direct --label ll-e102$S --raw | python3 -I -c "import json,sys; print(json.load(sys.stdin)['new_contract'])")
  echo "box $S: instance $ID"
  until [ "$(~/.local/bin/vastai show instance $ID --raw | python3 -I -c "import json,sys; print(json.load(sys.stdin).get('actual_status'))")" = "running" ]; do sleep 15; done; sleep 20
  bash scratch/e102_arm.sh e102$S $ID "$@" || (sleep 30; bash scratch/e102_arm.sh e102$S $ID "$@")
}
arm cw 44005721 e102c-w rsg-r16 37,38,39,40,41 ctx alphafirst,animal,color,count,dplan,heavier,numfact,opposite,pass,place,plan,poem,pronoun,riddle,row,seqnum,sport,unscramble > logs/e102/arm_cw.log 2>&1 &
arm cn 63088155 e102c-n rsg-e87v-r16 37,38,39,40,41 none ctx,alphafirst,animal,color,count,dplan,heavier,numfact,opposite,pass,place,plan,poem,pronoun,riddle,row,seqnum,sport,unscramble > logs/e102/arm_cn.log 2>&1 &
arm cp 48361198 e102c-p rsg-e87p2-r16 26,27,28,29 none ctx,alphafirst,animal,color,count,dplan,heavier,numfact,opposite,pass,place,plan,poem,pronoun,riddle,row,seqnum,sport,unscramble > logs/e102/arm_cp.log 2>&1 &
arm dw 60788700 e102d-w rsg-r16 37,38,39,40,41 ctx,plan alphafirst,animal,color,count,dplan,heavier,numfact,opposite,pass,place,poem,pronoun,riddle,row,seqnum,sport,unscramble > logs/e102/arm_dw.log 2>&1 &
arm dn 63065500 e102d-n rsg-e87v-r16 37,38,39,40,41 plan ctx,alphafirst,animal,color,count,dplan,heavier,numfact,opposite,pass,place,poem,pronoun,riddle,row,seqnum,sport,unscramble > logs/e102/arm_dn.log 2>&1 &
arm dp 62308936 e102d-p rsg-e87p2-r16 26,27,28,29 plan ctx,alphafirst,animal,color,count,dplan,heavier,numfact,opposite,pass,place,poem,pronoun,riddle,row,seqnum,sport,unscramble > logs/e102/arm_dp.log 2>&1 &
wait
echo LAUNCH_DONE
