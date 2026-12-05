# rent E102's seventh box: arm E's pass-2 reader (arm C's rows plus 6,000 of E100's END rows)
cd /home/ek/wgmn/looplens
ID=$(~/.local/bin/vastai create instance 38606061 --image nvidia/cuda:12.4.1-runtime-ubuntu22.04 --disk 150 --ssh --direct --label ll-e102ep --raw | python3 -I -c "import json,sys; print(json.load(sys.stdin)['new_contract'])")
echo "box ep: instance $ID"
until [ "$(~/.local/bin/vastai show instance $ID --raw | python3 -I -c "import json,sys; print(json.load(sys.stdin).get('actual_status'))")" = "running" ]; do sleep 15; done; sleep 20
A="e102e-p rsg-e87p2-r16 26,27,28,29 none ctx,alphafirst,animal,color,count,dplan,heavier,numfact,opposite,pass,place,plan,poem,pronoun,riddle,row,seqnum,sport,unscramble,fut-ask,fut-fw,fut-e97p,fut-e97c"
bash scratch/e102e_arm.sh e102ep $ID $A || (sleep 30; bash scratch/e102e_arm.sh e102ep $ID $A)
echo LAUNCH_DONE
