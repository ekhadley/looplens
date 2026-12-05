# replacement for E102's box cn (63090366 stalled in its checkpoint download and was destroyed)
cd /home/ek/wgmn/looplens
ID=$(~/.local/bin/vastai create instance 62495608 --image nvidia/cuda:12.4.1-runtime-ubuntu22.04 --disk 150 --ssh --direct --label ll-e102cn --raw | python3 -I -c "import json,sys; print(json.load(sys.stdin)['new_contract'])")
echo "box cn2: instance $ID"
until [ "$(~/.local/bin/vastai show instance $ID --raw | python3 -I -c "import json,sys; print(json.load(sys.stdin).get('actual_status'))")" = "running" ]; do sleep 15; done; sleep 20
bash scratch/e102_arm.sh e102cn $ID e102c-n rsg-e87v-r16 37,38,39,40,41 none ctx,alphafirst,animal,color,count,dplan,heavier,numfact,opposite,pass,place,plan,poem,pronoun,riddle,row,seqnum,sport,unscramble || (sleep 30; bash scratch/e102_arm.sh e102cn $ID e102c-n rsg-e87v-r16 37,38,39,40,41 none ctx,alphafirst,animal,color,count,dplan,heavier,numfact,opposite,pass,place,plan,poem,pronoun,riddle,row,seqnum,sport,unscramble)
echo LAUNCH_DONE
