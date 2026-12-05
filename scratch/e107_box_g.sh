# E107: box b's checkpoint download stalled (31 MB in 33 minutes), so its two runs (edit visits 14, 17, 18) go to a new box, g
cd /home/ek/wgmn/looplens
DA=plan,dplan,poem,ctx,alphafirst,color,heavier,opposite,place,riddle,seqnum,unscramble
DB=a2,a2c,wp,chain,hop,animal,count,numfact,pass,pronoun,row,sport
ID=$(~/.local/bin/vastai create instance 53666325 --image nvidia/cuda:12.4.1-runtime-ubuntu22.04 --disk 150 --ssh --direct --label ll-e107g --raw | python3 -I -c "import json,sys; print(json.load(sys.stdin)['new_contract'])")
echo "box g: instance $ID"
until [ "$(~/.local/bin/vastai show instance $ID --raw | python3 -I -c "import json,sys; i=json.load(sys.stdin); print(i.get('actual_status') if i.get('ports') else 'no ports')")" = "running" ]; do sleep 10; done; sleep 20
bash scratch/e107_arm.sh g $ID e107-A-v2:14,17,18:16:$DA e107-B-v2:14,17,18:16:$DB || (sleep 30; bash scratch/e107_arm.sh g $ID e107-A-v2:14,17,18:16:$DA e107-B-v2:14,17,18:16:$DB)
echo BOX_G_DONE
