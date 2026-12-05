# start E107's six instances again (Vast stopped all of them two minutes after they were rented, before any job ran) and arm each as scratch/e107_launch.sh does
cd /home/ek/wgmn/looplens
DA=plan,dplan,poem,ctx,alphafirst,color,heavier,opposite,place,riddle,seqnum,unscramble
DB=a2,a2c,wp,chain,hop,animal,count,numfact,pass,pronoun,row,sport
arm() {  # <box letter> <instance id> <run> <visits> <ranks>
  ~/.local/bin/vastai start instance $2
  until [ "$(~/.local/bin/vastai show instance $2 --raw | python3 -I -c "import json,sys; i=json.load(sys.stdin); print(i.get('actual_status') if i.get('ports') else 'no ports')")" = "running" ]; do sleep 10; done; sleep 15
  bash scratch/e107_arm.sh $1 $2 e107-A-$3:$4:$5:$DA e107-B-$3:$4:$5:$DB || (sleep 30; bash scratch/e107_arm.sh $1 $2 e107-A-$3:$4:$5:$DA e107-B-$3:$4:$5:$DB)
}
arm a 63192730 v1 6,11 16 > logs/e107/rearm_a.log 2>&1 &
arm b 63192734 v2 14,17,18 16 > logs/e107/rearm_b.log 2>&1 &
arm c 63192733 v3 20,23,26,29 16 > logs/e107/rearm_c.log 2>&1 &
arm d 63192729 v4 32,35,38,41,42,44 16 > logs/e107/rearm_d.log 2>&1 &
arm e 63192732 r1 29,38 0,1,4 > logs/e107/rearm_e.log 2>&1 &
arm f 63192731 r2 17 0,1,4 > logs/e107/rearm_f.log 2>&1 &
wait
echo REARM_DONE
