# rent three boxes and start the pn, p1 and p3 arms; each box uploads its results to the Hub and destroys itself
cd /home/ek/wgmn/looplens
i=0
for pair in "pn 50546266" "p1 59078774" "p3 58580077"; do
  set -- $pair
  ID=$(~/.local/bin/vastai create instance $2 --image nvidia/cuda:12.4.1-runtime-ubuntu22.04 --disk 150 --ssh --direct --label ll-e87$1 --raw | python3 -I -c "import json,sys; print(json.load(sys.stdin)['new_contract'])")
  echo "$1 $ID" >> runs/e87/boxes.txt
  ( until [ "$(~/.local/bin/vastai show instance $ID --raw | python3 -I -c "import json,sys; print(json.load(sys.stdin).get('actual_status'))")" = "running" ]; do sleep 15; done; sleep 20; bash scratch/e87_arm.sh e87$1 $ID scratch/e87_job_$1.sh > logs/e87/arm_$1.log 2>&1 || (sleep 30; bash scratch/e87_arm.sh e87$1 $ID scratch/e87_job_$1.sh >> logs/e87/arm_$1.log 2>&1) ) &
done
wait
echo LAUNCH_DONE
