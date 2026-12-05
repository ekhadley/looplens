# wait for each E96 box to run, then set it up and start its job
cd /home/ek/wgmn/looplens
for pair in "c 63058408" "d 63058412"; do
  set -- $pair
  ( until [ "$(~/.local/bin/vastai show instance $2 --raw | python3 -I -c "import json,sys; print(json.load(sys.stdin).get('actual_status'))")" = "running" ]; do sleep 15; done; sleep 20; bash scratch/e96_arm2.sh e96$1 $2 scratch/e96_job_$1.sh > logs/e96/arm_$1.log 2>&1 || (sleep 30; bash scratch/e96_arm2.sh e96$1 $2 scratch/e96_job_$1.sh >> logs/e96/arm_$1.log 2>&1) ) &
done
wait
echo LAUNCH_DONE
