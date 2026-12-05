# wait for the E100 box to run, then arm it
cd /home/ek/wgmn/looplens
ID=$1
until [ "$(~/.local/bin/vastai show instance $ID --raw | python3 -I -c "import json,sys; print(json.load(sys.stdin).get('actual_status'))")" = "running" ]; do sleep 15; done
sleep 20
bash scratch/e100_arm.sh $ID || (sleep 30; bash scratch/e100_arm.sh $ID)
echo LAUNCH_DONE
