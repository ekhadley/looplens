# rent E109's seven boxes and arm each (scratch/e109_arm.sh) once it runs and answers ssh: rent <box> <offer> <fallback offer>. An instance that Vast stops is started again, and armed again
# if it was stopped after arming; an offer that gives no running box with ssh in 10 minutes is destroyed and the fallback tried.
cd /home/ek/wgmn/looplens
V=~/.local/bin/vastai
state() { $V show instance $1 --raw | python3 -I -c "import json,sys; i=json.load(sys.stdin); p=i.get('ports') or {}; print(i.get('actual_status'), i.get('intended_status'), (i.get('public_ipaddr') or '-').strip(), (p.get('22/tcp') or [{}])[0].get('HostPort', '-'))"; }
up() {  # wait until the instance runs and answers ssh, starting it again if Vast stops it; fails after 10 minutes
  for n in $(seq 60); do
    read ST INT IP PORT <<< "$(state $1)"
    [ "$INT" = "stopped" ] && $V start instance $1
    [ "$ST" = "running" ] && [ "$PORT" != "-" ] && /usr/bin/ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -p $PORT root@$IP true 2>/dev/null && return 0
    sleep 10
  done
  return 1
}
rent() {
  B=$1; shift
  for OFFER in "$@"; do
    ID=$($V create instance $OFFER --image nvidia/cuda:12.4.1-runtime-ubuntu22.04 --disk 150 --ssh --direct --label ll-e109$B --raw | python3 -I -c "import json,sys; print(json.load(sys.stdin)['new_contract'])") || continue
    echo "box $B: offer $OFFER, instance $ID"
    if up $ID && bash scratch/e109_arm.sh $B $ID; then
      echo "box $B: ARMED_OK $ID"
      for n in $(seq 16); do  # Vast stopped E107's instances two minutes after they were rented: watch for 8 minutes and arm again after a stop
        sleep 30
        read ST INT IP PORT <<< "$(state $ID)"
        if [ "$INT" = "stopped" ]; then echo "box $B: stopped by Vast, starting again"; up $ID && bash scratch/e109_arm.sh $B $ID && echo "box $B: REARMED $ID"; fi
      done
      return
    fi
    echo "box $B: offer $OFFER failed, destroying $ID"; $V destroy instance $ID
  done
  echo "box $B: NO_BOX"
}
rent b0 36216859 31745059 > logs/e109/rent_b0.log 2>&1 &
rent b1 53484236 47744581 > logs/e109/rent_b1.log 2>&1 &
rent b2 54924110 52503523 > logs/e109/rent_b2.log 2>&1 &
rent b3 62655563 63072431 > logs/e109/rent_b3.log 2>&1 &
rent b4 54273869 44726863 > logs/e109/rent_b4.log 2>&1 &
rent b5 62588774 62321411 > logs/e109/rent_b5.log 2>&1 &
rent b6 62059917 42702277 > logs/e109/rent_b6.log 2>&1 &
wait
echo LAUNCH_DONE
