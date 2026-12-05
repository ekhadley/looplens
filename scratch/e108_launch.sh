# rent E108's nine boxes and arm each (scratch/e108_arm.sh) once it runs and answers ssh: rent <box> <offer> <fallback offer>. An instance that Vast stops is started again, and armed again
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
    ID=$($V create instance $OFFER --image nvidia/cuda:12.4.1-runtime-ubuntu22.04 --disk 150 --ssh --direct --label ll-e108$B --raw | python3 -I -c "import json,sys; print(json.load(sys.stdin)['new_contract'])") || continue
    echo "box $B: offer $OFFER, instance $ID"
    if up $ID && bash scratch/e108_arm.sh $B $ID; then
      echo "box $B: ARMED_OK $ID"
      for n in $(seq 16); do  # Vast stopped E107's instances two minutes after they were rented: watch for 8 minutes and arm again after a stop
        sleep 30
        read ST INT IP PORT <<< "$(state $ID)"
        if [ "$INT" = "stopped" ]; then echo "box $B: stopped by Vast, starting again"; up $ID && bash scratch/e108_arm.sh $B $ID && echo "box $B: REARMED $ID"; fi
      done
      return
    fi
    echo "box $B: offer $OFFER failed, destroying $ID"; $V destroy instance $ID
  done
  echo "box $B: NO_BOX"
}
rent r1 50546266 63199918 > logs/e108/rent_r1.log 2>&1 &
rent r2 61992640 58237200 > logs/e108/rent_r2.log 2>&1 &
rent lam0 58560958 59540583 > logs/e108/rent_lam0.log 2>&1 &
rent allA 60967135 62653069 > logs/e108/rent_allA.log 2>&1 &
rent allB 63006868 62321411 > logs/e108/rent_allB.log 2>&1 &
rent seed1 61520314 61490538 > logs/e108/rent_seed1.log 2>&1 &
rent seed2 55452099 56228590 > logs/e108/rent_seed2.log 2>&1 &
rent full0 39201904 60364332 > logs/e108/rent_full0.log 2>&1 &
rent full1 61893769 61508076 > logs/e108/rent_full1.log 2>&1 &
wait
echo LAUNCH_DONE
