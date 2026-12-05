# bash scratch/e110/rent.sh <name> <offer> [fallback offers]: rents a box labelled ll-e110<name>, waits until it answers ssh (10 minutes, else destroys it and tries the next offer),
# and runs e84_setup.sh (ssh alias ll-e110<name>, config /tmp/e110<name>_ssh.conf). Prints RENTED <name> <instance id>, or NO_BOX.
cd /home/ek/wgmn/looplens
V=~/.local/bin/vastai
KEY=$(grep '^VASTAI_API_KEY=' ~/.env | cut -d= -f2- | tr -d "\"'")
B=$1; shift
state() { $V show instance $1 --raw | python3 -I -c "import json,sys; i=json.load(sys.stdin); p=i.get('ports') or {}; print(i.get('actual_status'), i.get('intended_status'), (i.get('public_ipaddr') or '-').strip(), (p.get('22/tcp') or [{}])[0].get('HostPort', '-'))"; }
for OFFER in "$@"; do
  ID=$($V create instance $OFFER --image nvidia/cuda:12.4.1-runtime-ubuntu22.04 --disk 150 --ssh --direct --label ll-e110$B --raw | python3 -I -c "import json,sys; print(json.load(sys.stdin)['new_contract'])") || continue
  for n in $(seq 60); do
    read ST INT IP PORT <<< "$(state $ID)"
    [ "$INT" = "stopped" ] && $V start instance $ID
    if [ "$ST" = "running" ] && [ "$PORT" != "-" ] && /usr/bin/ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -p $PORT root@$IP true 2>/dev/null; then
      bash e84_setup.sh $ID e110$B | tail -1 && echo "RENTED $B $ID" && echo $ID > runs/e110/box_$B.id && exit 0
    fi
    sleep 10
  done
  echo "offer $OFFER failed, destroying $ID"; curl -s -X DELETE "https://console.vast.ai/api/v0/instances/$ID/" -H "Authorization: Bearer $KEY" > /dev/null
done
echo "NO_BOX $B"; exit 1
