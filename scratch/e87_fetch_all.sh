for A in e87 e87b e87c e87d; do
  scp -q -F /tmp/${A}_ssh.conf "ll-${A}:looplens/runs/restart/*e87*_tokens.json" runs/e87/box/
  scp -q -F /tmp/${A}_ssh.conf "ll-${A}:looplens/runs/restart/rsg-e87*-r16.*" runs/e87/
  scp -q -F /tmp/${A}_ssh.conf "ll-${A}:looplens/logs/*.log" runs/e87/boxlogs/
done
