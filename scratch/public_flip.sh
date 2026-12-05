# Runs scratch/public_flip.py, then emails its log to the address given (through a camp session with the Gmail connector, as scratch/final_watch.py does).
#   bash scratch/public_flip.sh <address>    (log: runs/public/flip.log)
cd /home/ek/wgmn/looplens
date > runs/public/flip.log
.venv/bin/python scratch/public_flip.py >> runs/public/flip.log 2>&1
CODE=$?
echo "exit $CODE" >> runs/public/flip.log
[ $CODE = 0 ] && SUBJECT="[looplens] repos are public" || SUBJECT="[looplens] FAILED to make repos public (exit $CODE)"
printf 'Send exactly one email with the Gmail tool mcp__claude_ai_Gmail__send_message (load it with ToolSearch if needed), then stop. Do nothing else and do not read any files.\nto: %s\nsubject: %s\nbody (plain text, send as given):\n%s\n\nReply in one line: the id of the sent message, or the word FAILED and the error if the send failed.' "$1" "$SUBJECT" "$(tail -30 runs/public/flip.log)" | /home/ek/.local/bin/camp run --cwd /home/ek/wgmn/looplens --name ll-email --wait >> runs/public/flip_email.log 2>&1
exit $CODE
