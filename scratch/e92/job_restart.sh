# E92's restart arm, run in ~/looplens on the box after the states: train a restart reader on the 15 training kinds, read it, v11m's rsg and the unedited model on the held-out kinds.
set -e -o pipefail
set -a; . ./.env; set +a
.venv/bin/python e92_box_restart.py train e92rs ranks=16 epochs=2 2>&1 | tee logs/restart_train.log
.venv/bin/python e92_box_restart.py read e92rs-r16,v11rsg,model e92test 2>&1 | tee logs/restart_read.log
echo E92_RESTART_DONE
