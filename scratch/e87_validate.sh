# bash scratch/e87_validate.sh <tag>: harness runs of looped-lens-challenge/submission_<tag> on NDIF, three chains in parallel, each run judged with gpt-6-luna by e87_ndif.py
cd /home/ek/wgmn/looplens
T=$1
run() {  # name, data file, families...
  N=$1; F=$2; shift 2
  .venv/bin/python harness.py make $N $F "$@" > logs/e87/val_$N.log 2>&1
  .venv/bin/python harness.py run $N looped-lens-challenge/submission_$T >> logs/e87/val_$N.log 2>&1
  until ! systemctl --user is-active -q ll-s2-h-$N; do sleep 15; done
  .venv/bin/python e87_ndif.py $N >> logs/e87/val_$N.log 2>&1
}
( run e87_abc_$T data/e62_abc.jsonl; run e84p_$T data/e84.jsonl g-poem; run e87_shift_$T data/shift.jsonl; run e87_broad_$T data/broad.jsonl ) &
( run e84_$T data/e84.jsonl g-topic g-user g-emo g-lang g-art g-mlt g-held; run e87_cand_$T data/cand.jsonl ) &
( run evr_um_$T data/um.jsonl; run evr_umgen_$T data/umgen.jsonl; run e87_chain_$T data/e62_chain.jsonl; run e87_cand2_$T data/cand2.jsonl ) &
wait
echo VALIDATE_DONE
