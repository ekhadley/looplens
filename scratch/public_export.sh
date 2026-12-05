# Builds the public copy of this repo in ../looplens-public and pushes it to github.com/ekhadley/looplens as one commit: HEAD's files without the paths in EXCLUDE
# (the claudelog write-ups and copies of them, Discord and X material, other people's papers and notes on their repos), with the tailnet host in CLAUDE.md replaced.
# The full history is in github.com/ekhadley/looplens-private (this repo's origin).
#   bash scratch/public_export.sh
set -ex
ROOT=/home/ek/wgmn/looplens
OUT=/home/ek/wgmn/looplens-public
EXCLUDE="claudelog scratch/others scratch/audit scratch/tasklist_recovery scratch/tasklist_before_0840.md scratch/tasklist_before_1700.md scratch/tasklist_archive_before_0840.md scratch/d_live_prompt.md scratch/xposts lit/md"
cd $ROOT
test -z "$(git status --porcelain)"
rm -rf $OUT
mkdir $OUT
git archive HEAD | tar -x -C $OUT
cd $OUT
rm -r $EXCLUDE
sed -i -E 's#https://[a-z0-9]+\.tail[0-9a-f]+\.ts\.net#https://<host>#' CLAUDE.md
git init -q -b master
git add -A
$ROOT/.venv/bin/python $ROOT/scratch/public_scan.py
git commit -q -m "Looped Lens Challenge, phase 1: code, entries, data and figures"
git remote add origin git@github.com:ekhadley/looplens.git
git push -f origin master
