# Deletes local tensor files that are on the Hub (matched by file name and size): acts/ (except acts/local), runs/, weights/jlens-final-fw160/, weights/e73/. Keeps text files (json, jsonl, md, html, log, ...).
import os, sys, collections
hub = set()
for name in ["looplens-acts", "looplens-jlens", "looplens-sup"]:
    for line in open(f"scratch/hub_{name}.tsv"):
        p, s = line.rstrip("\n").split("\t")
        hub.add((os.path.basename(p), int(s)))
keep_ext = {".json", ".jsonl", ".md", ".html", ".txt", ".log", ".csv", ".py", ".tsv", ".yaml", ".yml", ".sh"}
gone = collections.Counter()
for root in ["acts", "runs", "weights/jlens-final-fw160", "weights/e73"]:
    for dp, dn, fn in os.walk(root):
        if dp.startswith("acts/local") or "/.cache" in dp: continue
        for f in fn:
            p = os.path.join(dp, f); s = os.path.getsize(p)
            if os.path.splitext(f)[1] in keep_ext or (f, s) not in hub: continue
            gone["/".join(p.split("/")[:2])] += s
            if sys.argv[1:] == ["delete"]: os.remove(p)
for k, v in sorted(gone.items(), key=lambda kv: -kv[1])[:12]: print(f"  {v/1e9:6.1f}  {k}")
print(f"total {sum(gone.values())/1e9:.1f} GB", "deleted" if sys.argv[1:] == ["delete"] else "(dry run)")
