import os, collections
hub = {}  # (basename, size) -> hub path
hubpath = {}
for name in ["looplens-acts", "looplens-jlens", "looplens-sup"]:
    for line in open(f"scratch/hub_{name}.tsv"):
        p, s = line.rstrip("\n").split("\t")
        hub.setdefault((os.path.basename(p), int(s)), []).append(f"{name}:{p}")
missing = collections.Counter(); present = collections.Counter(); miss_files = collections.defaultdict(list)
for root in ["acts", "runs", "weights", "data", "logs", "figures"]:
    for dp, dn, fn in os.walk(root):
        for f in fn:
            p = os.path.join(dp, f); s = os.path.getsize(p)
            top = "/".join(p.split("/")[:2])
            if (f, s) in hub: present[top] += s
            else: missing[top] += s; miss_files[top].append((s, p))
print("TOP-LEVEL: on hub GB / missing GB")
for top in sorted(set(present) | set(missing), key=lambda t: -(present[t] + missing[t])):
    if present[top] + missing[top] > 50e6:
        print(f"  {present[top]/1e9:7.2f}  {missing[top]/1e9:7.2f}  {top}")
print("\nLARGEST MISSING FILES")
allm = sorted([x for v in miss_files.values() for x in v], reverse=True)
for s, p in allm[:40]: print(f"  {s/1e9:6.2f}  {p}")
print(f"total missing {sum(s for s,_ in allm)/1e9:.1f} GB in {len(allm)} files")
