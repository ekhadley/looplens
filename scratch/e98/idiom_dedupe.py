import json, collections
p="data/e98/raw/idiom.jsonl"; seen=set(); c=collections.Counter(); out=[]
for l in open(p):
    r=json.loads(l)
    if r["text"] in seen or c[r["gold"]]>=3: continue
    seen.add(r["text"]); c[r["gold"]]+=1; out.append(l)
open(p,"w").writelines(out); print(len(out))
