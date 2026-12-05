# Inventory of the local eval sets: per family size, format, gold length, hidden step, answer among options, gold in prompt, and pass rates of the main entries.
import json, sys
from collections import Counter, defaultdict
from utils import tok

def n_sp(g):
    ids = tok(" " + g, add_special_tokens=False)["input_ids"]
    return len(ids) - (tok.decode(ids[:1]) == " ")

def fmt(r):
    m = r["model_input"]
    if "<|message_user|>" not in m: return "plain"
    if m.endswith("<|message_model|>") or m.endswith("<|content_text|>"): return "chat"
    if m.endswith("<|end_message|>"): return "noturn"
    return "prefill"

SETS = sys.argv[1:] or ["clean", "broad", "cand", "cand2", "shift", "e62_chain", "e66_wrongbridge", "um", "umgen", "chatwrap", "arith2", "arith2s", "arith2h", "e55_ood"]
sc = {v: json.load(open(f"runs/e51_score{'' if v == 'all' else '_' + v}.json"))["entries"] for v in ("all", "one")}
for s in SETS:
    rows = [json.loads(l) for l in open(f"data/{s}.jsonl")]
    fam = defaultdict(list)
    for r in rows:
        f = r["family"]
        if s == "clean": f = f"{r['family']}:{r.get('source')}" + (":" + r["groups"].get("kind", "")[:6] if r["family"] == "readout" and r["groups"].get("kind") in ("arith", "day", "month") else "")
        fam[f].append(r)
    print(f"\n== {s}: {len(rows)} rows, keys beyond the base: {sorted(set(rows[0]) - {'id','family','prompt','model_input','read_position','read_token','intermediate','answer','options','task_type','rules','groups'})}")
    print(f"{'family':26s} {'n':>4s} {'fmt':8s} {'1tok':>4s} {'hid':>4s} {'ansopt':>6s} {'goldinP':>7s} {'kinds':>5s} {'uniqG':>5s}")
    for f, rs in sorted(fam.items()):
        one = sum(n_sp(r["intermediate"]) == 1 for r in rs)
        hid = sum(str(r["intermediate"]).lower() != str(r.get("answer")).lower() for r in rs)
        ao = sum(str(r.get("answer")) in map(str, r["options"]) and str(r["intermediate"]) != str(r.get("answer")) for r in rs)
        gp = sum(str(r["intermediate"]).lower() in r["model_input"].lower() for r in rs)
        fm = Counter(fmt(r) for r in rs).most_common(1)[0][0]
        kinds = len({json.dumps(r.get("groups")) for r in rs})
        print(f"{f:26s} {len(rs):4d} {fm:8s} {one:4d} {hid:4d} {ao:6d} {gp:7d} {kinds:5d} {len({r['intermediate'] for r in rs}):5d}")
