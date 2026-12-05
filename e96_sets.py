#%% E96 follow-up: the box read files for v11m's local sets, from v11m's own NDIF runs (runs/<run>/rows.jsonl), only the questions on the chat and plain routes (7 or 10 lines; the
# sum route's 5 lines use other readers and are left as they are) -> data/e96s_<set>.jsonl. With data/e93tr.jsonl present, its sel rows too -> data/e96s_e93sel.jsonl.
from mechtools import *

RUNS = {"e84": ["e84_v11m", "e84p_v11m"], "abc": ["e87_abc_v11m"], "broad": ["e87_broad_v11m"], "cand2": ["e87_cand2_v11m"], "cand": ["e87_cand_v11m"], "chain": ["e87_chain_v11m"],
        "shift": ["e87_shift_v11m"], "e92": ["e92_v11m"], "um": ["evr_um_v11m"], "umgen": ["evr_umgen_v11m"]}
if __name__ == "__main__":
    for s, runs in RUNS.items():
        rows = []
        for r in runs:
            n = {x["id"]: len(x["readouts"]) for x in map(json.loads, open(f"runs/{r}/out/readouts.jsonl"))}
            rows += [q for q in map(json.loads, open(f"runs/{r}/rows.jsonl")) if n[q["id"]] in (7, 10)]
        assert len({q["id"] for q in rows}) == len(rows), s
        with open(f"data/e96s_{s}.jsonl", "w") as f: f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in rows)
        print(s, len(rows))
    if os.path.exists("data/e93tr.jsonl"):
        sel = [q for q in map(json.loads, open("data/e93tr.jsonl")) if q["split"] == "sel"]
        with open("data/e96s_e93sel.jsonl", "w") as f: f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in sel)
        print("e93sel", len(sel))
