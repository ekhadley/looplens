#%% E106: restart edits changed at inference, on NDIF. Builds the question set and one diagnostic entry per run, and starts the runs together.
#   python e106_entry.py make             data/e106_q.jsonl (12 questions of each of 29 families) and scratch/e106/<run>/ (scratch/e106_diag with the run's lines.json)
#   then, per run: python harness.py make e106_<run> data/e106_q.jsonl && python harness.py run e106_<run> scratch/e106/<run>
# A line is [reader, the visit its weights were trained at, the visit edited, strength]; the readers are the entry's (rsp 26, 29; rsw 37, 38; rsn 39, 40).
import random
import shutil

from mechtools import *

RUNS = {
    "strength": [["rsw", 38, 38, c] for c in (0.5, 0.75, 1.0, 1.5, 2.0)] + [["rsp", 29, 29, c] for c in (0.5, 0.75, 1.0, 1.5, 2.0)],
    # a reader at the same layer on another pass: pass 3 to pass 2, pass 2 to pass 3; then a reader at the next layer of its own pass, which says whether the layer matters at all
    "pass2": [["rsp", 26, 26, 1.0], ["rsw", 37, 37, 1.0], ["rsn", 39, 39, 1.0], ["rsw", 37, 25, 1.0], ["rsw", 38, 26, 1.0], ["rsn", 39, 27, 1.0], ["rsn", 40, 28, 1.0], ["rsp", 26, 38, 1.0], ["rsp", 29, 41, 1.0], ["rsw", 37, 38, 1.0]],
    "pass1": [["rsw", 38, 38, 1.0], ["rsp", 29, 29, 1.0], ["rsw", 37, 13, 1.0], ["rsw", 38, 14, 1.0], ["rsn", 40, 16, 1.0], ["rsp", 26, 14, 1.0], ["rsp", 29, 17, 1.0], ["rsw", 38, 37, 1.0], ["rsp", 26, 29, 1.0], ["rsp", 29, 26, 1.0]],
}
FAMILIES = {  # group -> families; e93 and e98 rows are named by their kind
    "context latent": ["g-topic", "g-user", "g-emo", "g-lang", "g-held"],
    "planned word": ["g-poem", "e93:saying", "e93:parallel", "e93:contrast", "e93:sequence", "e93:endjob", "e98:pattern", "e98:seq", "e98:idiom", "e98:scene"],
    "hidden step": ["multihop", "arith2-eq", "chain", "sc-qa", "mmh", "sh-3hop", "sh-num"],
    "next token": ["readout", "broad"],
    "e92 test kinds": ["e92-taller", "e92-speaker", "e92-food", "e92-weather"],
    "typo": ["g-mlt"],
}
N = 12

if __name__ == "__main__":
    rows = {}
    for f in ["data/e96s_e93tr.jsonl", "data/e98.jsonl", "data/e104_sums.jsonl"] + [f"data/e96s_{s}.jsonl" for s in ("e84", "abc", "broad", "cand2", "cand", "chain", "shift", "e92", "um", "umgen")]:
        for q in map(json.loads, open(f)):
            fam = f"e93:{q['groups']['kind']}" if q["family"] == "e93tr" else q["family"].replace("e98-", "e98:") if q["family"].startswith("e98") else "broad" if "broad" in f else q["family"]
            rows.setdefault(q["id"], q | {"family": fam})
    random.seed(0)
    out = []
    for group, fams in FAMILIES.items():
        for fam in fams:
            pool = sorted((q for q in rows.values() if q["family"] == fam), key=lambda q: q["id"])
            assert len(pool) >= N, (fam, len(pool))
            out += [q | {"e106_group": group} for q in random.sample(pool, N)]
    with open("data/e106_q.jsonl", "w") as f: f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in out)
    print(f"data/e106_q.jsonl: {len(out)} questions, {len(FAMILIES)} groups")
    for run, lines in RUNS.items():
        assert len(lines) == 10
        shutil.copytree("scratch/e106_diag", f"scratch/e106/{run}", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
        json.dump(lines, open(f"scratch/e106/{run}/lines.json", "w"))
        print(f"scratch/e106/{run}: {lines}")
