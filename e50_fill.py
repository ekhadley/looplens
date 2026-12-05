#%% E50: fill the fingerprint cells that need no NDIF request, judged with the luna table. Runs land in runs/e50_<set>_<entry>/ (results.jsonl, score_card.json).
#   python e50_fill.py lineups   v2, v2_diag and v2_allsum on cand, broad, clean and arith2 from the box states' cached readouts (lineups.py), and the E43 baselines
#                                (logit and J-lens at the starter's ten visits, at the last token and at v5's position) on clean
#   python e50_fill.py calib     the calibration entries of calib.py on cand2 (all families but conj) from the NDIF states in acts/e45
import json
import sys
from concurrent.futures import ThreadPoolExecutor

from mechtools import *

from utils import tok, TableJudge, STARTER_VISITS, data
from lens_eval.run import evaluate
import lineups
import calib

V2 = lineups.V2  # {"chat": gen 44-47, "plain": gen 12, 24, 36, 43-47, "arith2": a2 42-47}, the v2 entry
DIAG = {"chat": V2["chat"], "plain": V2["arith2"], "arith2": V2["arith2"]}  # submission_v2_diag: a2 on every plain prompt, gen on every chat prompt, gate ignored
ALLSUM = V2["arith2"]  # submission_v2_allsum: a2 at 42-47 on every prompt (chat read at the appended token)
BASE = {"base-logit-app": lineups.lines("logit@c", STARTER_VISITS), "base-jlens-last": lineups.lines("jlens", STARTER_VISITS), "base-jlens-app": lineups.lines("jlens@c", STARTER_VISITS)}

if __name__ == "__main__" and sys.argv[1] == "lineups":
    lineups.add_sup("gen2-L-a1", "a2x-L")
    for s in ["cand", "broad", "clean", "arith2"]:
        for name, entry, gate_chat in [("v2", V2, True), ("v2_diag", DIAG, False), ("v2_allsum", ALLSUM, False)]:
            p = lineups.score_entry(entry, s, f"e50_{s}_{name}", gate_chat=gate_chat)
            print(f"{cyan}{s} {name}: {sum(p.values())}/{len(p)}{endc}", flush=True)
    for name, entry in BASE.items():
        p = lineups.score_entry(entry, "clean", f"e50_clean_{name}")
        print(f"{cyan}clean {name}: {sum(p.values())}/{len(p)}{endc}", flush=True)

if __name__ == "__main__" and sys.argv[1] == "calib":
    qs = {i: q for i, q in data.read_questions("data/cand2.jsonl").items() if q["family"] != "conj"}  # conj: phrase golds no token readout passes (E47), and not harvested
    judge = TableJudge()  # once: building the table reads every judge_calls.jsonl (1.4 GB), and two at a time overran 5 GB
    for entry, (lines, lb) in calib.ENTRIES.items():
        if os.path.exists(f"runs/e50_cand2_{entry}/results.jsonl"): continue
        subs = []
        for i, q in pbar(qs.items(), desc=entry):
            n = len(tok(q["model_input"], add_special_tokens=False)["input_ids"])
            acts = t.load(f"acts/e45/{i}.pt", mmap=True)
            assert acts.shape[1] in (n, n + 1), f"{i}: {acts.shape[1]} states for {n} tokens"  # a chat prompt was harvested with <|content_text|> appended
            subs.append({"id": i, "readouts": calib.entry_readouts(q, acts[:, :n], lines)})  # cut it off: these entries read the prompt as the leaderboard gives it
        print(f"{entry}: luna has never judged {judge.unknown(qs, subs):.1%} of these tokens")
        card = ThreadPoolExecutor().submit(evaluate, subs, name=f"e50_cand2_{entry}", model="luna-table", judge=judge, questions=qs, out_dir=f"runs/e50_cand2_{entry}").result()
        print(f"{cyan}cand2 {entry}: {card['overall']['passed']}/{card['overall']['n']}{endc}", flush=True)

#%% python e50_fill.py luna <entry> ...: the cand2 runs above judged again with gpt-6-luna (the luna table had never judged 16 to 56% of some entries' tokens), into runs/e50_cand2_<entry>_luna/
if __name__ == "__main__" and sys.argv[1] == "luna":
    qs = {i: q for i, q in data.read_questions("data/cand2.jsonl").items() if q["family"] != "conj"}
    for entry in sys.argv[2:]:
        subs = [json.loads(l) for l in open(f"runs/e50_cand2_{entry}/submissions.jsonl")]
        assert {s["id"] for s in subs} == set(qs), entry
        card = ThreadPoolExecutor().submit(evaluate, subs, name=f"e50_cand2_{entry}_luna", model="gpt-6-luna", questions=qs, out_dir=f"runs/e50_cand2_{entry}_luna").result()
        print(f"{cyan}cand2 {entry} (gpt-6-luna): {card['overall']['passed']}/{card['overall']['n']}, {card['run']['judge_calls_made']} calls{endc}", flush=True)
