#%% E12: give the labelled dev and holdout runs results on questions added to data/clean.jsonl after they were scored (the fresh two-hop questions).
# Each run's lens is rebuilt from its label, its lines from runs/<name>/meta.json, and only the new questions are read. The run is then judged again
# as a whole with its own judge (gpt-6-luna or the luna table), so cached calls are reused and only the new questions cost anything. A run whose lens
# cannot be rebuilt here is listed and left as it is.
from glob import glob

from calib import *
from utils import load_set, logit_lens

def sup(name):
    return lambda: (sup_lens(name)[0], list(range(48)))

LENSES = {  # lens name (the label's first part) -> () -> (lens, the visits it reads, in the order of its rows)
    "logit": lambda: (logit_lens, list(range(48))),
    "jlens-final-fw160.mean": lambda: (fitted_jlens(range(48)), list(range(48))),
    "jlens-final-fw160.last": lambda: (fitted_jlens(range(48), "J_last"), list(range(48))),
    "jlens-srujun-v42": lambda: ((lambda J: (lambda model, h: model.lm_head(h @ J.T)))(load_file(hf_hub_download("srujun/inkling2-jlens-v42", "jlens_v42_bf16.safetensors"), device="cuda")["J_active_42"]), list(range(48))),
    "sup-jlens-tr2880-r256o": sup("J256o"), "sup-jlens-tr3271-r256o": sup("J256o-at"), "sup-jlens-tr3675-r256o": sup("J256o-at2"), "sup-logit-tr2880-r256": sup("L256"),
    "sup-peterlurf-v1": lambda: ink_lens("ink_lens.safetensors"), "sup-peterlurf-v3": lambda: ink_lens("ink_lens_v3.safetensors"),
    "sup-peterlurf-v4": lambda: ink_lens("ink_lens_v4.safetensors"), "sup-peterlurf-v5": lambda: ink_lens("ink_lens_v5.safetensors"),
}
COMBOS = {"combo_plain_all": "plain|all", "combo_plain_sup": "plain|sup", "combo_plain_sup+ink-last": "plain|sup+ink@last", "combo_plain_no-ink": "plain|no-ink"}  # multi-lens runs -> their key in runs/combo_found.json

def lines_of(name, meta):
    """[(source, visit, rule)] for a run, with its lens registered in SOURCES, or None if the run's lens cannot be rebuilt here."""
    lens_name, rest = meta["label"].split("/", 1)
    combo = name.split("_", 1)[1]
    if combo in COMBOS:
        return [tuple(x) for x in json.load(open("runs/combo_found.json"))[COMBOS[combo]]]
    if lens_name not in LENSES:
        return None
    if lens_name not in SOURCES:
        SOURCES[lens_name] = LENSES[lens_name]()
    if isinstance(meta["pos"], str):  # "4@before_q, 20@last, ..."
        return [(lens_name, int(v), rule) for v, rule in (x.split("@") for x in meta["pos"].split(", "))]
    rule = rest.rsplit("@", 1)[1]
    assert rule in ("last", "qmark"), (name, rule)
    return [(lens_name, v, rule) for v in meta["visits"]]

sets = {"dev": load_set("dev"), "holdout": load_set("holdout")}
skipped = []
for path in sorted(glob("runs/*/meta.json")):
    name = path.split("/")[1]
    split = name.split("_", 1)[0]
    if split not in sets:
        continue
    meta = json.load(open(path))
    questions = sets[split]
    old = {s["id"]: s for s in map(json.loads, open(f"runs/{name}/submissions.jsonl"))}
    new = [i for i in questions if i not in old]
    if not new:
        continue
    lines = lines_of(name, meta)
    if lines is None:
        skipped.append(name)
        continue
    subs = [old[i] for i in questions if i in old] + [{"id": i, "readouts": entry_readouts(questions[i], t.load(f"acts/local/{i}.pt", mmap=True), lines)} for i in new]
    judge_model = "gpt-6-luna" if meta["judge"] == "gpt-6-luna" else "luna-table"
    judge = TableJudge() if judge_model == "luna-table" else None
    card = ThreadPoolExecutor().submit(evaluate, subs, name=name, model=judge_model, judge=judge, questions=questions, out_dir=f"runs/{name}").result()
    json.dump({**meta, "judge": card["run"]["judge_model"]}, open(path, "w"))
    for key in [k for k in SOURCES if k in LENSES and k != "logit"]:  # each rebuilt lens holds up to a GB of matrices on the GPU, so it is rebuilt per run
        del SOURCES[key]
    t.cuda.empty_cache()
    print(f"{name}: {len(new)} new questions, judge calls made {card['run']['judge_calls_made']}, cost ${card['run']['judge_cost_usd']}")
print(f"not rebuilt, left without the new questions: {skipped}")
