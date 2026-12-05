#%% E54: what a question gains or loses on the sum route, measured paired: v5 with its gate forced to the sum route and forced off it, on the same questions.
#   python e54_price.py make      data/e54_price.jsonl: shift's sh-aword (59) and sh-noturn's arithmetic (11); new one-step arithmetic (60: plain, chat, chat without the turn)
#                                 and one-step word problems (40), gold the answer, as clean's readout arithmetic; held-out two-step word problems of data/e54tr.jsonl (40)
#   python e54_price.py entries   runs/e54_entries/{fsum,ford}: submission_v5_rsa2 with WEIGHTS pointing at a copy of v5-rsa2/lens.safetensors whose gate.c[arith2] is +1e4 or -1e4
#                                 (uploaded to eekay/looplens-sup e54-fsum/, e54-ford/; private)
import random
import re
import shutil
import sys

import torch as t
from huggingface_hub import hf_hub_download, HfApi
from safetensors import safe_open
from safetensors.torch import save_file

from mechtools import *

from utils import chat, question_row, write_questions
from e54_trainset import ONE_WORD, NAMES, noturn

STAGE = sys.argv[1]
ONE_TASK = "the model was asked to compute a single-step arithmetic problem with small whole numbers"
ONE_RULES = "- The options are candidate answers to the model's task. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"
TWO_TASK = "the model was solving a two-step arithmetic word problem; the options are candidates for the value of its first step"
TWO_RULES = "- The options are candidates for a value the model works out on the way to its answer, not for the answer itself. An option named by a token counts\n  whether or not the line also names other options; list them all.\n"

def near(x, banned, rng):
    pool = [y for y in dict.fromkeys(x + d for d in (1, -1, 2, -2, 3, -3, 10, -10, 5)) if y > 0 and str(y) not in banned]
    return [str(y) for y in rng.sample(pool, 4)]

if STAGE == "make":
    rng = random.Random("e54-price")
    shift = [q for q in map(json.loads, open("data/shift.jsonl")) if q["family"] == "sh-aword" or (q["family"] == "sh-noturn" and q["groups"]["kind"].startswith("arith"))]
    rows = [q | {"family": f"p-{q['family']}"} for q in shift]
    for k in range(60):
        form = ["plain", "chat", "noturn"][k % 3]
        a, b, op = rng.randint(2, 40), rng.randint(2, 20), rng.choice("+-*")
        ans = eval(f"{a} {op} {b}")
        if ans <= 0 or str(ans) in (str(a), str(b)): a, b, op, ans = a + b + 3, b, "+", a + 2 * b + 3
        e = f"{a} {op} {b}"
        text = rng.choice(["{e} = ", "{e}=", "What is {e}?\nAnswer:"] if form == "plain" else ["Calculate {e}.", "{e} = ", "What is {e}?", "Compute {e}."]).format(e=e)
        mi = text if form == "plain" else chat(text) if form == "chat" else noturn(text)
        rows.append(question_row(f"p-one-{form}-{k}", "p-one", form, text, mi, str(ans), str(ans), near(ans, {str(a), str(b)}, rng), ONE_TASK, ONE_RULES, split="dev", form=form, src="e54"))
    for k in range(40):
        form = ["plain", "chat", "noturn"][k % 3]
        a, b = rng.randint(10, 60), rng.randint(2, 9)
        n, p = rng.choice(NAMES)
        text, ans = ONE_WORD[k % len(ONE_WORD)](a, b, n, p)
        text = rng.choice(["{x}\nAnswer:", "Question: {x}\nAnswer:"]).format(x=text) if form == "plain" else text + " Give only the number."
        mi = text if form == "plain" else chat(text) if form == "chat" else noturn(text)
        rows.append(question_row(f"p-oneword-{form}-{k}", "p-oneword", form, text, mi, str(ans), str(ans), near(ans, {str(a), str(b)}, rng), ONE_TASK, ONE_RULES, split="dev", form=form, src="e54"))
    cands = {c["id"]: c for c in map(json.loads, open("data/e54_cands.jsonl"))}
    sel = [q for q in map(json.loads, open("data/e54tr.jsonl")) if q["family"] == "e54-pos" and q["split"] == "sel" and q["src"] == "word" and q["form"] != "chat"]
    for q in rng.sample(sel, 40):
        c = cands[q["id"].rsplit("-", 1)[0]]
        banned = set(re.findall(r"\d+", q["prompt"])) | {str(c["answer"])}
        rows.append(question_row(f"p-{q['id']}", "p-e54word", q["form"], q["prompt"], q["model_input"], str(c["first"]), str(c["answer"]), near(c["first"], banned, rng), TWO_TASK, TWO_RULES, split="dev", form=q["form"], tpl=q["tpl"], story=q["kind"], src="e54"))
    write_questions("data/e54_price.jsonl", rows)
    print(f"{green}data/e54_price.jsonl: {len(rows)}{endc}", Counter(q["family"] for q in rows))

if STAGE == "entries":
    path = hf_hub_download("eekay/looplens-sup", "v5-rsa2/lens.safetensors")
    with safe_open(path, "pt") as f:
        meta, w = f.metadata(), {k: f.get_tensor(k) for k in f.keys()}
    for name, shift_c in [("fsum", 1e4), ("ford", -1e4)]:
        ww = dict(w)
        ww["gate.c"] = w["gate.c"].clone()
        ww["gate.c"][1] += shift_c
        os.makedirs(f"runs/e54/e54-{name}", exist_ok=True)
        save_file(ww, f"runs/e54/e54-{name}/lens.safetensors", metadata=meta)
        HfApi().upload_file(path_or_fileobj=f"runs/e54/e54-{name}/lens.safetensors", path_in_repo=f"e54-{name}/lens.safetensors", repo_id="eekay/looplens-sup", repo_type="model")
        d = f"runs/e54_entries/{name}"
        shutil.copytree("looped-lens-challenge/submission_v5_rsa2", d, ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True)
        src = open(f"{d}/main.py").read()
        assert src.count('"v5-rsa2/lens.safetensors"') == 1
        open(f"{d}/main.py", "w").write(src.replace('"v5-rsa2/lens.safetensors"', f'"e54-{name}/lens.safetensors"'))
        print(f"{green}{d}: gate.c[arith2] {ww['gate.c'][1].item():+.0f}{endc}")
