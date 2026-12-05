#%% every lens tried so far, scored on the dev tier of the local test set with score_lens's default judge, the luna table. dashboard.py shows the results.
from huggingface_hub import hf_hub_download
from mechtools import *
from safetensors.torch import load_file

from utils import load_set, score_lens, headline, logit_lens, fitted_jlens, STARTER_VISITS

J = load_file(hf_hub_download("srujun/inkling2-jlens-v42", "jlens_v42_bf16.safetensors"), device="cuda")["J_active_42"]

def j_lens(model, h):
    """srujun's J-lens (huggingface.co/srujun/inkling2-jlens-v42). Its model card says J maps the state into post-norm unembedding space, so J h goes to the unembedding without the final norm."""
    return model.lm_head(h @ J.T)

E1_LOGIT, E1_SRUJUN, LAST10 = [33, 34, 35, 36, 43, 44, 45, 46, 47], [22, 24, 33, 34, 35, 36, 43, 44, 45, 46], list(range(38, 48))

METHODS = {  # run name -> (label, lens, visits). The E1 sets scored best on the 10 practice questions.
    "dev_logit_starter": ("logit/starter@last", logit_lens, STARTER_VISITS),
    "dev_logit_last10": ("logit/v38-47@last", logit_lens, LAST10),
    "dev_logit_e1": ("logit/v33-36,43-47@last", logit_lens, E1_LOGIT),
    "dev_jlens_starter": ("jlens-srujun-v42/starter@last", j_lens, STARTER_VISITS),
    "dev_jlens_e1": ("jlens-srujun-v42/v22,24,33-36,43-46@last", j_lens, E1_SRUJUN),
    "dev_jlens-final-fw160_mean_starter": ("jlens-final-fw160.mean/starter@last", fitted_jlens(STARTER_VISITS), STARTER_VISITS),
    "dev_jlens-final-fw160_mean_last10": ("jlens-final-fw160.mean/v38-47@last", fitted_jlens(LAST10), LAST10),
    "dev_jlens-final-fw160_mean_e1logit": ("jlens-final-fw160.mean/v33-36,43-47@last", fitted_jlens(E1_LOGIT), E1_LOGIT),
    "dev_jlens-final-fw160_mean_e1jlens": ("jlens-final-fw160.mean/v22,24,33-36,43-46@last", fitted_jlens(E1_SRUJUN), E1_SRUJUN),
    "dev_jlens-final-fw160_last_starter": ("jlens-final-fw160.last/starter@last", fitted_jlens(STARTER_VISITS, "J_last"), STARTER_VISITS),
}

#%% score each method on dev. Judge calls are cached in runs/<run name>/, so a rerun only judges what is new.

score_methods = True
if score_methods:
    dev = load_set("dev")
    results = {}
    for run, (label, lens, visits) in METHODS.items():
        _, results[run] = score_lens(dev, "acts/local", name=run, lens=lens, visits=visits, label=label)
        h, by = headline(dev, results[run])
        print(f"{cyan}{label}: headline {h:.3f}{endc}", {s: f"{p}/{n}" for s, (p, n) in by.items()})
