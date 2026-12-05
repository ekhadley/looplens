#%% E8: Peter Lu's ink lens (huggingface.co/Peterlurf/ink-lens), a lens trained on labels, scored on the local test set.
# It adds a trained rank-256 map to the logit lens, one per visit: lm_head(alpha * norm(h) + B A rms(h) + b). His model card says the maps were fit on prompts
# written for the purpose, so that the unembedding names the answer of a one-step task or the intermediate of a two-step one.
# His visit v is the state leaving visit v, which acts/local holds as the state entering visit v + 1 (the second cell checks this). Labels and run folders use our numbers.
import json

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from mechtools import *

from utils import local, tok, load_set, score_lens, headline, compare_lenses, logit_lens
from lens_eval.scoring import _norm

REVISION = "21a090e0fa0c3e10e7c4c9d4eb4500b1a573080f"
# version -> (file, the visits it reads in our numbering). v1 is the whole of his entry of 2026-11-24 19:00 UTC, 0.817 on the leaderboard.
# The later files are the trained lines of entries that also read his visits 11, 15 and 16 with weights that are not on the Hub.
VERSIONS = {
    "v1": ("ink_lens.safetensors", "v36,43-46"),
    "v3": ("ink_lens_v3.safetensors", "v36,43,46"),
    "v4": ("ink_lens_v4.safetensors", "v36,43-44,46"),
    "v5": ("ink_lens_v5.safetensors", "v36,43-44"),
}

def ink_lens(version):
    """One version of the ink lens. Returns (lens, his visits). The lens takes h as [len(visits), d_model], one row per visit in this order."""
    w = load_file(hf_hub_download("Peterlurf/ink-lens", VERSIONS[version][0], revision=REVISION), device="cuda")
    his = sorted({int(k.split(".")[0][1:]) for k in w})
    A, B, b, alpha = (t.stack([w[f"v{v}.{k}"].float() for v in his]) for k in ("A", "B", "b", "alpha"))
    def lens(model, h):
        rms = h.float() * h.float().pow(2).mean(-1, keepdim=True).rsqrt()
        translated = t.einsum("vdr,vre,ve->vd", B, A, rms)
        return model.lm_head((alpha[:, None] * model.model.language_model.norm(h).float() + translated + b).bfloat16())
    return lens, his

dev = load_set("dev")

#%% which state was each map trained on? The share of dev questions whose top token is the gold, per visit, reading his visit v three ways.
acts = {i: t.load(f"acts/local/{i}.pt", mmap=True) for i in dev}

def top1_gold(lens, visits, pos):
    hits = [[_norm(tok.decode([j])) == _norm(q["intermediate"]) for j in lens(local, acts[i][visits, pos].cuda()).argmax(-1).tolist()] for i, q in dev.items()]
    return np.mean(hits, 0).round(2).tolist()

for version in VERSIONS:
    lens, his = ink_lens(version)
    leaving = [v + 1 for v in his]
    print(f"{cyan}{version}, his visits {his}{endc}")
    print(f"  state entering the visit, last token:       {top1_gold(lens, his, -1)}")
    print(f"  state leaving the visit, last token:        {top1_gold(lens, leaving, -1)}")
    print(f"  state leaving the visit, second to last:    {top1_gold(lens, leaving, -2)}")

#%% score on dev. v1 is judged by gpt-6-luna, as the first run of a new kind of lens, and its calls extend the luna table that judges the rest.
results = {}
_, results["logit"] = score_lens(dev, "acts/local", name="dev_logit_ink-v1-lines", lens=logit_lens, visits=[36, 43, 44, 45, 46], label="logit/v36,43-46@last")
for version, (_, visit_label) in VERSIONS.items():
    lens, his = ink_lens(version)
    judge_model = "gpt-6-luna" if version == "v1" else "luna-table"
    _, results[version] = score_lens(dev, "acts/local", name=f"dev_sup-peterlurf-{version}_all", lens=lens, visits=[v + 1 for v in his], judge_model=judge_model, label=f"sup-peterlurf-{version}/{visit_label}@last")

#%% the scores, beside the starter lens and our best searched entry
def saved(run):
    return {r["id"]: r for r in map(json.loads, open(f"runs/{run}/results.jsonl"))}

results["starter"], results["best entry"] = saved("dev_logit_starter"), saved("dev_jlens-final-fw160_mean_search-mixed")
for name, r in results.items():
    h, by = headline(dev, r)
    print(f"{cyan}{name}: headline {h:.3f}{endc}", {s: f"{p}/{n}" for s, (p, n) in by.items()}, f"multilingual {np.mean([r[i]['pass'] for i, q in dev.items() if q['family'] == 'multilingual']):.2f}")
for a in ("logit", "starter", "best entry"):
    print(f"{purple}v1 minus {a}{endc}", compare_lenses(dev, results[a], results["v1"]))

#%% v1 on holdout, with gpt-6-luna. It shares the dev run's label, so the dashboard shows the two as one row.
holdout = load_set("holdout")
lens, his = ink_lens("v1")
_, held = score_lens(holdout, "acts/local", name="holdout_sup-peterlurf-v1_all", lens=lens, visits=[v + 1 for v in his], judge_model="gpt-6-luna", label="sup-peterlurf-v1/v36,43-46@last")
h, by = headline(holdout, held)
print(f"{cyan}v1 on holdout: headline {h:.3f}{endc}", {s: f"{p}/{n}" for s, (p, n) in by.items()})
