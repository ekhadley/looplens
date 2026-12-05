#%% E113 strict-local helper module: zero NDIF, zero API, zero network.
# Loads local unembedding/norm, local cached tokenizer, local TableJudge (cached pickle),
# local datasets, and local paired bootstrap scoring.
import hashlib
import json
import os
import pickle
import re
import sys
import time
from collections import Counter, defaultdict
from glob import glob

import numpy as np
import torch as t
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoTokenizer

from mechtools import *

sys.path.append("looped-lens-challenge/final-evals")
from lens_eval import scoring

OUT_DIR = "runs/e113"
os.makedirs(OUT_DIR, exist_ok=True)


def load_unembed(device: str = "cuda"):
    """Load local unembedding U [200058, 2304] bf16 and final norm weight G [2304] f32."""
    w = load_file("weights/unembed.safetensors", device=device)
    u = w["model.llm.unembed.weight"][:200058]
    g = w["model.llm.norm.weight"].float()
    return u, g


def load_tok():
    """Load Inkling-2-Mini tokenizer strictly from local cache."""
    return AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini", local_files_only=True)


def parse_judge_prompt(user: str):
    readout, options = user.split("\nOPTIONS:")
    lines = {row[1]: row[4:].split(" | ") for row in readout.split("best first):\n", 1)[1].split("\n") if row[:1] == "["}
    return lines, dict(re.findall(r"^([A-E])\. (.*)$", options, re.M))


def build_luna_table(min_rate: float = 0.5):
    """Build (token, option) lookup table from all local runs/*/judge_calls.jsonl."""
    named, could, judged, seen = Counter(), Counter(), [], defaultdict(set)
    paths = sorted(glob("runs/*/judge_calls.jsonl"))
    for path in paths:
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                c = json.loads(line)
                if c.get("model") != "gpt-6-luna" or not c.get("parsed"):
                    continue
                lines, options = parse_judge_prompt(c["user"])
                lines = {k: {scoring._norm(x) for x in v} for k, v in lines.items()}
                options = {k: scoring._norm(o) for k, o in options.items()}
                for option in options.values():
                    seen[option].update(*lines.values())
                cites = defaultdict(set)
                for ln in c["parsed"]["lines"]:
                    label = str(ln.get("line", "")).strip("[] ")
                    for e in ln.get("named") or []:
                        token = scoring._norm(e.get("token", ""))
                        option = options.get(str(e.get("option", "")).strip().upper()[:1])
                        if option and token in lines.get(label, ()):
                            cites[label, option].add(token)
                named.update((token, option) for (_, option), tokens in cites.items() for token in tokens)
                judged.append((lines, options, cites))
    tokens_naming = defaultdict(set)
    for token, option in named:
        tokens_naming[option].add(token)
    for lines, options, cites in judged:
        for label, tokens in lines.items():
            for option in options.values():
                cited = cites.get((label, option), ())
                could.update((token, option) for token in tokens & tokens_naming[option] if token in cited or not cited)
    table = {pair for pair, n in named.items() if n / could[pair] >= min_rate}
    return table, dict(seen)


class LocalLunaJudge:
    """Fast local replica of utils.TableJudge cached on disk."""
    def __init__(self, table: set, seen: dict):
        self.table = table
        self.seen = seen
        self.model = "luna-table-" + hashlib.sha1(str(sorted(self.table)).encode()).hexdigest()[:8]

    def names(self, token: str, option: str) -> bool:
        tk, opt = scoring._norm(token), scoring._norm(option)
        return tk == opt or (tk, opt) in self.table

    def line_vote(self, tokens: list[str], options: list[str]) -> tuple[str | None, float]:
        """Return (highest-ranked named option or None, fraction of tokens unknown to seen)."""
        unknown = 0
        total = 0
        vote = None
        for x in tokens:
            nx = scoring._norm(x.replace("\n", "\\n"))
            total += 1
            if not all(nx in self.seen.get(scoring._norm(o), ()) for o in options):
                unknown += 1
            if vote is None:
                for o in options:
                    if self.names(x, o):
                        vote = o
                        break
        return vote, (unknown / total if total else 0.0)

    def score_readouts(self, questions: list[dict], line_tokens_by_q: list[list[list[str]]]) -> dict:
        """Score a lineup: line_tokens_by_q[q_idx] = list of lines, each a list of 10 token strings."""
        passes = []
        gold_votes = []
        wrong_votes = []
        unk_rates = []
        for q, q_lines in zip(questions, line_tokens_by_q):
            opts = q["options"]
            gold = q["intermediate"]
            counts = Counter()
            gv, wv = 0, 0
            for toks in q_lines:
                v, u = self.line_vote(toks, opts)
                unk_rates.append(u)
                if v is not None:
                    counts[v] += 1
                    if v == gold:
                        gv += 1
                    else:
                        wv += 1
            g_cnt = counts[gold]
            best_other = max((c for o, c in counts.items() if o != gold), default=0)
            passes.append(int(g_cnt > best_other))
            gold_votes.append(gv / max(len(q_lines), 1))
            wrong_votes.append(wv / max(len(q_lines), 1))
        return {
            "pass_rate": float(np.mean(passes)),
            "passes": np.array(passes, dtype=np.int8),
            "gold_vote_rate": float(np.mean(gold_votes)),
            "wrong_vote_rate": float(np.mean(wrong_votes)),
            "unknown_rate": float(np.mean(unk_rates)) if unk_rates else 0.0,
        }


def get_judge(cache_path: str = f"{OUT_DIR}/luna_table.pkl") -> LocalLunaJudge:
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    # Try fast fallback to existing runs/e73/luna_pairs.pkl? Better build fresh from ALL runs/*/judge_calls.jsonl!
    t0 = time.time()
    print(f"{gray}Building fresh LocalLunaJudge from all runs/*/judge_calls.jsonl...{endc}", flush=True)
    table, seen = build_luna_table()
    j = LocalLunaJudge(table, seen)
    with open(cache_path, "wb") as f:
        pickle.dump(j, f)
    print(f"{green}Cached {j.model}: {len(j.table)} pairs in {time.time() - t0:.1f}s{endc}", flush=True)
    return j


def load_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 4000, seed: int = 42) -> tuple[float, float, float]:
    """Paired bootstrap mean(a - b) and 95% CI."""
    rng = np.random.default_rng(seed)
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def rms_norm(x: t.Tensor, eps: float = 1e-6) -> t.Tensor:
    xf = x.float()
    return xf * t.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)


def unembed_topk(h: t.Tensor, U: t.Tensor, G: t.Tensor, k: int = 10, batch: int = 2048) -> t.Tensor:
    """Apply Inkling2LoopRMSNorm(h) @ U.T and return top-k token ids [N, k]."""
    outs = []
    for i in range(0, len(h), batch):
        x = h[i : i + batch].cuda().bfloat16().float()
        xn = (G * (x * t.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6))).bfloat16()
        outs.append((xn @ U.T).topk(k).indices.int().cpu())
    return t.cat(outs, 0)
