#%% E73: does a label-free typo line help the entry without restart lines (submission_v8_plain)? Its plain route's lines and J-lens lines at states 6, 9 and 12, offline from the per-token NDIF states, gpt-6-luna.
#   python e73_fallback.py tokens          top 10 of every line at both read positions -> runs/e73/fb_tokens.json (CPU)
#   python e73_fallback.py luna ws|last [raw|draw2]    one gpt-6-luna call per question and lens -> runs/e73/fb/<position>_<lens>/ (answer-in-options form), fb_raw/ (the questions' own options, for the questions that form changes), fb_draw2/ (a second draw of the own-options form on the typo families)
#   python e73_fallback.py table           per-line gold shares, lineups as submissions, the figure -> runs/e73/fb_table.json, figures/e73_fallback.html
# Positions: `ws` is submission_v8_plain's own (its read_ids: the last token, or the token where the last word starts when the prompt ends inside a word), `last` the last token (submission_v6_plain's).
# Lenses: `gen` the entry's plain route (its trained lens at visits 12, 24, 36, 43-47); `j36` the detached 3-pass J-lens's matrix of source 36 and `f36` jlens-final-fw160's, each read at the states entering visits 6, 9 and 12.
# Questions: the plain-text families the route reads, clean's typo, two-hop and other-language questions and cand's typoh, mlt and mlh. Two option forms: the questions' own options (`raw`, what entries are scored with), and the answer-in-options form (`ans`, e61_opts.with_answer),
# which changes two-hop and every other-language family: in mlt, mlh and c-multi the swapped-in final answer is the gold's word in the prompt's language.
import ast
import sys
from concurrent.futures import ThreadPoolExecutor

import plotly.graph_objects as go
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoTokenizer

from mechtools import *

sys.path.append("looped-lens-challenge/final-evals")
from lens_eval import data
from lens_eval.run import evaluate
from e61_opts import with_answer
from e73_more import J, FAM, OUT

FAMS = {"c-typo": "typo", "typoh": "typo, held out", "mlt": "typo, other languages", "c-hop": "two-hop", "c-hop-own": "two-hop, fresh", "c-multi": "other languages", "mlh": "two-hop, other languages"}
GEN, EARLY, TYPO = (12, 24, 36, 43, 44, 45, 46, 47), (6, 9, 12), ("c-typo", "typoh", "mlt")
LINEUPS = {  # name -> [(lens, visits)], fixed before any judge call; at most 10 lines, one per visit. `J` is j36 or f36.
    "the entry's lines (gen 12, 24, 36, 43-47)": [("gen", GEN)],
    "plus J at 6, 9": [("gen", GEN), ("J", (6, 9))],
    "J at 6, 9, 12 in place of gen 12": [("gen", GEN[1:]), ("J", EARLY)],
    "J at 6, 9, 12 with gen 43-47": [("gen", GEN[3:]), ("J", EARLY)],
}
tokenizer = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
QS = {i: with_answer(q) or q for s in ("clean", "cand") for i, q in data.read_questions(f"data/{s}.jsonl").items() if (FAM.get(i) or ("c-hop-own" if s == "clean" else None)) in FAMS}
fam = lambda i: FAM.get(i) or "c-hop-own"

if sys.argv[1] == "tokens":
    REPLY, TEXT, END, USER = (tokenizer.convert_tokens_to_ids(x) for x in ("<|message_model|>", "<|content_text|>", "<|end_message|>", "<|message_user|>"))
    OPENERS, NOTURN_APPEND = set(tokenizer.convert_tokens_to_ids(["<|message_system|>", "<|message_user|>", "<|message_model|>", "<|message_tool|>"])), True
    exec(ast.unparse(next(n for n in ast.parse(open("looped-lens-challenge/submission_v8_plain/main.py").read()).body if isinstance(n, ast.FunctionDef) and n.name == "read_ids")))  # the entry's own read_ids
    W, L = load_file("weights/unembed.safetensors"), load_file(hf_hub_download("eekay/looplens-sup", "v5-g2/lens.safetensors"))
    U, g = W["model.llm.unembed.weight"][:200058].float(), W["model.llm.norm.weight"].float()
    with safe_open(hf_hub_download("eekay/looplens-jlens", "jlens-final-fw160/jlens.safetensors"), "pt") as f: M = {"j36": J("nxgorh-p3-fw0-32", [0, 1], 36), "f36": f.get_slice("J_mean")[36].float()}
    norm = lambda x: (g * (x * t.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6))).bfloat16().float()  # llm.norm on a bf16 state
    def top(z): return [tokenizer.batch_decode(row[:, None]) for k in range(0, len(z), 256) for row in (z[k:k + 256].bfloat16().float() @ U.T).topk(10).indices]
    pos, H = {}, {"ws": [], "last": []}
    for i, q in QS.items():
        ids = tokenizer(q["model_input"], add_special_tokens=False)["input_ids"]
        run, chat = read_ids(ids)
        a = t.load(f"acts/{'cand' if i in FAM and FAM[i] in ('typoh', 'mlt', 'mlh') else 'local'}/{i}.pt", mmap=True)
        assert not chat and a.shape[1] == len(ids), (i, chat, a.shape, len(ids))
        pos[i] = (len(run) - 1, len(ids) - 1)
        H["ws"].append(a[:, len(run) - 1]); H["last"].append(a[:, -1])
    out = {"pos": pos, "tokens": {}}
    with t.inference_mode():
        for p in H:
            h = t.stack(H[p])  # [n, 48, d] bf16
            lines = {"gen": {}, "j36": {}, "f36": {}}
            for v in GEN:
                x = h[:, v].float()
                w = {k: L[f"gen.v{v}.{k}"].float() for k in ("A", "B", "b", "alpha")}
                lines["gen"][v] = top(w["alpha"] * norm(x) + (x * x.pow(2).mean(-1, keepdim=True).rsqrt()) @ w["A"].T @ w["B"].T + w["b"])  # lenses.sup_lens
            for name, m in M.items():
                for v in EARLY: lines[name][v] = top(norm((h[:, v].float() @ m.T).bfloat16().float()))
            out["tokens"][p] = {name: {i: {v: rows[k] for v, rows in vs.items()} for k, i in enumerate(QS)} for name, vs in lines.items()}
    json.dump(out, open(f"{OUT}/fb_tokens.json", "w"), ensure_ascii=False)
    print({f: (sum(fam(i) == f for i in QS), sum(fam(i) == f and a != b for i, (a, b) in pos.items())) for f in FAMS}, "(questions, of which the two positions differ)")

if sys.argv[1] == "luna":  # luna <ws|last> [raw|draw2]
    D, p, tag = json.load(open(f"{OUT}/fb_tokens.json")), sys.argv[2], (sys.argv[3:] or ["ans"])[0]
    raw = {i: q for s in ("clean", "cand") for i, q in data.read_questions(f"data/{s}.jsonl").items() if i in QS}
    ids = {"ans": list(QS), "raw": [i for i in QS if "swapped_out" in QS[i]], "draw2": [i for i in QS if fam(i) in TYPO]}[tag]  # raw: only the questions whose options the answer-in-options form changes
    ids = [i for i in ids if p == "ws" or D["pos"][i][0] != D["pos"][i][1]]  # at `last`, only the questions whose position differs
    for lens in ("gen", "j36", "f36") if tag == "ans" else ("gen", "j36"):
        subs = [{"id": i, "readouts": [{"layer": int(v), "tokens": x} for v, x in D["tokens"][p][lens][i].items()]} for i in ids]
        card = ThreadPoolExecutor().submit(evaluate, subs, name=f"e73_fb_{tag}_{p}_{lens}", model="gpt-6-luna", questions={i: (QS if tag == "ans" else raw)[i] for i in ids}, out_dir=f"{OUT}/fb{'' if tag == 'ans' else '_' + tag}/{p}_{lens}").result()
        print(f"{tag} {p} {lens}: calls {card['run']['judge_calls_made']}", flush=True)

if sys.argv[1] == "table":
    V = {cond: {f"{p}_{lens}": {r["id"]: r["layer_votes"] for r in map(json.loads, open(path))} for p in ("ws", "last") for lens in ("gen", "j36", "f36") if os.path.exists(path := f"{OUT}/fb{tag}/{p}_{lens}/results.jsonl")} for cond, tag in (("ans", ""), ("raw", "_raw"), ("draw2", "_draw2"))}
    def votes(cond, p, lens, i):
        """One question's line votes. Where the two positions coincide the `ws` call is the `last` one; under `raw`, a question whose options the answer-in-options form leaves alone comes from the first run."""
        return next(V[c][f"{q}_{lens}"][i] for c in ((cond, "ans") if cond == "raw" else (cond,)) for q in (p, "ws") if i in V[c].get(f"{q}_{lens}", {}))
    gold = lambda i: QS[i]["intermediate"]
    base = list(LINEUPS)[0]
    def passed(cond, p, name, jl, i):
        count = Counter(x for lens, visits in LINEUPS[name] for v in visits if (x := votes(cond, p, jl if lens == "J" else lens, i).get(str(v))))
        return count[gold(i)] > max([n for o, n in count.items() if o != gold(i)], default=0)
    ids = {f: [i for i in QS if fam(i) == f] for f in FAMS}
    print("share of questions whose line votes for the gold, per family: raw options at ws / at last")
    for lens, visits in (("gen", GEN), ("j36", EARLY)):
        for v in visits: print(f"  {lens} {v:2d}  " + "  ".join(f"{f} {np.mean([votes('raw', 'ws', lens, i).get(str(v)) == gold(i) for i in ids[f]]):.2f}/{np.mean([votes('raw', 'last', lens, i).get(str(v)) == gold(i) for i in ids[f]]):.2f}" for f in FAMS))
    out = {"n": {f: len(x) for f, x in ids.items()}, "passes": {}, "paired": {}}
    for cond, fams, lenses in (("raw", FAMS, ("j36",)), ("draw2", TYPO, ("j36",)), ("ans", FAMS, ("j36", "f36"))):
        out["passes"][cond] = {f"{p} | {name.replace('J', jl)}": {f: sum(passed(cond, p, name, jl, i) for i in ids[f]) for f in fams} for p in ("ws", "last") for jl in lenses for name in LINEUPS if jl == "j36" or name != base}
        print(f"\n{cond:62s}" + "".join(f"{f + ' ' + str(len(ids[f])):>15s}" for f in fams))
        for name, row in out["passes"][cond].items(): print(f"{name:62s}" + "".join(f"{row[f]:>15d}" for f in fams))
    rng, groups = np.random.default_rng(0), {"typo families": TYPO, "the other families": tuple(f for f in FAMS if f not in TYPO)}
    for cond in ("raw", "ans"):  # against the entry as it is (its own lines at its own position): mean over the group's families of the difference in pass rate, 95% bootstrap over questions within each family
        for p, name in [(p, n) for p in ("ws", "last") for n in LINEUPS if (p, n) != ("ws", base)]:
            for gname, group in groups.items():
                d = [np.array([passed(cond, p, name, "j36", i) - passed(cond, "ws", base, "j36", i) for i in ids[f]], float) for f in group]
                lo, hi = np.percentile([np.mean([rng.choice(x, len(x)).mean() for x in d]) for _ in range(2000)], [2.5, 97.5])
                out["paired"][f"{cond} | {p} | {name.replace('J', 'j36')} | {gname}"] = [float(np.mean([x.mean() for x in d])), float(lo), float(hi)]
                print(f"{cond} | {p:4s} | {name.replace('J', 'j36'):42s} | {gname:18s} {np.mean([x.mean() for x in d]):+.3f} ({lo:+.3f} to {hi:+.3f})")
    json.dump(out, open(f"{OUT}/fb_table.json", "w"), indent=1)
    fig, colors = go.Figure(), ["#8a8a85", "#f2c14e", "#c58af9", "#5fd0b0"]
    for k, row in out["passes"]["raw"].items():
        p, name = k.split(" | ")
        fig.add_trace(go.Bar(x=[f"{label}<br>({out['n'][f]})" for f, label in FAMS.items()], y=[row[f] / out["n"][f] for f in FAMS], text=[str(row[f]) for f in FAMS], textposition="outside", name=f"{'word start' if p == 'ws' else 'last token'}: {name}",
                             marker=dict(color=colors[[n.replace("J", "j36") for n in LINEUPS].index(name)], line=dict(width=0), pattern_shape="" if p == "ws" else "/")))
    fig.update_layout(template="plotly_dark", paper_bgcolor="#151513", plot_bgcolor="#1c1c1a", font=dict(family="Inter, sans-serif", size=12, color="#d8d6cf"), height=720, width=1750, margin=dict(t=140), barmode="group", yaxis=dict(range=[0, 1.1], title="questions passed (share)"), legend=dict(orientation="h", y=-0.18),
        title=dict(text="E73: J-lens lines at states 6, 9, 12 (the matrix of source 36) in the plain route of the entry without restart lines<br><sup>Solid bars read at the entry's own position (the start of the last word when the prompt ends inside a word); hatched bars at the last token. The gray solid bar is the entry as it is.<br>Numbers are questions passed as a submission with the questions' own options, gpt-6-luna, one draw, computed offline from stored states.</sup>"))
    fig.write_html("figures/e73_fallback.html", include_plotlyjs="cdn")
