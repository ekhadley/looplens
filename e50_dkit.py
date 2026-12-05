#%% E50: a kit for naming hidden dataset D from leaderboard rows.
#   python e50_dkit.py table              the fingerprint table (candidate family x entry, pass rate with n) from every run's results.jsonl, into runs/e50/fingerprint.json
#                                          and figures/e50_fingerprint.html; then how well each set of entries tells the families apart
#   python e50_dkit.py rank [snapshot]    the newest data/leaderboard snapshot (or the one given): rows with a score on a dataset other than A, B and C, mapped to the
#                                          entries we have fingerprints for, and the families ranked by mean absolute error against those rows; run times against earlier rows
#   python e50_dkit.py judge <run>        gpt-6-luna on a harness run's readouts (harness.py judge reads only v5-style ROUTES, and stops on the v2 entries' format)
#   python e50_dkit.py pretend <A|B|C> [e1,e2,..]   the same ranking with one of the known datasets treated as the unknown one, on the newest snapshot, optionally with
#                                          only the given entries' rows (say v5,starter,v2_diag, as on the day D goes live)
import glob
import json
import math
import sys
from collections import defaultdict

import plotly.graph_objects as go

from mechtools import *

sys.path.append("looped-lens-challenge/final-evals")  # the leaderboard's own row checks, as harness.py
from lens_eval import data
from lens_eval.run import evaluate

SETS = {"cand": "data/cand.jsonl", "cand2": "data/cand2.jsonl", "shift": "data/shift.jsonl", "broad": "data/broad.jsonl", "clean": "data/clean.jsonl", "um": "data/um.jsonl", "arith2": "data/arith2.jsonl", "arith2h": "data/arith2h.jsonl"}
STANDIN = {"clean-ent": "B", "clean-proc": "B", "clean-Bmix": "B", "clean-hop": "C", "arith2-eq": "A", "arith2h-eq": "A"}  # local stand-ins of the known datasets: in the table and the pretend test, not D candidates
ENTITY_KINDS = ("athlete", "landmark", "musician")  # utils.ENTITY_KINDS (utils is not imported: it loads the model's module tree)

def fam_of(s: str, q: dict) -> str | None:
    """The fingerprint family of a question, or None if it is not used."""
    f = q["family"]
    if s == "clean":
        if f == "readout": return "clean-ent" if q["groups"]["kind"] in ENTITY_KINDS else "clean-proc"
        if f == "multihop": return "clean-hop" if q["source"] != "new" else None  # utils.stratum: workspace-bench and fresh two-hop only
        return {"multilingual": "clean-ml", "typo": "clean-typo"}[f]
    if s == "broad": return "broad-arith" if q["groups"]["kind"].startswith("arith") else "broad"
    if s == "cand2" and f == "conj": return None  # phrase golds that no token readout passes (E47)
    if s in ("arith2", "arith2h"): return f if f in ("arith2-eq", "arith2h-eq") else None  # the `{e} = ` render only
    return f

# entry -> [(set, run folder)]. starter is the E43 logit-last baseline where it exists (the starter's lens, visits and position, run on NDIF by the harness).
CALIB = ["ink-v1", "combo", "mohith-v0.1", "mohith-v0.2a", "mohith-v0.5", "pranav-v1", "pranav-cursor", "sqq-template"]
RUNS = {
    "v5": [("cand", "cand_v5-rsa2_ndif"), ("cand2", "cand2_v5"), ("broad", "broad_v5-rsa2_ndif"), ("shift", "shift_v5"), ("clean", "clean_sup-v5-rsa2"), ("arith2", "arith2_sup-v5-rsa2")],
    "v6_plain": [(s, f"e48_{n}") for s, n in [("cand", "cand"), ("cand2", "cand2"), ("broad", "broad"), ("shift", "shift"), ("arith2", "A"), ("clean", "B"), ("clean", "C")]],
    "v2": [("cand", "cand_sup-v2-routed_luna"), ("broad", "broad_sup-v2-routed_luna"), ("clean", "clean_sup-v2-routed_luna"), ("arith2", "arith2_sup-v2-routed_luna"), ("um", "um_v2")],
    "v2_diag": [(s, f"e50_{s}_v2_diag") for s in ("cand", "broad", "clean", "arith2")],  # + cand2 and shift composed below
    "v2_allsum": [(s, f"e50_{s}_v2_allsum") for s in ("cand", "broad", "clean", "arith2")] + [("cand2", "e50_allsum_cand2"), ("shift", "e50_allsum_shift")],
    "v3": [("clean", "clean_sup-v3-rs")],
    "starter": [(s, f"{s}_base_logit-last") for s in ("cand", "cand2", "broad", "shift")] + [("clean", "clean_starter"), ("um", "um_starter"), ("arith2", "arith2eq_starter"), ("arith2h", "arith2heq_starter")],
    **{f"base-{v}": [(s, f"{s}_base_{v}") for s in ("cand", "cand2", "broad", "shift")] + [("clean", f"e50_clean_base-{v}")] for v in ("logit-app", "jlens-last", "jlens-app")},
    **{e: [(s, f"{s}_{e}") for s in ("cand", "broad", "clean", "um")] + [("arith2", f"arith2eq_{e}"), ("arith2h", f"arith2heq_{e}"), ("cand2", f"e50_cand2_{e}_luna"), ("cand2", f"e50_cand2_{e}")] for e in CALIB},  # the first run that has a cell wins,
}
# Leaderboard rows of the entries with known A, B, C rows (data/leaderboard snapshots; ids are stable). base-* and v6_plain have none yet.
KNOWN = {"starter": "20261123T202406-5b072e69", "ink-v1": "20261124T190020-cfcb2e3b", "combo": "20261125T175203-0a4094a9", "mohith-v0.1": "20261124T170843-f6d841d2",
         "mohith-v0.2a": "20261124T191630-c3550753", "mohith-v0.5": "20261125T044745-75b5781e", "pranav-v1": "20261124T222044-577f0cee", "pranav-cursor": "20261123T235055-67960f80",
         "sqq-template": "20261124T084250-a9568588", "v2": "20261126T092702-e6101364", "v2_diag": "20261126T112920-8e21f90a", "v2_allsum": "20261126T133416-66fdeebf",
         "v3": "20261126T155050-20128bff", "v5": "20261126T175200-881b7c4d"}
MANUAL = {"20261127T181325-3c83b2a2": "v5", "20261128T001346-f8ed86b8": "v10"}  # row id -> entry, for a new row of ours (the id submit.py prints), e.g. {"20261127T...": "v2_diag"}
OLD = ("Dataset A", "Dataset B", "Dataset C")
HARD = ["poem", "assoc", "rba", "typoh", "mlt", "mlh", "mmh", "kcd", "kc", "dm", "wid", "mhmt", "brmt", "chain", "sh-aword", "sh-noturn", "sh-num", "um"]  # families where v5 passes under 0.9 or that need a wrong or planned gold: the "harder" kind D is said to be
N_D = 100  # questions assumed in D, for the noise model
SYS = 0.05  # assumed spread between a local family and the organizers' build of it (E23: our A reader 0.96 locally, 0.77 on A)

def questions():
    return {s: data.read_questions(p) for s, p in SETS.items()}

def results(run: str) -> dict:
    return {r["id"]: r["pass"] for r in map(json.loads, open(f"runs/{run}/results.jsonl"))}

def build():
    """{family: {entry: [passed, n, judge, source]}} and the per-family judge noise."""
    Q, cell = questions(), defaultdict(dict)
    def add(entry, s, res, judge, src):
        by = defaultdict(lambda: [0, 0])
        for i, p in res.items():
            f = fam_of(s, Q[s][i])
            if f: by[f][0] += bool(p); by[f][1] += 1
        for f, (p, n) in by.items():
            if f not in cell or entry not in cell[f]: cell[f][entry] = [p, n, judge, src]
    for entry, runs in RUNS.items():
        for s, run in runs:
            if not os.path.exists(f"runs/{run}/results.jsonl"):
                if not any(r2 != run and s2 == s and os.path.exists(f"runs/{r2}/results.jsonl") for s2, r2 in runs): print(f"{yellow}missing: {entry} on {s} (runs/{run}){endc}")
                continue
            judge = json.load(open(f"runs/{run}/score_card.json"))["run"]["judge_model"]
            add(entry, s, results(run), "luna" if judge == "gpt-6-luna" else "table", run)
    for s, v5run, allsum in [("cand2", "cand2_v5", "e50_allsum_cand2"), ("shift", "shift_v5", "e50_allsum_shift")]:  # v2_diag = allsum's readouts on plain text, v5's chat route on chat
        if not os.path.exists(f"runs/{allsum}/results.jsonl"):
            print(f"{yellow}missing: v2_diag on {s} (needs runs/{allsum}){endc}")
            continue
        v5, al = {r["id"]: r for r in map(json.loads, open(f"runs/{v5run}/table.jsonl"))}, results(allsum)
        chat = {i: Q[s][i]["model_input"].endswith("<|message_model|>") for i in al}
        add("v2_diag", s, {i: (v5[i]["pass"] if chat[i] else al[i]) for i in al if not chat[i] or v5[i]["route"] == "chat"}, "composed", f"{allsum} plain + {v5run} chat route")
    for e in set(cell["clean-ent"]) & set(cell["clean-proc"]):  # dataset B's mix (E12): entity and processing questions weighted 58/42
        (pe, ne), (pp, np_) = cell["clean-ent"][e][:2], cell["clean-proc"][e][:2]
        cell.setdefault("clean-Bmix", {})[e] = [round((0.58 * pe / ne + 0.42 * pp / np_) * (ne + np_)), ne + np_, cell["clean-ent"][e][2], "0.58 clean-ent + 0.42 clean-proc"]
    noise = {}  # judge noise: on plain text the E43 baselines' -last and -app readouts are the same, judged twice; the rate at which verdicts differ
    for s in ("cand", "cand2", "shift"):
        for lens in ("logit", "jlens"):
            a, b = results(f"{s}_base_{lens}-last"), results(f"{s}_base_{lens}-app")
            for i in a:
                if not Q[s][i]["model_input"].endswith("<|message_model|>") and fam_of(s, Q[s][i]):
                    noise.setdefault(fam_of(s, Q[s][i]), []).append(a[i] != b[i])
    return dict(cell), {f: sum(v) / len(v) for f, v in noise.items() if len(v) >= 20}

def sd(p: float, n: int, flip: float) -> float:
    """Standard error of a pass rate over n questions: binomial plus the judge's flips (each judging moves a verdict with chance flip / 2)."""
    return math.sqrt((p * (1 - p) + flip / 2) / n)

def distance(cell, flips, f, g, entries) -> tuple[float, int]:
    """How many noise units apart families f and g are over the entries both have: sqrt of the sum of squared differences over the summed variances,
    counting our estimate of each, a D row of N_D questions, and SYS. Returns (distance, entries used)."""
    tot, k = 0.0, 0
    for e in entries:
        if e in cell[f] and e in cell[g]:
            (pf, nf), (pg, ng) = (cell[f][e][0] / cell[f][e][1], cell[f][e][1]), (cell[g][e][0] / cell[g][e][1], cell[g][e][1])
            jf, jg = flips.get(f, 0.03), flips.get(g, 0.03)
            var = sd(pf, nf, jf) ** 2 + sd(pg, ng, jg) ** 2 + sd((pf + pg) / 2, N_D, (jf + jg) / 2) ** 2 + SYS ** 2
            tot += (pf - pg) ** 2 / var; k += 1
    return math.sqrt(tot), k

def load_lb(path: str):
    d = json.load(open(path))
    assert set(d) == {"phase", "phases", "rows"}, f"{path}: top-level keys {set(d)}"
    for r in d["rows"]:
        assert {"id", "team", "seconds", "breakdown", "metrics", "baseline", "submitted_at", "message"} <= set(r), f"row keys {set(r)}"
        for b in r["breakdown"]:
            assert set(b) == {"name", "metrics"} and "pass_rate" in b["metrics"], f"breakdown entry {b}"
    return d

def scores(r: dict) -> dict:
    return {b["name"]: b["metrics"]["pass_rate"] for b in r["breakdown"]}

def map_rows(rows: list) -> dict:
    """{row id: entry} for the rows we know: by id, by MANUAL, or a baseline row (the starter); then a new row whose team, layers message and A/B/C scores
    (within 0.05 each) match one known row of an entry."""
    by_id = {r["id"]: r for r in rows}
    out = {i: e for e, i in KNOWN.items() if i in by_id} | {i: e for i, e in MANUAL.items() if i in by_id}
    for r in rows:
        if r["id"] in out: continue
        if r["baseline"]: out[r["id"]] = "starter"; continue
        layers = r["message"].split("Layers read:")[-1]
        hits = [e for e, i in KNOWN.items() if i in by_id and by_id[i]["team"] == r["team"] and by_id[i]["message"].split("Layers read:")[-1] == layers
                and all(abs(scores(r).get(k, -1) - scores(by_id[i])[k]) <= 0.05 for k in OLD)]
        if len(hits) == 1: out[r["id"]] = hits[0]
    return out

def rank(cell, flips, observed: dict, label: str, exclude=()):
    """observed {entry: rate}. Prints families by mean absolute error over the entries they have cells for (families missing an observed entry are marked)."""
    rows = []
    for f, cols in cell.items():
        if f in exclude: continue
        used = [e for e in observed if e in cols]
        if not used: continue
        err = [cols[e][0] / cols[e][1] - observed[e] for e in used]
        chi = sum(x ** 2 / (sd(cols[e][0] / cols[e][1], cols[e][1], flips.get(f, 0.03)) ** 2 + sd(observed[e], N_D, flips.get(f, 0.03)) ** 2 + SYS ** 2) for x, e in zip(err, used))
        rows.append((sum(map(abs, err)) / len(err), f, len(used), chi / len(used), err))
    rows.sort()
    print(f"{purple}=== families ranked against {label}: {len(observed)} entries with a row: " + ", ".join(f"{e} {v:.3f}" for e, v in observed.items()) + endc)
    full = [r for r in rows if r[2] >= 0.75 * len(observed)]
    print(f"{'family':14s} {'MAE':>6s} {'k':>3s} {'chi2/k':>7s}  local - observed, per entry in the order above (families with cells for at least 3/4 of the entries)")
    for mae, f, k, chi, err in full[:12]:
        print(f"{f:14s} {mae:6.3f} {k:3d}{'*' if k < len(observed) else ' '} {chi:7.2f}  " + " ".join(f"{x:+.2f}" for x in err))
    print(f"{gray}fewer cells: " + ", ".join(f"{f} {mae:.3f} (k {k})" for mae, f, k, chi, err in rows if k < 0.75 * len(observed)) + endc)
    return full

#%% the fingerprint table, its figure, and which families each set of entries can tell apart
if __name__ == "__main__" and sys.argv[1] == "table":
    cell, flips = build()
    os.makedirs("runs/e50", exist_ok=True)
    json.dump({"cell": cell, "flips": flips}, open("runs/e50/fingerprint.json", "w"), indent=1)
    entries = [e for e in RUNS if any(e in c for c in cell.values())]
    fams = [f for s in SETS for f in dict.fromkeys(fam_of(s, q) for q in data.read_questions(SETS[s]).values()) if f and f in cell]
    print(f"{'family':12s} " + " ".join(f"{e[:9]:>9s}" for e in entries))
    for f in fams:
        print(f"{f:12s} " + " ".join(f"{cell[f][e][0]:>4d}/{cell[f][e][1]:<3d}{'t' if cell[f][e][2] == 'table' else 'c' if cell[f][e][2] == 'composed' else ' '}" if e in cell[f] else f"{'-':>9s}" for e in entries))
    print(f"{gray}t: luna table; c: composed (allsum plain rows + v5 chat-route rows); else gpt-6-luna. Judge flips per 100 identical readouts: " + ", ".join(f"{f} {100 * v:.0f}" for f, v in sorted(flips.items())) + endc)
    z = [[cell[f][e][0] / cell[f][e][1] if e in cell[f] else None for e in entries] for f in fams]
    text = [[f"{cell[f][e][0] / cell[f][e][1]:.2f}<br><span style='font-size:9px'>{cell[f][e][1]}{' t' if cell[f][e][2] == 'table' else ' c' if cell[f][e][2] == 'composed' else ''}</span>" if e in cell[f] else "" for e in entries] for f in fams]
    hover = [[f"{f} / {e}: {cell[f][e][0]}/{cell[f][e][1]} ({cell[f][e][2]}, {cell[f][e][3]})" if e in cell[f] else f"{f} / {e}: no cell" for e in entries] for f in fams]
    ylab = [f"{f} ({STANDIN[f]} stand-in)" if f in STANDIN else f for f in fams]
    fig = go.Figure(go.Heatmap(z=z, x=entries, y=ylab, text=text, texttemplate="%{text}", hovertext=hover, hoverinfo="text", zmin=0, zmax=1, xgap=2, ygap=2,
                               colorscale=[[0, "#10243d"], [0.5, "#2f6fb0"], [1, "#bfe0ff"]], colorbar=dict(title="pass rate")))
    fig.update_layout(template="plotly_dark", paper_bgcolor="#111", plot_bgcolor="#111", height=40 + 26 * len(fams), width=170 + 78 * len(entries), yaxis=dict(autorange="reversed"), xaxis=dict(side="top"),
                      title=dict(text="E50 fingerprints: pass rate of each entry (column) on each candidate family (row), gpt-6-luna unless marked. Small number: n; t = luna table; c = composed from two runs. Blank: no cell.", font=dict(size=12)),
                      margin=dict(t=110, l=10, r=10, b=10))
    fig.write_html("figures/e50_fingerprint.html")
    print(f"{green}figures/e50_fingerprint.html{endc}")
    cands = [f for f in fams if f not in STANDIN and f not in ("mlmh",)]  # mlmh: 2 questions
    pairs = [(f, g) for a, f in enumerate(cands) for g in cands[a + 1:]]
    plans = {"v5": ["v5"], "v5 + starter": ["v5", "starter"], "v5 + v2_diag": ["v5", "v2_diag"], "v5 + base-logit-app": ["v5", "base-logit-app"]}
    for p in ["v2_diag", "v2_allsum", "v6_plain", "base-logit-app", "base-jlens-app", "base-jlens-last"]:
        plans[f"v5 + starter + {p}"] = ["v5", "starter", p]
    plans |= {"v5 + starter + v2_diag + v2_allsum": ["v5", "starter", "v2_diag", "v2_allsum"], "v5 + starter + v2_allsum + base-logit-app": ["v5", "starter", "v2_allsum", "base-logit-app"],
              "v5 + starter + v2_diag + base-logit-app": ["v5", "starter", "v2_diag", "base-logit-app"], "v5 + starter + v2_allsum + base-jlens-app": ["v5", "starter", "v2_allsum", "base-jlens-app"],
              "all entries": entries, "public only (starter + 8 calibration)": ["starter", *CALIB]}
    hard_pairs = {(f, g) for f, g in pairs if f in HARD and g in HARD}
    sep = {}
    print(f"{purple}=== {len(cands)} candidate families, {len(pairs)} pairs; separated = distance >= 3 noise units (D of {N_D}, SYS {SYS}){endc}")
    for name, S in plans.items():
        d = {(f, g): distance(cell, flips, f, g, S)[0] for f, g in pairs}
        sep[name] = [list(k) for k, v in d.items() if v < 3]
        print(f"{name:56s} separated {sum(v >= 3 for v in d.values()):3d}, weak (2-3) {sum(2 <= v < 3 for v in d.values()):3d}, not {sum(v < 2 for v in d.values()):3d};"
              f"  among the {len(hard_pairs)} pairs of hard families: separated {sum(d[p] >= 3 for p in hard_pairs)}")
    json.dump(sep, open("runs/e50/unseparated.json", "w"), indent=1)
    for name in ["v5 + starter", "v5 + starter + base-logit-app", "v5 + starter + v2_diag + base-logit-app", "all entries"]:
        print(f"{cyan}hard pairs not separated by {name}:{endc} " + ", ".join(f"{f}~{g}" for f, g in sep[name] if (f, g) in hard_pairs))

    probes = ["v5", "starter", "v2_diag", "v2_allsum", "v6_plain", "v2", "base-logit-app", "base-jlens-app"]
    print(f"{purple}=== what each probe would score if D were a hard family (pass rate; '-' no cell){endc}")
    print(f"{'family':11s} {'chat?':>5s} " + " ".join(f"{p[:9]:>9s}" for p in probes))
    Q = questions()
    for f in HARD:
        chat = [q["model_input"].endswith("<|message_model|>") for s in SETS for q in Q[s].values() if fam_of(s, q) == f]
        print(f"{f:11s} {sum(chat) / len(chat):5.2f} " + " ".join(f"{cell[f][p][0] / cell[f][p][1]:9.2f}" if p in cell[f] else f"{'-':>9s}" for p in probes))

#%% rank the families against the newest snapshot's rows on a new dataset (or a known one, for the pretend test)
if __name__ == "__main__" and sys.argv[1] in ("rank", "pretend"):
    fp = json.load(open("runs/e50/fingerprint.json"))
    cell, flips = fp["cell"], fp["flips"]
    path = sys.argv[2] if sys.argv[1] == "rank" and len(sys.argv) > 2 else sorted(glob.glob("data/leaderboard/lb_2*_*.json"))[-1]
    lb = load_lb(path)
    rows, names = lb["rows"], {b["name"] for r in lb["rows"] for b in r["breakdown"]}
    print(f"{gray}{path}: {len(rows)} rows, phase {lb['phase']}, phases {lb['phases']}, datasets {sorted(names)}, metric keys {sorted({k for r in rows for k in r['metrics']})}{endc}")
    assert set(OLD) <= names, f"datasets A to C are not all there: {names}"
    targets = [f"Dataset {sys.argv[2]}"] if sys.argv[1] == "pretend" else sorted(names - set(OLD))
    if not targets: print(f"{yellow}no dataset other than A, B and C in {path}{endc}")
    known = map_rows(rows)
    by_id = {r["id"]: r for r in rows}
    for target in targets:
        have = [r for r in rows if target in scores(r)]
        if sys.argv[1] == "rank":  # a row submitted before D went live shows D as 0.0: D is observed on rows with D > 0, or submitted after the first such row
            live = min((r["submitted_at"] for r in have if scores(r)[target] > 0), default=None)
            have = [r for r in have if live and (scores(r)[target] > 0 or r["submitted_at"] >= live)]
            print(f"{cyan}{target}: {len(have)} rows with a score (first nonzero row submitted {live}); team-best scores: median "
                  f"{sorted(scores(r)[target] for r in have)[len(have) // 2] if have else float('nan'):.3f}, max {max((scores(r)[target] for r in have), default=float('nan')):.3f}{endc}")
        obs = {}
        for r in have:
            if r["id"] in known:
                e = known[r["id"]]
                obs[e] = scores(r)[target]  # the newest mapped row of an entry wins if there are two
                old = by_id.get(KNOWN.get(e))
                dt = f", {r['seconds'] - old['seconds']:+.0f} s against its three-dataset row ({old['seconds']:.0f} s; a chat dataset of 100 costs v5 about 80 s, plain or sum 110 to 150 s)" if sys.argv[1] == "rank" and old and old["id"] != r["id"] else ""
                print(f"  {r['team']:14s} {r['id']} -> {e:14s} {target} {scores(r)[target]:.3f}, A/B/C {'/'.join(f'{scores(r)[k]:.2f}' for k in OLD)}, {r['seconds']:.0f} s{dt}")
        unmapped = [r for r in have if r["id"] not in known]
        print(f"{gray}  {len(unmapped)} rows not mapped to an entry with a fingerprint (add their ids to MANUAL if they are ours){endc}")
        if sys.argv[1] == "pretend" and len(sys.argv) > 3: obs = {e: obs[e] for e in sys.argv[3].split(",")}  # only these entries, as on the day D goes live
        if obs: rank(cell, flips, obs, target)

#%% gpt-6-luna on a harness run of an entry whose ROUTES harness.py cannot parse (results.jsonl and score_card.json in runs/<run>/, as harness.py judge writes them)
if __name__ == "__main__" and sys.argv[1] == "judge":
    D = f"runs/{sys.argv[2]}"
    qs = data.read_questions(f"{D}/rows.jsonl")
    got = {r["id"]: r["readouts"] for r in map(json.loads, open(f"{D}/out/readouts.jsonl"))}
    assert set(got) == set(qs), f"{len(got)} readouts for {len(qs)} questions"
    card = evaluate([{"id": i, "readouts": got[i]} for i in qs], name=sys.argv[2], model="gpt-6-luna", questions=qs, out_dir=D)
    secs = os.path.getmtime(f"{D}/out/readouts.jsonl") - json.load(open(f"{D}/entry.json"))["started"]
    print(f"{cyan}{sys.argv[2]}: {len(qs)} questions in {secs / 60:.1f} min on NDIF; {card['run']['judge_calls_made']} new judge calls; " + ", ".join(f"{f} {v['passed']}/{v['n']}" for f, v in card["families"].items()) + endc)
