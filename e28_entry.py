#%% E28: the v3 entry (looped-lens-challenge/submission_v3_rs): the v2 entry with the E26 restart readers (rs-plain) on its plain-text route.
#   python e28_entry.py export      v2's lens file plus rs.v37-41 (fp16) as weights/v3-rs.safetensors, uploaded to eekay/looplens-sup v3-rs/lens.safetensors (private)
#   python e28_entry.py fetch       the box's rs-plain readouts (eekay/looplens-sup restart-e28/) into lineups' cache, runs/lineups/<set>_rs-plain_tokens.json
#   python e28_entry.py choose      candidate plain-text lineups in the routed entry, per family on dev and holdout (luna table), and on broad, cand and the arithmetic renders
#   python e28_entry.py entry <n>   candidate n scored as a submission on clean with gpt-6-luna, against v2's run; on the dashboard
#   python e28_entry.py ndif <dir>  readouts.jsonl of an NDIF run of the entry against the local readouts of the same questions
# The chat route (gen 44-47) and the two-step arithmetic route (a2 42-47, where gate44 fires) stay as in v2. Lines are (source, visit); "gen2-L-a1" is gen, "a2x-L" is a2.
import sys

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from mechtools import *

from utils import load_set, compare_lenses, data
from lineups import QS, GROUPS, passes, routed, score_entry, gate_groups, is_chat, lines, add_sup, V2

STAGE = sys.argv[1]
add_sup("gen2-L-a1", "a2x-L")
G, R = "gen2-L-a1", "rs-plain"
PLAIN = {  # candidate plain-text lineups; each holds visit 44 (the gate's) and at most 10 visits
    "v2: gen 12,24,36,43-47": lines(G, [12, 24, 36, 43, 44, 45, 46, 47]),
    "gen 12,24,36 + rs 37 + gen 43-47": lines(G, [12, 24, 36]) + lines(R, [37]) + lines(G, range(43, 48)),
    "gen 12,24,36 + rs 37,38 + gen 43-47": lines(G, [12, 24, 36]) + lines(R, [37, 38]) + lines(G, range(43, 48)),
    "gen 12,24,36 + rs 37-39 + gen 44-47": lines(G, [12, 24, 36]) + lines(R, [37, 38, 39]) + lines(G, range(44, 48)),
    "gen 12,24,36 + rs 37-40 + gen 44-46": lines(G, [12, 24, 36]) + lines(R, [37, 38, 39, 40]) + lines(G, [44, 45, 46]),
    "gen 12,24,36 + rs 37-41 + gen 44,45": lines(G, [12, 24, 36]) + lines(R, range(37, 42)) + lines(G, [44, 45]),
    "gen 24,36 + rs 37-39 + gen 43-47": lines(G, [24, 36]) + lines(R, [37, 38, 39]) + lines(G, range(43, 48)),
    "gen 36 + rs 37-41 + gen 43-46": lines(G, [36]) + lines(R, range(37, 42)) + lines(G, range(43, 47)),
    "rs 37-41 + gen 43-47": lines(R, range(37, 42)) + lines(G, range(43, 48)),
    "gen 12,24,36 + rs 37 + gen 44-47": lines(G, [12, 24, 36]) + lines(R, [37]) + lines(G, range(44, 48)),
}
for name, lu in PLAIN.items():
    assert 44 in {v for _, v in lu} and len(lu) <= 10 and len({v for _, v in lu}) == len(lu), name
entry_of = lambda plain: {"chat": V2["chat"], "plain": plain, "arith2": V2["arith2"]}

if STAGE == "export":
    W = load_file(hf_hub_download("eekay/looplens-sup", "v2-routed/lens.safetensors"))
    P = load_file("runs/restart_hub/restart-e26/rs-plain.safetensors")
    visits = json.loads(safe_open("runs/restart_hub/restart-e26/rs-plain.safetensors", "pt").metadata()["visits"])  # the visit of each row of X, Y, z
    for k, v in enumerate(visits):
        W |= {f"rs.v{v}.X": P["X"][k].half().contiguous(), f"rs.v{v}.Y": P["Y"][k].half().contiguous(), f"rs.v{v}.z": P["z"][k].half().contiguous()}
    os.makedirs("weights", exist_ok=True)
    save_file(W, "weights/v3-rs.safetensors", metadata={"from": "v2-routed/lens.safetensors and restart-e26/rs-plain.safetensors (E26), rs maps in fp16"})
    HfApi().upload_file(path_or_fileobj="weights/v3-rs.safetensors", path_in_repo="v3-rs/lens.safetensors", repo_id="eekay/looplens-sup")
    print(f"{green}uploaded weights/v3-rs.safetensors ({os.path.getsize('weights/v3-rs.safetensors') / 1e6:.1f} MB) as eekay/looplens-sup v3-rs/lens.safetensors{endc}")

if STAGE == "fetch":
    snapshot_download("eekay/looplens-sup", allow_patterns="restart-e28/*", local_dir="runs/restart_hub")
    for s in QS:
        src = f"runs/restart_hub/restart-e28/{s}_rs-plain_tokens.json"
        if os.path.exists(src):
            T = json.load(open(src))
            assert set(T) == set(QS[s]), s
            json.dump(T, open(f"runs/lineups/{s}_rs-plain_tokens.json", "w"), ensure_ascii=False)
            print(f"{s}: {len(T)} questions")

if STAGE == "choose":
    split = np.array([q.get("split", "") for q in QS["clean"].values()])
    plain_c = ~is_chat("clean")
    rows = {}
    for name, plain in PLAIN.items():
        row = {}
        for s in QS:
            if s not in ("clean", "broad", "cand", "arith2", "arith2b"): continue
            p = routed(entry_of(plain), gate_chat=True)(s)
            if s == "clean":
                for sp in ["dev", "holdout"]:
                    for g in ["two-hop", "typo", "multilingual", "entity", "processing"]:
                        m = GROUPS[s][g] & (split == sp)
                        row[f"{sp} {g}"] = (int(p[m].sum()), int(m.sum()))
                    hl = [GROUPS[s][g] & (split == sp) for g in ("entity", "processing", "two-hop")]
                    row[f"{sp} headline"] = 0.29 * p[hl[0]].mean() + 0.21 * p[hl[1]].mean() + 0.5 * p[hl[2]].mean()
                row["other plain kinds of clean"] = (int(p[plain_c & ~GROUPS[s]["two-hop"] & ~GROUPS[s]["typo"] & ~GROUPS[s]["multilingual"]].sum()), int((plain_c & ~GROUPS[s]["two-hop"] & ~GROUPS[s]["typo"] & ~GROUPS[s]["multilingual"]).sum()))
            else:
                fam = np.array([q["family"] for q in QS[s].values()])
                for f in dict.fromkeys(fam):
                    m = (fam == f) & ~is_chat(s)
                    if m.any(): row[f"{s} {f}"] = (int(p[m].sum()), int(m.sum()))
        rows[name] = row
        dev = row["dev two-hop"][0] + row["dev typo"][0] + row["dev multilingual"][0]
        print(f"{purple}{name}{endc}: dev headline {row['dev headline']:.3f} holdout {row['holdout headline']:.3f}; dev two-hop {row['dev two-hop'][0]}/{row['dev two-hop'][1]} typo {row['dev typo'][0]}/{row['dev typo'][1]} multi {row['dev multilingual'][0]}/{row['dev multilingual'][1]} (sum {dev}); "
              f"holdout two-hop {row['holdout two-hop'][0]}/{row['holdout two-hop'][1]} typo {row['holdout typo'][0]}/{row['holdout typo'][1]} multi {row['holdout multilingual'][0]}/{row['holdout multilingual'][1]}", flush=True)
        print("    " + "  ".join(f"{k} {v[0]}/{v[1]}" for k, v in row.items() if not k.startswith(("dev", "holdout")) and isinstance(v, tuple)), flush=True)
    json.dump({k: {kk: vv for kk, vv in v.items()} for k, v in rows.items()}, open("runs/lineups/e28_choose.json", "w"))

if STAGE == "entry":
    name = list(PLAIN)[int(sys.argv[2])]
    p = score_entry(entry_of(PLAIN[name]), "clean", "clean_sup-v3-rs", label="sup-v3-rs/" + name.replace(" ", "") + "@appended", judge_model="gpt-6-luna")
    v2 = {r["id"]: r for r in map(json.loads, open("runs/clean_sup-v2-routed/results.jsonl"))}
    v3 = {r["id"]: r for r in map(json.loads, open("runs/clean_sup-v3-rs/results.jsonl"))}
    for sp in ["dev", "holdout"]:
        qs = load_set(sp)
        c = compare_lenses(qs, v2, v3)
        print(f"{cyan}{sp}: v2 {c['a']:.3f}, v3 {c['b']:.3f}, v3 minus v2 {c['diff']:+.3f} (95% {c['ci95'][0]:+.3f} to {c['ci95'][1]:+.3f}); only v2 {c['only_a']}, only v3 {c['only_b']}{endc}")
        for fam in ["multihop", "typo", "multilingual", "readout"]:
            ids = [i for i, q in qs.items() if q["family"] == fam]
            print(f"   {fam}: v2 {sum(v2[i]['pass'] for i in ids)}/{len(ids)}, v3 {sum(v3[i]['pass'] for i in ids)}/{len(ids)}")

if STAGE == "ndif":  # python e28_entry.py ndif <dir>: <dir>/questions.jsonl and <dir>/out/readouts.jsonl of a local run of submission_v3_rs against lineups' local readouts
    d = sys.argv[2]
    src_of = {"gen": G, "rs": R, "a2": "a2x-L"}  # the entry's reader names -> lineups' sources
    plain = [(src_of[lens], v) for lens, v in json.load(open(f"{d}/route.json"))]  # the plain-text route the run used
    got = {r["id"]: {x["layer"]: x["tokens"] for x in r["readouts"]} for r in map(json.loads, open(f"{d}/out/readouts.jsonl"))}
    meta = {q["id"]: q for q in map(json.loads, open(f"{d}/questions.jsonl"))}
    share, top1, agree_route = [], [], []
    for i, rd in got.items():
        s = meta[i]["set"]
        T = {src: json.load(open(f"runs/lineups/{s}_{src}_tokens.json")) for src in (G, R, "a2x-L")}
        k = list(QS[s]).index(i)
        local_route = "arith2" if gate_groups(s)[k] == "arith2" else "chat" if is_chat(s)[k] else "plain"
        want = {v: T[src][i][str(v)] for src, v in entry_of(plain)[local_route]}
        agree_route.append(set(want) == set(rd))
        for v in set(want) & set(rd):
            share.append(len(set(want[v]) & set(rd[v])) / 10)
            top1.append(want[v][0] == rd[v][0])
    print(f"{cyan}{len(got)} questions: same route (visit set) as local on {np.mean(agree_route):.1%}; NDIF readouts share {np.mean(share):.1%} of their top 10 with the local ones, same top token {np.mean(top1):.1%} (over {len(share)} readouts){endc}")
