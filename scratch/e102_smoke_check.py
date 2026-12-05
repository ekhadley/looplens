#%% E102: an entry's NDIF smoke readouts against the box readouts of its readers (runs/e96/box/*/e96s_e84_<reader>_c0_tokens.json) and, for the sum route, v11m's stored NDIF readouts.
#   python scratch/e102_smoke_check.py <smoke run> <rsp reader> <rsg reader> <rsn reader>
import glob, json, sys
RUN, R = sys.argv[1], dict(zip((26, 29, 37, 38, 39, 40), [sys.argv[2]] * 2 + [sys.argv[3]] * 2 + [sys.argv[4]] * 2))
box = {}
for v, rd in R.items():
    f = glob.glob(f"runs/e96/box/*/e96s_e84_{rd}_c0_tokens.json"); assert len(f) == 1, (rd, f)
    box[v] = json.load(open(f[0]))
stored = {x["id"]: {r["layer"]: r["tokens"] for r in x["readouts"]} for run in ("e84_v11m", "e84p_v11m", "e87_abc_v11m") for x in map(json.loads, open(f"runs/{run}/out/readouts.jsonl"))}
for x in map(json.loads, open(f"runs/{RUN}/out/readouts.jsonl")):
    got = {r["layer"]: r["tokens"] for r in x["readouts"]}
    print(f"{x['id']}: lines {sorted(got)}")
    for v, toks in sorted(got.items()):
        ref, src = (box[v][x["id"]][str(v)], "box") if v in box and x["id"] in box[v] else (stored[x["id"]].get(v), "v11m stored")
        print(f"  {v:2d} top-10 overlap with {src} {len(set(toks) & set(ref))}/10, top-1 {toks[0]!r} vs {ref[0]!r}")
