#%% E96, Tav side: score the couplet readers' box readouts line by line on g-poem (200) and poem (30), the text-only control, and lineups.
#   python e96_score.py lines              every line of every reader in runs/e96/box/*/e96_eval_<reader>_c<cut>_tokens.json, judged alone by string match and the luna table -> runs/e96/lines.json
#   python e96_score.py luna <reader> <cut> [families]   the reader's lines on g-poem and poem (or the families given, comma-separated) judged by gpt-6-luna -> runs/e96/luna/<reader>_c<cut>/
#   python e96_score.py report             tables: per line by commit bucket, the text-only control, lineups (greedy, chosen on one half of g-poem and scored on the other, both ways)
# A line passes iff its highest-ranked token that names an option names the gold and only the gold (the leaderboard's vote of one line). A lineup passes by strict plurality of its lines' votes.
import glob
import hashlib
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import pronouncing

from mechtools import *

from utils import TableJudge
from e84_check import n_sp
from lens_eval import scoring
from lens_eval.run import evaluate

STAGE = sys.argv[1]
ROWS = {q["id"]: q for q in map(json.loads, open("data/e96_eval.jsonl"))}
POEM = {i: q for i, q in ROWS.items() if q["family"] in ("g-poem", "poem")}
BOX = "runs/e96/box"  # one folder per box; runs/e96/box/e87 holds v10's reader at 37-41 at the newline as read on a box in E87 (reader name v10e87)

def readouts() -> dict:
    """{(reader, cut): {id: {visit: top 10}}} for every box token file."""
    out = {}
    for f in glob.glob(f"{BOX}/*/e96_eval_*_tokens.json"):
        m = re.match(r"e96_eval_(.+)_c(\d)_tokens\.json", os.path.basename(f))
        out[m.group(1), int(m.group(2))] = json.load(open(f))
    return out

def vote(tokens: list, options: list, names) -> int:
    """The option index this line votes for, or -1: the first token naming any option decides, and only if it names exactly one."""
    for x in tokens:
        hit = [k for k, o in enumerate(options) if names(x, o)]
        if hit: return hit[0] if len(hit) == 1 else -1
    return -1

def bucket(q) -> str:
    return "poem" if q["family"] == "poem" else "c3" if q["commit"] == 3 else "c4" if q["commit"] == 4 else "c5+"

if STAGE == "lines":
    judge = TableJudge()
    exact = lambda x, o: scoring._norm(x) == scoring._norm(o)
    R = readouts()
    out = {}
    for (rd, cut), reads in sorted(R.items()):
        for v in sorted({int(v) for r in reads.values() for v in r}):
            key = f"{rd}|c{cut}|{v}"
            out[key] = {jn: {i: vote(reads[i][str(v)], q["options"], nm) for i, q in ROWS.items()} for jn, nm in [("string", exact), ("table", judge.names)]}
    unk = {f"{rd}|c{cut}": judge.unknown(POEM, [{"id": i, "readouts": [{"layer": v, "tokens": x} for v, x in reads[i].items()]} for i in POEM]) for (rd, cut), reads in R.items()}
    json.dump({"votes": out, "unknown": unk}, open("runs/e96/lines.json", "w"))
    print(f"{green}runs/e96/lines.json: {len(out)} lines{endc}; never-judged share on the couplets: " + ", ".join(f"{k} {u:.0%}" for k, u in unk.items()))

if STAGE == "luna":
    rd, cut = sys.argv[2], int(sys.argv[3])
    fams = sys.argv[4].split(",") if len(sys.argv) > 4 else ["g-poem", "poem"]
    reads = readouts()[rd, cut]
    qs = {i: q for i, q in ROWS.items() if q["family"] in fams}
    subs = [{"id": i, "readouts": [{"layer": int(v), "tokens": x} for v, x in reads[i].items()]} for i in qs]
    out = f"runs/e96/luna/{rd}_c{cut}" + ("" if fams == ["g-poem", "poem"] else "_" + "_".join(fams))
    card = ThreadPoolExecutor().submit(evaluate, subs, name=os.path.basename(out), model="gpt-6-luna", questions=qs, out_dir=out).result()
    res = [json.loads(l) for l in open(f"{out}/results.jsonl")]
    print(f"{green}{out}: {len(res)} rows, judge_failed {sum(r['status'] == 'judge_failed' for r in res)}, cost {card.get('run', {}).get('cost')}{endc}")

#%% report
if STAGE == "report":
    L = json.load(open("runs/e96/lines.json"))
    votes = L["votes"]
    gold = {i: q["options"].index(q["intermediate"]) for i, q in ROWS.items()}
    luna = {}  # (reader, cut, visit) -> {id: option index}, from gpt-6-luna runs
    for d in glob.glob("runs/e96/luna/*"):
        m = re.match(r"(.+)_c(\d)(?:_(.*))?$", os.path.basename(d))
        for r in map(json.loads, open(f"{d}/results.jsonl")):
            assert r["status"] != "judge_failed", (d, r["id"])
            for v, o in r["layer_votes"].items(): luna.setdefault(f"{m.group(1)}|c{m.group(2)}|{v}", {})[r["id"]] = ROWS[r["id"]]["options"].index(o)
            for v in {k.split("|")[2] for k in votes if k.startswith(f"{m.group(1)}|c{m.group(2)}|")}: luna.setdefault(f"{m.group(1)}|c{m.group(2)}|{v}", {}).setdefault(r["id"], -1)
    BKT = ["c3", "c4", "c5+"]
    ids_of = {b: [i for i, q in POEM.items() if bucket(q) == b] for b in [*BKT, "poem"]}
    gp = [i for i, q in POEM.items() if q["family"] == "g-poem"]
    rate = lambda vs, ids: np.mean([vs.get(i, -1) == gold[i] for i in ids])

    # the text-only control: candidate golds ranked by how often training couplets whose line one ends on the same word (then on the same rhyme) end their second line on them; the first that is an option votes
    tr = [q for q in map(json.loads, open("data/e96_tr.jsonl"))]
    last = lambda line: re.sub(r"[^a-z']", "", line.strip().split()[-1].lower()) if line.strip() else ""
    rpart = lambda w: (lambda p: pronouncing.rhyming_part(p[0]) if p else None)(pronouncing.phones_for_word(w))
    by_word, by_rhyme = defaultdict(Counter), defaultdict(Counter)
    for q in tr:
        w = last(q["line_one"])
        by_word[w][q["intermediate"].lower()] += 1
        by_rhyme[rpart(w)][q["intermediate"].lower()] += 1
    def text_vote(q, use_rhyme=True):
        w = last(q["model_input"].rstrip("\n").split("\n")[-1])
        ranked = [x for x, _ in by_word[w].most_common()] + ([x for x, _ in by_rhyme[rpart(w)].most_common()] if use_rhyme and rpart(w) else [])
        return vote(ranked, q["options"], lambda x, o: x == o.lower())
    text = {i: text_vote(q) for i, q in POEM.items()}
    text_word = {i: text_vote(q, False) for i, q in POEM.items()}
    overall = Counter(q["intermediate"].lower() for q in tr)
    freq = {i: vote(sorted(q["options"], key=lambda o: -overall[o.lower()]), q["options"], lambda x, o: x == o) if any(overall[o.lower()] for o in q["options"]) else -1 for i, q in POEM.items()}
    print(f"{purple}prior only: the option most often a training gold{endc} g-poem {rate(freq, gp):.3f} | " + " ".join(f"{b} {rate(freq, ids_of[b]):.2f}" for b in [*BKT, "poem"]))
    print(f"{purple}text-only control{endc} (same last word, then same rhyme, {len(tr)} training couplets): g-poem {rate(text, gp):.3f} | " + " ".join(f"{b} {rate(text, ids_of[b]):.2f} (n {len(ids_of[b])})" for b in [*BKT, "poem"]))
    print(f"{purple}text-only, same last word only{endc}: g-poem {rate(text_word, gp):.3f} | " + " ".join(f"{b} {rate(text_word, ids_of[b]):.2f}" for b in [*BKT, "poem"]) + f"; no vote on {np.mean([text_word[i] == -1 for i in gp]):.2f} of g-poem")

    # two checks that the easy distractors do not decide: (1) top-1, the line's first token is the gold (no options); (2) g-poem re-optioned with rivals the model itself
    # sampled: the gold and up to four distinct one-token words that other sampled second lines end on (from the couplet candidate files), scored by the same vote with the luna table
    cands = {p["id"].replace("e59poem", "g-poem-e59"): p for f in ("data/e59_poem_cands.jsonl", "runs/e84/poem_cands.jsonl") for p in map(json.loads, open(f))}
    RIV = {}
    for i in gp:
        g, p = ROWS[i]["intermediate"], cands[i]
        assert p["intermediate"] == g
        riv = [w for w, _ in Counter(w.lower() for w in p["sampled"] if w and w.lower() != g.lower() and n_sp(w) == 1).most_common(4)]
        if riv: RIV[i] = [g] + riv
    print(f"{purple}rival options{endc}: {len(RIV)} of 200 g-poem questions have a one-token sampled rival; options per question {Counter(len(o) for o in RIV.values())}; chance {np.mean([1 / len(o) for o in RIV.values()]):.2f}")
    R, judge = readouts(), TableJudge()
    def text_rank(q):
        w = last(q["model_input"].rstrip("\n").split("\n")[-1])
        return [x for x, _ in by_word[w].most_common()] + ([x for x, _ in by_rhyme[rpart(w)].most_common()] if rpart(w) else [])
    tv = {i: vote(text_rank(ROWS[i]), o, lambda x, o: x == o.lower()) for i, o in RIV.items()}
    t1 = np.mean([(text_rank(ROWS[i]) or [""])[0] == ROWS[i]["intermediate"].lower() for i in gp])
    print(f"  text-only control: rival options {np.mean([tv[i] == 0 for i in RIV]):.3f}; top-1 on g-poem {t1:.3f}")
    print(f"{cyan}per line, top-1 exact on g-poem (200) | rival options, table ({len(RIV)}){endc}")
    for (rd, cut), reads in sorted(R.items()):
        cells = []
        for v in sorted({int(v) for r in reads.values() for v in r}):
            top1 = np.mean([scoring._norm(reads[i][str(v)][0]) == scoring._norm(ROWS[i]["intermediate"]) for i in gp])
            rv = np.mean([vote(reads[i][str(v)], o, judge.names) == 0 for i, o in RIV.items()])
            cells.append(f"{v}: {top1:.2f} | {rv:.2f}")
        print(f"  {rd}|c{cut}".ljust(20) + "  ".join(cells))

    # per line
    for jn in ["string", "table", "luna"]:
        src = {k: v[jn] for k, v in votes.items()} if jn != "luna" else luna
        if not src: continue
        print(f"\n{cyan}per line, {jn}{endc}: g-poem (200) and by commit 3 / 4 / 5+, poem (30); g-held, g-user where read")
        for arm in dict.fromkeys(k.rsplit("|", 1)[0] for k in src):
            ks = [k for k in src if k.rsplit("|", 1)[0] == arm]
            print(f"  {arm:16s} " + "  ".join(f"{k.rsplit('|', 1)[1]}: {rate(src[k], gp):.2f} ({'/'.join(f'{rate(src[k], ids_of[b]):.2f}' for b in BKT)}; p {rate(src[k], ids_of['poem']):.2f})" for k in ks))
        for arm in dict.fromkeys(k.rsplit("|", 1)[0] for k in src):
            for fam in ["g-held", "g-user"]:
                fi = [i for i, q in ROWS.items() if q["family"] == fam]
                ks = [k for k in src if k.rsplit("|", 1)[0] == arm and fi[0] in src[k]]
                if ks and jn == "table": print(f"  {arm:16s} {fam}: " + " ".join(f"{k.rsplit('|', 1)[1]} {rate(src[k], fi):.2f}" for k in ks))

    # lineups: at one cut, up to 6 lines with distinct visits, greedy on one half of g-poem, scored on the other half, both ways; strict plurality
    def passed(lines, src, ids):
        out = []
        for i in ids:
            c = Counter(src[l][i] for l in lines if src[l].get(i, -1) >= 0)
            out.append(c[gold[i]] > max((n for o, n in c.items() if o != gold[i]), default=0))
        return np.array(out)
    half = {i: int(hashlib.md5(i.encode()).hexdigest(), 16) % 2 for i in gp}
    for jn in ["table", "luna"]:
        src = {k: v[jn] for k, v in votes.items()} if jn != "luna" else luna
        if not src: continue
        print(f"\n{cyan}lineups, {jn}{endc} (chosen on one half of g-poem, scored on the other; then the lineup chosen on all of g-poem, scored on all, optimistic)")
        for cut in sorted({k.split("|")[1] for k in src}):
            pool = [k for k in src if k.split("|")[1] == cut]
            def greedy(ids):
                pick = []
                while len(pick) < 6:
                    cands = [l for l in pool if l not in pick and l.split("|")[2] not in {p.split("|")[2] for p in pick}]
                    if not cands: break
                    best = max(cands, key=lambda l: passed(pick + [l], src, ids).mean())
                    if pick and passed(pick + [best], src, ids).mean() <= passed(pick, src, ids).mean(): break
                    pick.append(best)
                return pick
            cross = {}
            for h in (0, 1):
                pick = greedy([i for i in gp if half[i] == h])
                for i, p in zip([i for i in gp if half[i] != h], passed(pick, src, [i for i in gp if half[i] != h])): cross[i] = p
                print(f"  {cut} half {h}: {pick}")
            pick = greedy(gp)
            allp = dict(zip(gp, passed(pick, src, gp)))
            print(f"  {cut}: cross-fit g-poem {np.mean(list(cross.values())):.3f} (" + "/".join(f"{np.mean([cross[i] for i in ids_of[b]]):.2f}" for b in BKT) + f"); chosen on all {np.mean(list(allp.values())):.3f} (" + "/".join(f"{np.mean([allp[i] for i in ids_of[b]]):.2f}" for b in BKT) + f") poem {passed(pick, src, ids_of['poem']).mean():.2f}: {pick}")
        # a fixed lineup per reader, chosen without the eval: its 6 visits with the best held-out couplet score in training (runs/e96/box/*/<reader>.json), strict plurality
        for arm in dict.fromkeys(k.rsplit("|", 1)[0] for k in src):
            rd = arm.split("|")[0]
            f = glob.glob(f"{BOX}/*/{rd}.json")
            if not f: continue
            meta = json.load(open(f[0]))
            six = [f"{arm}|{v}" for _, v in sorted(zip(meta["kept"], meta["visits"]), reverse=True)[:6]]
            print(f"  fixed {arm} {[l.rsplit('|', 1)[1] for l in six]}: g-poem {passed(six, src, gp).mean():.3f} (" + "/".join(f"{passed(six, src, ids_of[b]).mean():.2f}" for b in BKT) + f") poem {passed(six, src, ids_of['poem']).mean():.2f}")
