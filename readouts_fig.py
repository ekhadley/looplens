#%% figures/overnight_readouts.html: example readouts of v10 and the logit lens per family, with the tokens the judge (gpt-6-luna) cited for the gold and for distractors marked
import json, re, random, html
from collections import defaultdict

FAMS = [  # (set, family, what it is)
    ("cand", "typoh", "sentence that ends in a misspelled word, plain text (gold: the word that was meant)"),
    ("cand", "mlt", "sentence in another language that ends in a misspelled word, plain text (gold: the meaning of the word that was meant, in English)"),
    ("shift", "sh-noturn", "one-step question in a chat prompt that stops after the user's turn"),
    ("shift", "sh-aword", "two-step arithmetic word problem, plain text (gold: the first step)"),
    ("cand", "chain", "arithmetic step chain asked in chat (gold: an intermediate value)"),
    ("cand2", "poem", "poem continuation (gold: the planned rhyme word)"),
    ("shift", "sh-num", "two-hop sentence whose first fact is a number, plain text (gold: that number)"),
    ("cand", "assoc", "scene that never names what it is about, summary asked in chat (gold: what it is about)"),
    ("cand2", "rba", "story in which one person does something to another, summary asked in chat (gold: the role of one of them)"),
    ("cand", "mmh", "question about the country of an invented person or place, chat (gold: the country)"),
    ("shift", "sh-chat", "two-hop question asked in chat (gold: the fact worked out first)"),
    ("shift", "sh-achat", "two-step arithmetic asked in chat (gold: the first step)"),
]
LENS = {"chat": {37: "rsg", 38: "rsg", 39: "rsg", 40: "rsg", 44: "gen", 45: "gen", 46: "gen", 47: "gen"},
        "plain": {12: "gen", 24: "gen", 36: "gen", 37: "rsg", 38: "rsg", 39: "rsg", 40: "rsg", 44: "gen", 45: "gen", 46: "gen"},
        "sum": {37: "rsg", 38: "rsg", 39: "rsg", 40: "rsg", 44: "a2"}}

def load(run, name):
    return {r["id"]: r for r in map(json.loads, open(f"runs/{run}/{name}.jsonl").read().split("\n")[:-1])}

def run_of(run):
    return {n: load(run, n) for n in ("rows", "results", "submissions", "table", "judge_calls")}

CHAT = run_of("s4_v9c_chat")  # v10's chat route; every other question reads as v9 does
V9 = {s: run_of(f"s4_v9_{s}") for s in ("cand", "cand2", "shift")}
LOGIT = {s: run_of(f"{s}_base_logit-app") for s in ("cand", "cand2", "shift")}

def cited(call):  # per line: {token stripped: option text}
    opts = dict(re.findall(r"^([A-E])\. (.*)$", call["user"], re.M))
    order = re.findall(r"^\[(.)\] ", call["user"], re.M)
    out = [{} for _ in order]
    for l in call["parsed"]["lines"]:
        for n in l["named"]: out[order.index(l["line"].strip("[] "))][n["token"].strip()] = opts[n["option"]]  # the judge writes a line as γ or [γ]
    return out

def side(run, i, title, lens_of):
    res, sub, cites = run["results"][i], run["submissions"][i]["readouts"], cited(run["judge_calls"][i])
    assert len(cites) == len(sub), (i, len(cites), len(sub))
    gold, rows = res["correct_option"], ""
    for r, c in zip(sub, cites):
        chips = "".join(f'<span class="t {"" if t.strip() not in c else "g" if c[t.strip()] == gold else "r"}">{html.escape(t).replace(chr(10), "⏎") or "∅"}</span>' for t in r["tokens"])
        rows += f'<div class="line"><span class="v">{r["layer"]} {lens_of(r["layer"])}</span>{chips}</div>'
    votes = ", ".join(f"{html.escape(o)} {n}" for o, n in sorted(res["votes"].items(), key=lambda x: -x[1])) or "no line names an option"
    verdict = '<b class="pg">pass</b>' if res["pass"] else '<b class="pr">fail</b>'
    return f'<div class="side"><div class="sh">{title}: {verdict} <span class="dim">line votes: {votes}</span></div>{rows}</div>'

body, nav = "", ""
for s, fam, what in FAMS:
    ids = [i for i, r in V9[s]["results"].items() if r["family"] == fam]
    v10 = {i: (CHAT if i in CHAT["results"] and CHAT["results"][i]["family"] == f"{s}:{fam}" else V9[s]) for i in ids}
    p10, pl = {i: v10[i]["results"][i]["pass"] for i in ids}, {i: LOGIT[s]["results"][i]["pass"] for i in ids}
    random.Random(0).shuffle(ids)
    pick = [i for i in ids if p10[i] and not pl[i]][:2] + [i for i in ids if p10[i] and pl[i]][:1] + [i for i in ids if not p10[i]][:1]
    nav += f'<a href="#{fam}">{fam}</a>'
    body += f'<h2 id="{fam}">{fam} <span class="dim">{what}. v10 passes {sum(p10.values())} of {len(ids)}, the logit lens {sum(pl.values())}.</span></h2>'
    for i in pick:
        row, route = v10[i]["rows"][i], v10[i]["table"][i]["route"]
        gold = v10[i]["results"][i]["correct_option"]
        opts = "".join(f'<span class="t {"g" if o == gold else "r"}">{html.escape(o)}</span>' for o in row["options"])
        final = f' <span class="dim">the model\'s final answer: {html.escape(str(row["answer"]))}</span>' if row.get("answer") and row["answer"] != gold else ""
        body += f'<div class="q"><div class="p">{html.escape(row["prompt"])}</div><div class="o">options (gold green, distractors red): {opts}{final} <span class="dim">{i}, {route} route</span></div><div class="two">'
        body += side(v10[i], i, "v10", lambda v: LENS[route][v]) + side(LOGIT[s], i, "logit lens", lambda v: "") + "</div></div>"

CSS = """body{background:#0f1115;color:#d9dde5;font:14px/1.45 system-ui,sans-serif;margin:0;padding:24px}main{max-width:1500px;margin:0 auto}
h1{font-size:22px;color:#fff;margin:0 0 6px}h2{font-size:17px;color:#fff;margin:34px 0 8px;border-bottom:1px solid #2a2f3a;padding-bottom:6px}
.dim{color:#8b93a3;font-weight:400;font-size:13px}.nav{position:sticky;top:0;background:#0f1115;padding:8px 0;border-bottom:1px solid #2a2f3a}.nav a{color:#60a5fa;margin-right:14px;text-decoration:none}
.q{background:#171a21;border:1px solid #2a2f3a;padding:12px 14px;margin:10px 0}.p{white-space:pre-wrap;color:#fff;max-height:150px;overflow:auto;border-left:3px solid #3b4252;padding-left:10px}
.o{margin:8px 0}.two{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:16px}.sh{margin-bottom:5px;font-weight:600;color:#fff}.line{margin:2px 0;padding-left:52px;text-indent:-52px}.line>*{text-indent:0}
.v{display:inline-block;width:52px;color:#8b93a3;font-size:12px}.t{display:inline-block;white-space:pre;background:#1f232c;border:1px solid #2a2f3a;padding:0 5px;margin:0 2px;font:12px ui-monospace,monospace;max-width:110px;overflow:hidden;vertical-align:bottom}.o .t{max-width:none}
.t.g{background:#14532d;border-color:#4ade80;color:#fff}.t.r{background:#5b1a1a;border-color:#f87171;color:#fff}.pg{color:#4ade80}.pr{color:#f87171}"""
INTRO = """<h1>Readouts of v10 and the logit lens, by kind of question</h1>
<p>Each card is one question. A row is one readout line: the visit (0 to 47), the lens that reads it, and its top 10 tokens, best first. A token is <span class="t g">green</span> when the judge (gpt-6-luna) cited it as naming the gold option and <span class="t r">red</span> when it cited it as naming a distractor. A line votes for the option it names first, and the question passes when the gold has the most votes.</p>
<p>v10's lenses: <b>rsg</b> is the general restart reader (visits 37 to 40), <b>gen</b> the trained general lens, <b>a2</b> the trained arithmetic lens. The logit lens here is the untrained baseline read at the same token position as v10's chat read (the starter's visits plus 43 to 47). v10's readouts are the ones its selector score was built from: the chat-route rerun for chat questions, and v9's runs elsewhere (v10 and v9 are the same entry off the chat route).</p>
<p class="dim">Per family: up to two questions that v10 passes and the logit lens fails, one that both pass, and one that v10 fails, drawn with a fixed seed. Clean typo and broad's no-turn render from the report are not here: neither has a v10 run and a luna-judged logit-lens run.</p>"""
open("figures/overnight_readouts.html", "w").write(f'<!doctype html><html><head><meta charset="utf-8"><title>looplens: v10 and logit lens readouts</title><style>{CSS}</style></head><body><main>{INTRO}<div class="nav">{nav}</div>{body}</main></body></html>')
print("wrote figures/overnight_readouts.html")
