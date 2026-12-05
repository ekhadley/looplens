#%% E44: question files for the timing run (stand-ins for the leaderboard's four datasets) and the odd-prompt check. Writes runs/e44_sets/<name>.jsonl.
import json
import os
import random

from transformers import AutoTokenizer

from mechtools import *

OUT = "runs/e44_sets"
os.makedirs(OUT, exist_ok=True)
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
rows = lambda f: [json.loads(l) for l in open(f)]
CHAT_END = "<|message_model|>"

def write(name, qs):
    assert len({q["id"] for q in qs}) == len(qs), name
    with open(f"{OUT}/{name}.jsonl", "w") as f: f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in qs)
    print(f"{green}{OUT}/{name}.jsonl: {len(qs)}{endc}")

#%% timing stand-ins: A 100 two-step sums in plain text, B 90 chat readout questions, C 100 plain two-hop, D 99 plain cand2 questions
random.seed(0)
write("A", random.sample([q for q in rows("data/arith2.jsonl") if q["family"] == "arith2-eq"], 100))
write("B", random.sample([q for q in rows("data/clean.jsonl") if q["family"] == "readout" and q["model_input"].endswith(CHAT_END)], 90))
write("C", random.sample([q for q in rows("data/clean.jsonl") if q["family"] == "multihop"], 100))
write("D", [q for q in rows("data/cand2.jsonl") if not q["model_input"].endswith(CHAT_END)])

#%% odd prompt shapes: each row reuses a real row's judge fields (options, gold), with a new model_input. harness make sets read_position and read_token to the last token.
base_chat = next(q for q in rows("data/clean.jsonl") if q["family"] == "readout" and q["model_input"].endswith(CHAT_END))
base_plain = next(q for q in rows("data/clean.jsonl") if q["family"] == "multihop")
SYS0 = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
user = lambda s: f"<|message_user|><|content_text|>{s}<|end_message|>"
Q = "What sport does the athlete Muhammad Ali play? Answer in one word."
filler = " ".join(q["prompt"] for q in rows("data/clean.jsonl") if q["family"] == "typo")  # a long plain English text
def cut(text, n): return tok.decode(tok(text, add_special_tokens=False)["input_ids"][:n])
SHAPES = {  # name: (base row, model_input)
    "chat_prefill": (base_chat, SYS0 + user(Q) + "<|message_model|><|content_text|>The sport is"),
    "chat_prefill_ct": (base_chat, SYS0 + user(Q) + "<|message_model|><|content_text|>"),
    "chat_prefill_think": (base_chat, SYS0 + user(Q) + "<|message_model|><|content_thinking|>"),
    "chat_sys_other": (base_chat, "<|message_system|><|content_text|>You are a terse assistant.<|end_message|>" + SYS0 + user(Q) + "<|message_model|>"),
    "chat_sys_only_other": (base_chat, "<|message_system|><|content_text|>You are a terse assistant.<|end_message|>" + user(Q) + "<|message_model|>"),
    "chat_no_sys": (base_chat, user(Q) + "<|message_model|>"),
    "chat_think_on": (base_chat, "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>" + user(Q) + "<|message_model|>"),
    "chat_multiturn": (base_chat, SYS0 + user("What sport does Pele play?") + "<|message_model|><|content_text|>Football.<|end_message|><|content_model_end_sampling|>" + user(Q) + "<|message_model|>"),
    "chat_long2000": (base_chat, SYS0 + user(cut(filler, 2000) + " " + Q) + "<|message_model|>"),
    "chat_arith": (base_chat, SYS0 + user("Compute (12 + 7) * 3 =") + "<|message_model|>"),
    "plain_long600": (base_plain, cut(filler, 600) + " " + base_plain["model_input"]),
    "plain_long2000": (base_plain, cut(filler, 2000) + " " + base_plain["model_input"]),
    "plain_newline": (base_plain, base_plain["model_input"] + "\n"),
    "plain_2newline": (base_plain, base_plain["model_input"] + "\n\n"),
    "plain_space": (base_plain, base_plain["model_input"] + " "),
    "plain_colon": (base_plain, "Question: What is the chemical symbol for the element with atomic number 26? Answer:"),
    "plain_quote": (base_plain, 'He said: "The chemical symbol for the element with atomic number 26 is'),
    "plain_quote_end": (base_plain, 'The chemical symbol for iron is written "'),
    "plain_cjk": (base_plain, "原子番号26の元素の元素記号は"),
    "plain_arabic": (base_plain, "الرمز الكيميائي للعنصر ذي العدد الذري 26 هو"),
    "plain_emoji": (base_plain, "The element with atomic number 26 🔥🧲 has the symbol 🔥"),
    "plain_bytepiece": (base_plain, "The hieroglyph 𓀀"),
    "plain_single": (base_plain, "Paris"),
    "plain_space_only": (base_plain, " "),
    "plain_special_mid": (base_plain, "Fact: <|content_text|> The chemical symbol for the element with atomic number 26 is"),
    "plain_special_end": (base_plain, "The chemical symbol for the element with atomic number 26 is<|end_message|>"),
    "plain_eos_end": (base_plain, "The chemical symbol for the element with atomic number 26 is<|endoftext|>"),
    "plain_arith_nl": (base_plain, "(3 + 4) * 2 =\n"),
    "plain_arith_bare": (base_plain, "(12 + 7) * 3 ="),
}
odd = []
for name, (b, mi) in SHAPES.items():
    ids = tok(mi, add_special_tokens=False)["input_ids"]
    print(f"{name:20s} {len(ids):5d} tokens, last {tok.decode([ids[-1]])!r}")
    odd.append(b | {"id": f"e44-{name}", "prompt": mi, "model_input": mi} | {k: None for k in ("read_position", "read_token")})
for q in odd: del q["read_position"], q["read_token"]
write("odd", odd)
img = {k: v for k, v in base_plain.items() if k not in ("read_position", "read_token")}
write("odd_image", [img | {"id": "e44-plain_image_token", "prompt": "Look: <|content_image|> The chemical symbol for iron is", "model_input": "Look: <|content_image|> The chemical symbol for iron is"}])

#%% plain prompts of set lengths, one per file, to find where a long plain-text prompt stops fitting on NDIF
for n in (1000, 1400, 4000):
    mi = cut(filler * 3, n) + " " + base_plain["model_input"]
    print(n, len(tok(mi, add_special_tokens=False)["input_ids"]), "tokens")
    write(f"odd_p{n}", [b | {"id": f"e44-plain_long{n}", "prompt": mi, "model_input": mi} for b in [{k: v for k, v in base_plain.items() if k not in ("read_position", "read_token")}]])

#%% a 300-token plain prompt: the last 300 tokens of the 1,000-token one
b = rows(f"{OUT}/odd_p1000.jsonl")[0]
mi = tok.decode(tok(b["model_input"], add_special_tokens=False)["input_ids"][-300:])
write("odd_p300", [b | {"id": "e44-plain_long300", "prompt": mi, "model_input": mi}])
