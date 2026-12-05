#%% E22: does the trailing space explain the C gap? The local plain-text two-hop questions of data/clean.jsonl (450: workspace-bench 91, fresh 127, new 232) in two renders,
# identical but for the end: data/e22_hop.jsonl ends as clean.jsonl does (rstripped, last token ' is' or the sentence's last word), data/e22_hops.jsonl has one ' ' appended,
# which the tokenizer makes its own token (id 220). States for both renders come from one box run (python space_c_box.py acts e22_hop e22_hops): acts/<set>/<id>.pt at every
# token, and runs/sup/<set>_states.safetensors at the last token in box_sup.py's format, which lineups.py reads.
import sys

from mechtools import *

from utils import tok, data

SPACE = 220
RENDERS = {"e22_hop": "", "e22_hops": " "}
ACTS = {s: f"acts/{s}" for s in RENDERS}

#%% python space_c.py build
if sys.argv[1:] == ["build"]:
    hop = [q for q in data.read_questions("data/clean.jsonl").values() if q["family"] == "multihop"]
    assert not any(q["model_input"].endswith("<|message_model|>") or q["model_input"] != q["model_input"].rstrip() for q in hop)
    for name, end in RENDERS.items():
        rows = []
        for q in hop:
            ids = tok(q["model_input"] + end, add_special_tokens=False)["input_ids"]
            assert ids[:len(ids) - len(end)] == tok(q["model_input"], add_special_tokens=False)["input_ids"] and (ids[-1] == SPACE) == bool(end), q["id"]
            rows.append(q | {"model_input": q["model_input"] + end, "read_position": len(ids) - 1, "read_token": tok.decode([ids[-1]])})
        with open(f"data/{name}.jsonl", "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"{green}data/{name}.jsonl: {len(rows)} questions, last tokens {Counter(r['read_token'] for r in rows).most_common(4)}{endc}")
