#%% E54, box side. From the repo root on a box with the weights:
#   python e54_box.py reply [2]               greedy chat replies (8 new tokens) to the asks of data/e54_cands.jsonl -> runs/e54/e54_replies.json
#   python e54_box.py states <file.jsonl>... the active block entering visit 44 at v5's read position (a chat prompt ending in <|message_model|> gets <|content_text|> appended
#                                            and is read there; everything else at its last token) -> runs/e54/v44_<file stem>.safetensors (key x [n, 2304] bf16, metadata ids)
import sys

import torch as t
from safetensors.torch import save_file

from mechtools import *

from box_utils import load_model

MODE, BATCH = sys.argv[1], 64
V = sys.argv[2] if MODE == "reply" and len(sys.argv) > 2 else ""  # reply 2: data/e54_cands2.jsonl -> runs/e54/e54_replies2.json
model, llm, tok = load_model()
tok.pad_token = tok.pad_token or tok.eos_token
REPLY, CONTENT = (tok.convert_tokens_to_ids(x) for x in ("<|message_model|>", "<|content_text|>"))
os.makedirs("runs/e54", exist_ok=True)

def replies(texts, batch, max_new_tokens=8):
    tok.padding_side = "left"
    out = []
    for i in pbar(range(0, len(texts), batch), desc="replies"):
        enc = tok(texts[i:i + batch], add_special_tokens=False, return_tensors="pt", padding=True).to("cuda")
        with t.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None)
        out += [tok.decode(row[enc["input_ids"].shape[1]:]).replace(tok.pad_token, "") for row in gen]
    return out

if MODE == "reply":
    cands = [json.loads(l) for l in open(f"data/e54_cands{V}.jsonl")]
    asks = sorted(dict.fromkeys([c["ask"] for c in cands] + [c["hop_ask"] for c in cands]), key=len)
    batched = replies(asks, 64)
    json.dump(dict(zip(asks, batched)), open(f"runs/e54/e54_replies{V}.json", "w"), ensure_ascii=False)
    some = list(range(0, len(asks), len(asks) // 48))[:48]
    agree = np.mean([a == b for a, b in zip(replies([asks[k] for k in some], 1), [batched[k] for k in some])])
    print(f"{cyan}batched replies equal batch-1 replies on {agree:.0%} of 48 asks; first replies: {batched[:3]}{endc}", flush=True)

def v44(ids):
    """The state entering visit 44 (layer 20, the coda's third layer, which runs once) at each row's last token, for ids [b, seq] with no padding: [b, d]."""
    got = []
    hook = llm.layers[20].register_forward_pre_hook(lambda m, a, kw: got.append((a[0] if a else kw["hidden_states"])[:, -1].clone()), with_kwargs=True)
    with t.no_grad():
        llm(input_ids=ids.cuda(), use_cache=False)
    hook.remove()
    assert len(got) == 1
    return got[0]

if MODE == "states":
    for path in sys.argv[2:]:
        rows = [json.loads(l) for l in open(path)]
        enc = [tok(q["model_input"], add_special_tokens=False)["input_ids"] for q in rows]
        enc = [ids + [CONTENT] * (ids[-1] == REPLY) for ids in enc]
        by_len = defaultdict(list)
        for k, ids in enumerate(enc): by_len[len(ids)].append(k)
        batches = [ks[i:i + BATCH] for ks in by_len.values() for i in range(0, len(ks), BATCH)]
        x = t.zeros(len(rows), llm.config.hidden_size, dtype=t.bfloat16)
        for ks in pbar(batches, desc=f"states {path}"):
            x[ks] = v44(t.tensor([enc[k] for k in ks])).cpu()
        some = list(range(0, len(rows), max(1, len(rows) // 16)))[:16]
        alone = t.cat([v44(t.tensor([enc[k]])).cpu() for k in some])
        cos = t.cosine_similarity(alone.float(), x[some].float(), dim=-1)
        stem = os.path.basename(path).removesuffix(".jsonl")
        save_file({"x": x}, f"runs/e54/v44_{stem}.safetensors", metadata={"ids": json.dumps([q["id"] for q in rows])})
        print(f"{green}{stem}: {tuple(x.shape)}, batched against batch 1 median cosine {cos.median():.4f} (min {cos.min():.4f}){endc}", flush=True)
