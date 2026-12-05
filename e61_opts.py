#%% E61 to E63: the answer-in-options form of a question. One distractor is replaced by the model's final answer, so a readout that names the final answer votes against the gold.
import hashlib

def norm(s) -> str: return str(s).strip().lower()

def with_answer(row: dict, max_words: int = 3):
    """The row with one distractor replaced by its final answer (which one is fixed by the row's id), or None when the row has no usable final answer:
    the answer is the gold, is missing, is longer than max_words, is already an option, or contains or is contained in the gold."""
    gold, ans = norm(row["intermediate"]), norm(row.get("answer", ""))
    if ans in ("", "none", gold) or len(ans.split()) > max_words or gold in ans or ans in gold: return None
    if ans in map(norm, row["options"]): return None
    distractors = [i for i, o in enumerate(row["options"]) if norm(o) != gold]
    i = distractors[int(hashlib.md5(row["id"].encode()).hexdigest(), 16) % len(distractors)]
    return row | {"options": [str(row["answer"]).strip() if j == i else o for j, o in enumerate(row["options"])], "swapped_out": row["options"][i]}
