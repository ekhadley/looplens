#%% E57: NDIF states for data/shift.jsonl, the one set in the depth map with no stored states. Chat prompts get the <|content_text|> token appended (the entry's read position), as e45_cover.py harvest does.
from mechtools import *

from utils import harvest_questions, data

TEXT = "<|content_text|>"
rows = [q | {"model_input": q["model_input"] + TEXT * q["model_input"].endswith("<|message_model|>")} for q in data.read_questions("data/shift.jsonl").values()]
print(f"{len(rows)} questions, {sum(q['model_input'].endswith(TEXT) for q in rows)} with the appended token")
harvest_questions(rows, "acts/e57_shift", per_request=12)
