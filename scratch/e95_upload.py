from huggingface_hub import HfApi

from mechtools import *

# E95: the box's readers and states to the private Hub repos, under e95/.
api = HfApi()
api.upload_folder(folder_path="runs/e95/lenses", repo_id="eekay/looplens-sup", repo_type="model", path_in_repo="e95/lenses")
api.upload_folder(folder_path="runs/e95/logs", repo_id="eekay/looplens-sup", repo_type="model", path_in_repo="e95/logs")
api.upload_folder(folder_path="runs/e95", repo_id="eekay/looplens-acts", repo_type="dataset", path_in_repo="e95", allow_patterns=["train_states.safetensors", "eval_states.safetensors", "train_rows.jsonl", "new_cands.jsonl", "samples64.json"])
print("E95_UPLOAD_DONE", flush=True)
