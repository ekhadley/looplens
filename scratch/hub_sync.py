# python scratch/hub_sync.py: data/, runs/, acts/ and weights/ to the private dataset eekay/looplens-acts, at the same paths as on Tav. upload_folder (huggingface_hub 2.x) splits a large folder into
# several commits and sends only the files the Hub lacks.
# Left out: acts/fwcache/ (the FineWeb cache, under cache/ on the Hub) and weights/jlens-final-fw160/ and weights/e73/ (in the model repo eekay/looplens-jlens).
from huggingface_hub import HfApi

api = HfApi()
for folder, ignore in [("data", []), ("acts", ["fwcache/**"]), ("runs", []), ("weights", ["jlens-final-fw160/**", "e73/**"])]:
    api.upload_folder(repo_id="eekay/looplens-acts", repo_type="dataset", folder_path=folder, path_in_repo=folder, ignore_patterns=["**/__pycache__/**", *ignore],
                      commit_message=f"Sync {folder}/ from Tav (2026-12-01)")
    print(f"uploaded {folder}/", flush=True)
print("done", flush=True)
