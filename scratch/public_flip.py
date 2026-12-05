# Makes the looplens repos public: github.com/ekhadley/looplens (the export of scratch/public_export.sh) and the Hub repos eekay/looplens-sup, eekay/looplens-jlens
# (models) and eekay/looplens-acts (dataset). Then reads each one without credentials and prints what an outsider sees.
#   python scratch/public_flip.py
import os, subprocess
import huggingface_hub, requests

HUB = (("eekay/looplens-sup", "model"), ("eekay/looplens-jlens", "model"), ("eekay/looplens-acts", "dataset"))
api = huggingface_hub.HfApi(token=open(os.path.expanduser("~/.cache/huggingface/token")).read().strip())
for repo, kind in HUB:
    api.update_repo_settings(repo, private=False, repo_type=kind)
    print(f"{repo}: set public", flush=True)
subprocess.run(["gh", "repo", "edit", "ekhadley/looplens", "--visibility", "public", "--accept-visibility-change-consequences"], check=True)
print("ekhadley/looplens: set public", flush=True)
anon = huggingface_hub.HfApi(token=False)
for repo, kind in HUB:
    info = anon.repo_info(repo, repo_type=kind)
    assert not info.private, repo
    print(f"read without a token: {repo} ({len(info.siblings)} top-level files listed)")
r = requests.get("https://api.github.com/repos/ekhadley/looplens")
assert r.status_code == 200 and not r.json()["private"], r.status_code
print("read without a token: github.com/ekhadley/looplens")
assert requests.get("https://api.github.com/repos/ekhadley/looplens-private").status_code == 404
print("github.com/ekhadley/looplens-private is not visible without a token")
