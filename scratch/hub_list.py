# Lists every file of the three looplens Hub repos with its size: runs/public/hub_<repo>.tsv (path, bytes), and prints bytes per top-level folder and per extension.
import os, collections, huggingface_hub
api = huggingface_hub.HfApi(token=open(os.path.expanduser("~/.cache/huggingface/token")).read().strip())
os.makedirs("runs/public", exist_ok=True)
for repo, kind in (("eekay/looplens-sup", "model"), ("eekay/looplens-jlens", "model"), ("eekay/looplens-acts", "dataset")):
    files = [(f.path, f.size) for f in api.list_repo_tree(repo, repo_type=kind, recursive=True) if hasattr(f, "size") and f.size is not None and not isinstance(f, huggingface_hub.hf_api.RepoFolder)]
    open(f"runs/public/hub_{repo.split('/')[1]}.tsv", "w").write("\n".join(f"{p}\t{s}" for p, s in files))
    top, ext = collections.Counter(), collections.Counter()
    for p, s in files: top[p.split("/")[0]] += s; ext[os.path.splitext(p)[1]] += s
    n_ext = collections.Counter(os.path.splitext(p)[1] for p, _ in files)
    print(f"\n{repo}: {len(files)} files, {sum(s for _, s in files) / 1e9:.1f} GB")
    print("  by extension:", ", ".join(f"{e or '(none)'} {n_ext[e]} files {b / 1e6:.0f} MB" for e, b in ext.most_common()))
    print("  top-level:", ", ".join(f"{t} {b / 1e9:.2f} GB" for t, b in top.most_common(40)))
