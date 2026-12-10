"""Upload the merged Halo checkpoint from the Modal volume straight to the Hugging Face Hub (no local download).

    HF_TOKEN_FILE=/path/to/token.txt  modal run --detach halo-sft/modal_hf_upload.py --repo <user>/<model> --card hf-model/README.md

HF_TOKEN_FILE holds a Hugging Face write token. It is read on your machine only and never committed.
"""
import os

import modal

app = modal.App("halo-hf-upload")
vol = modal.Volume.from_name("qwen38-weights")
image = modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub[hf_xet]>=0.30")
secret = modal.Secret.from_dict(
    {"HF_TOKEN": open(os.environ["HF_TOKEN_FILE"]).read().strip()} if modal.is_local() else {})
SRC = "/vol/halo-sft/full-merged"
SKIP = ["chat_template.jinja.orig", "crc32.txt", "README.md", ".gitattributes", "MERGED_DONE"]


@app.function(image=image, volumes={"/vol": vol}, secrets=[secret], cpu=4, memory=8192, timeout=4 * 3600)
def upload(repo: str, card: str):
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    files = sorted(os.path.relpath(os.path.join(d, f), SRC) for d, _, fs in os.walk(SRC) for f in fs
                   if f not in SKIP)
    print("uploading", len(files), "files:", files, flush=True)
    api.upload_folder(repo_id=repo, repo_type="model", folder_path=SRC, ignore_patterns=SKIP,
                      commit_message="Merged Halo SFT checkpoint (Halo 1.3.1 LoRA SFT, merged + vision tower reattached)")
    api.upload_file(repo_id=repo, repo_type="model", path_or_fileobj=card.encode(), path_in_repo="README.md",
                    commit_message="Model card")
    remote = {s.rfilename: s.size for s in api.model_info(repo, files_metadata=True).siblings}
    bad = [f for f in files if remote.get(f) != os.path.getsize(f"{SRC}/{f}")]
    print("size mismatches:", bad, "| remote files:", len(remote), flush=True)
    if bad:
        raise SystemExit("upload incomplete")


@app.local_entrypoint()
def main(repo: str, card: str):
    upload.remote(repo, open(card).read())
