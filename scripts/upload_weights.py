"""Upload the converted shipping weight build to the Hugging Face Hub (task T009).

Uploads weights.int4.bin + manifest.json (the output of scripts/convert.py) to
a HF Hub model repo and prints the commit-pinned resolve URL, e.g.:

    https://huggingface.co/<repo_id>/resolve/<sha>/weights.int4.bin

This module is safely importable (and `--help` works) without network access
or huggingface_hub installed at import time -- the dependency is imported
lazily inside upload(), so tests never need to exercise the network path.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def upload(weights_dir: str, repo_id: str, *, private: bool = False, token: str | None = None) -> str:
    """Upload weights.int4.bin + manifest.json from `weights_dir` to `repo_id`.

    Returns the commit-pinned resolve URL for weights.int4.bin.
    """
    from huggingface_hub import HfApi  # lazy: keeps this module import-safe offline

    weights_path = Path(weights_dir)
    int4_path = weights_path / "weights.int4.bin"
    manifest_path = weights_path / "manifest.json"
    if not int4_path.exists():
        raise FileNotFoundError(f"{int4_path} not found -- run scripts/convert.py first")
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} not found -- run scripts/convert.py first")

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, private=private, exist_ok=True, repo_type="model")
    commit_info = api.upload_folder(
        repo_id=repo_id,
        folder_path=str(weights_path),
        allow_patterns=["weights.int4.bin", "manifest.json"],
        commit_message="Upload int4 weight build + manifest",
    )
    sha = commit_info.oid
    url = f"https://huggingface.co/{repo_id}/resolve/{sha}/weights.int4.bin"
    print(url)
    return url


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights-dir", required=True, help="directory containing weights.int4.bin + manifest.json (output of convert.py)")
    ap.add_argument("--repo-id", required=True, help="HF Hub repo id, e.g. myorg/qwen2.5-0.5b-webgpu-int4")
    ap.add_argument("--private", action="store_true", help="create the repo as private")
    ap.add_argument("--token", default=None, help="HF Hub token (defaults to the cached login / HF_TOKEN env var)")
    args = ap.parse_args()
    upload(args.weights_dir, args.repo_id, private=args.private, token=args.token)


if __name__ == "__main__":
    main()
