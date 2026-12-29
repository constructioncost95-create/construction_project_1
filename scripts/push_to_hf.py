"""Upload the inference app, XAI assets, and trained LightGBM model to Hugging Face Spaces."""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

DEFAULT_REPO_ID = "Const1231/const_cost123"


def main():
    parser = argparse.ArgumentParser(description="Push StockOptim MLOps Space to Hugging Face")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Hugging Face Space ID (owner/space)")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"), help="Hugging Face write token")
    args = parser.parse_args()

    if not args.token:
        raise SystemExit("ERROR: Pass --token hf_... or set HF_TOKEN in your environment.")

    api = HfApi(token=args.token)
    api.create_repo(
        repo_id=args.repo_id,
        repo_type="space",
        space_sdk="gradio",
        exist_ok=True,
    )

    files_to_upload = [
        (ROOT_DIR / "hf_space" / "README.md", "README.md"),
        (ROOT_DIR / "hf_space" / "requirements.txt", "requirements.txt"),
        (ROOT_DIR / "hf_space" / "app.py", "app.py"),
        (ROOT_DIR / "hf_space" / "background_200.csv", "background_200.csv"),
        (ROOT_DIR / "media" / "best_material_stock_model.pkl", "best_material_stock_model.pkl"),
        (ROOT_DIR / "media" / "processed_dataset.csv", "processed_dataset.csv"),
        (ROOT_DIR / "media" / "training_metrics.csv", "training_metrics.csv"),
    ]

    for local_path, remote_path in files_to_upload:
        if not local_path.exists():
            print(f"[SKIP] Missing optional file: {local_path}")
            continue
        print(f"[UPLOAD] {local_path.name} -> {args.repo_id}/{remote_path}")
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=remote_path,
            repo_id=args.repo_id,
            repo_type="space",
        )

    slug = args.repo_id.replace("/", "-").replace("_", "-").lower()
    print(f"\nDone! Space URL: https://huggingface.co/spaces/{args.repo_id}")
    print(f"API Health URL: https://{slug}.hf.space/health")


if __name__ == "__main__":
    main()
