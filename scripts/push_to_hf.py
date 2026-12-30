"""Upload the inference app, XAI/Evidently assets, metadata, and model to Hugging Face Spaces."""

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

DEFAULT_REPO_ID = "Akhya/construction_cost"


def _read_version_from_metadata() -> str:
    for candidate in (ROOT_DIR / "hf_space" / "metadata.json", ROOT_DIR / "media" / "metadata.json"):
        if candidate.exists():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
                if data.get("model_version"):
                    return str(data["model_version"])
            except Exception:
                pass
    return "v1.0.0"


def main():
    parser = argparse.ArgumentParser(description="Push StockOptim MLOps Space to Hugging Face")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Hugging Face Space ID (owner/space)")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"), help="Hugging Face write token")
    parser.add_argument("--tag", default=None, help="Release tag (defaults to metadata.json model_version)")
    parser.add_argument("--skip-tag", action="store_true", help="Skip creating a Hugging Face Space tag")
    parser.add_argument(
        "--code-only",
        action="store_true",
        help="Upload only hf_space code/metadata files without overwriting .pkl or dataset files",
    )
    args = parser.parse_args()

    if not args.token:
        raise SystemExit("ERROR: Pass --token hf_... or set HF_TOKEN in your environment.")

    api = HfApi(token=args.token)
    try:
        if not api.repo_exists(repo_id=args.repo_id, repo_type="space"):
            api.create_repo(
                repo_id=args.repo_id,
                repo_type="space",
                space_sdk="gradio",
                exist_ok=True,
            )
    except Exception as exc:
        print(f"[WARN] Repo check/creation skipped ({exc}); proceeding with upload to {args.repo_id}.")

    files_to_upload = [
        (ROOT_DIR / "hf_space" / "README.md", "README.md"),
        (ROOT_DIR / "hf_space" / "requirements.txt", "requirements.txt"),
        (ROOT_DIR / "hf_space" / "app.py", "app.py"),
        (ROOT_DIR / "hf_space" / "background_200.csv", "background_200.csv"),
        (ROOT_DIR / "hf_space" / "metadata.json", "metadata.json"),
        (ROOT_DIR / "media" / "training_metrics.csv", "training_metrics.csv"),
    ]
    if not args.code_only:
        files_to_upload.extend([
            (ROOT_DIR / "media" / "best_material_stock_model.pkl", "best_material_stock_model.pkl"),
            (ROOT_DIR / "media" / "processed_dataset.csv", "processed_dataset.csv"),
        ])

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

    if not args.skip_tag:
        tag_name = args.tag or _read_version_from_metadata()
        try:
            api.create_tag(
                repo_id=args.repo_id,
                repo_type="space",
                tag=tag_name,
                tag_message=f"StockOptim MLOps release {tag_name}",
                exist_ok=True,
            )
            print(f"[TAG] Created/verified Space tag {tag_name}")
        except Exception as exc:
            print(f"[WARN] Could not create tag {tag_name}: {exc}")

    slug = args.repo_id.replace("/", "-").replace("_", "-").lower()
    print(f"\nDone! Space URL: https://huggingface.co/spaces/{args.repo_id}")
    print(f"API Health URL: https://{slug}.hf.space/health")


if __name__ == "__main__":
    main()
