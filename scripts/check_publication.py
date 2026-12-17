"""Stop unexpectedly small snapshots before uploading a release."""

import argparse
from pathlib import Path

from backend.schemas import Manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--minimum-jobs", type=int, required=True)
    args = parser.parse_args()
    if args.minimum_jobs < 1:
        raise ValueError("minimum-jobs must be a positive floor approved for this data source")
    manifest = Manifest.model_validate_json(args.manifest.read_bytes())
    if manifest.jobs_count < args.minimum_jobs:
        raise ValueError(
            f"Only {manifest.jobs_count} jobs; publication floor is {args.minimum_jobs}. Investigate source changes."
        )
    print(f"Publication floor passed: {manifest.jobs_count} jobs")


if __name__ == "__main__":
    main()
