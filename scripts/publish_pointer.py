import argparse
from pathlib import Path

from backend.encoding import file_sha256
from backend.schemas import SnapshotPointer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--build-id", required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pointer = SnapshotPointer(
        build_id=args.build_id, url=args.url, sha256=file_sha256(args.archive), bytes=args.archive.stat().st_size
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(pointer.model_dump_json(indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
