"""Export the contract without loading models or contacting providers."""

import json
from pathlib import Path

from backend.app import create_app
from backend.config import Settings


def main():
    path = Path("docs/backend/openapi.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(create_app(Settings(_env_file=None)).openapi(), indent=2), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
