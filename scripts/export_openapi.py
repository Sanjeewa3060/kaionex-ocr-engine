"""Export the FastAPI OpenAPI 3.1 Swagger specification to docs/openapi.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.main import create_app


def main() -> None:
    app = create_app(warmup_models=False)
    schema = app.openapi()
    out_path = Path("docs/openapi.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")
    print(f"Exported OpenAPI specification ({len(schema.get('paths', {}))} paths) to {out_path}")


if __name__ == "__main__":
    main()
