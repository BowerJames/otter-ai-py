"""Regenerate model-catalog's data from models.dev: models/<id>.json for every providers/<id>.yaml.

    uv run scripts/generate_catalog.py                    # fetch https://models.dev/api.json
    uv run scripts/generate_catalog.py --source FILE      # or use a saved copy

Each file is models.dev's entry for one provider, trimmed to the fields the catalog reads. The
files are written whole every time: correct models.dev's data in providers/<id>.yaml, never in
the generated files. Prints what changed per provider.
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

from otter_core.errors import OtterError
from otter_model_catalog.config import ProviderData
from otter_model_catalog.service import MODELS_DIR, PROVIDERS_DIR, SOURCE_URL, provider_data


def fetch(source: str) -> dict[str, object]:
    if Path(source).is_file():
        text = Path(source).read_text(encoding="utf-8")
    else:
        request = urllib.request.Request(source, headers={"User-Agent": "otter-catalog-generator"})
        with urllib.request.urlopen(request, timeout=120) as response:
            text = response.read().decode("utf-8")
    data = json.loads(text)
    if not isinstance(data, dict):
        raise SystemExit(f"{source}: not a models.dev catalog (expected an object of providers)")
    return data


def changes(path: Path, fresh: ProviderData) -> str:
    if not path.is_file():
        return f"{len(fresh.models)} models (new)"
    old = ProviderData.model_validate_json(path.read_bytes())
    added = sorted(fresh.models.keys() - old.models.keys())
    removed = sorted(old.models.keys() - fresh.models.keys())
    changed = sorted(key for key in fresh.models.keys() & old.models.keys() if fresh.models[key] != old.models[key])
    parts = [f"{len(fresh.models)} models"]
    for label, names in (("added", added), ("removed", removed), ("changed", changed)):
        if names:
            parts.append(f"{label}: {', '.join(names)}")
    return "; ".join(parts) if len(parts) > 1 else f"{parts[0]}, unchanged"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=SOURCE_URL, help="models.dev's api.json: a URL or a file (default: %(default)s)")
    args = parser.parse_args()

    providers = sorted(path.stem for path in PROVIDERS_DIR.glob("*.yaml"))
    if not providers:
        print(f"no providers in {PROVIDERS_DIR}", file=sys.stderr)
        return 1
    models_dev = fetch(args.source)
    MODELS_DIR.mkdir(exist_ok=True)
    for provider_id in providers:
        try:
            fresh = provider_data(models_dev, provider_id, source=SOURCE_URL)
        except OtterError as exc:
            print(f"{provider_id}: {exc}", file=sys.stderr)
            return 1
        path = MODELS_DIR / f"{provider_id}.json"
        summary = changes(path, fresh)
        path.write_text(fresh.model_dump_json(indent=2, exclude_defaults=True) + "\n", encoding="utf-8")
        print(f"{provider_id}: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
