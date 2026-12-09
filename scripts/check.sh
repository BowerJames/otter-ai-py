#!/usr/bin/env bash
# Run every check: types, import boundaries, then tests (which include the schema snapshot check).
set -euo pipefail
cd "$(dirname "$0")/.."

./scripts/typecheck.sh
echo "==> lint-imports"
uv run lint-imports
echo "==> pytest"
uv run pytest
