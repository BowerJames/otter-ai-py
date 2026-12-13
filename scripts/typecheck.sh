#!/usr/bin/env bash
# Run mypy once per workspace package so each package's tests/ and conftest.py
# don't collide with another package's module names.
set -euo pipefail
cd "$(dirname "$0")/.."

status=0
for pkg in packages/*/; do
    echo "==> mypy ${pkg}"
    uv run mypy "${pkg}src" "${pkg}tests" || status=1
done
echo "==> mypy conftest.py tests scripts"
uv run mypy conftest.py tests scripts/*.py || status=1
exit "$status"
