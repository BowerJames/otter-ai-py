"""Update models-dev's shipped copy of models.dev: the parts named in KEPT, whole and in its shape.

    uv run scripts/update_models_dev.py                    # download https://models.dev/api.json
    uv run scripts/update_models_dev.py --source FILE      # or use a saved copy (an absolute path)

Review the change with git diff and commit it.
"""

import argparse
import asyncio
import sys

from otter_core.errors import OtterError
from otter_models_dev.config import SHIPPED, SOURCE_URL
from otter_models_dev.service import models_dev
from otter_openai.config import MODELS_DEV_QUERY as OPENAI
from otter_zai_coding_plan.config import MODELS_DEV_QUERY as ZAI_CODING_PLAN

KEPT = [
    OPENAI,
    ZAI_CODING_PLAN,
]
"""What to keep, each a jq program giving a part of models.dev; the parts are merged. When a
provider has a package of its own, that package says what it needs and is imported here."""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=SOURCE_URL, help="models.dev's api.json: a URL or an absolute path (default: %(default)s)")
    args = parser.parse_args()
    try:
        asyncio.run(models_dev(source=args.source).update(" * ".join(f"({part})" for part in KEPT)))
    except OtterError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"updated {SHIPPED}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
