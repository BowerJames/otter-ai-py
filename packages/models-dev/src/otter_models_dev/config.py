"""Where models.dev is, and where the package keeps its copy."""

from pathlib import Path

__all__ = ["SHIPPED", "SOURCE_URL"]

SOURCE_URL = "https://models.dev/api.json"
"""All of models.dev: an object of providers by id, each with its models by id."""
SHIPPED = Path(__file__).parent / "models-dev.json"
"""The copy that ships with the package, written by scripts/update_models_dev.py and never by hand."""
