"""Path helpers for the minimal TE SI baseline project."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT.parent / "product_family_data"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs"


def project_path(*parts: str) -> Path:
    """Build a path inside the project root."""
    return PROJECT_ROOT.joinpath(*parts)


def output_path(*parts: str) -> Path:
    """Build a path inside the outputs directory."""
    return DEFAULT_OUTPUT_ROOT.joinpath(*parts)

