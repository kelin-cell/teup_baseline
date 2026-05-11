"""Small utility helpers for scripts."""

from __future__ import annotations

from pathlib import Path


def ensure_directory(path: Path) -> Path:
    """Create a directory if it does not already exist."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def print_section(title: str) -> None:
    """Print a simple terminal section title."""
    print()
    print("=" * len(title))
    print(title)
    print("=" * len(title))

