from __future__ import annotations

"""Compatibility wrapper for the current strengthened paper-asset generator."""

from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[1]
runpy.run_path(str(ROOT / "scripts" / "make_strengthened_paper_assets.py"), run_name="__main__")
