from __future__ import annotations

from pathlib import Path

_PACKAGE_ROOT = Path(__file__).resolve().parent
_CODE_ROOT = _PACKAGE_ROOT.parent / "visualize_code"

__path__ = [str(_CODE_ROOT)]
