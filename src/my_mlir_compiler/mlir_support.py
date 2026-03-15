from __future__ import annotations

import sys

from .config import resolve_mlir_pythonpath


def ensure_mlir_importable() -> None:
    mlir_python = str(resolve_mlir_pythonpath())
    if mlir_python not in sys.path:
        sys.path.insert(0, mlir_python)

