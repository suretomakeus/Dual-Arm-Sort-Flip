"""Bootstrap for scripts in ``tools/``.

Run QA/demo scripts from the repository root, e.g.::

    python tools/verify_member1.py

This module adds the repository root and every member folder to ``sys.path`` so
the scripts can keep their original flat imports.  Relative paths such as
``s1_end.npy`` and ``outputs/stage2`` are resolved against the current working
directory, so always launch from the repository root.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import project_paths  # noqa: E402,F401
