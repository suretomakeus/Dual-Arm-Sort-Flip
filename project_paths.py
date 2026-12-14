"""Repository layout and import bootstrap for the member-folder package.

The supported entry point is ``main.py`` at the repository root.  Core modules
are grouped by ownership so the delivered code maps one-to-one onto the team
split:

    member1_base_stage1/   robot_utils.py, stage1_sort.py
    member2_stage2/        stage2_flip.py
    member3_stage3/        stage3_pack.py, slip_detector.py
    member4_vision/        vision_model.py
    member5_logging/       logger_hud.py

Shared freeze contracts stay at the repository root: ``assets/`` (scene),
``weights/`` (trained models), ``s1_end.npy`` / ``s2_end.npy`` (stage seams) and
``outputs/`` (experiment artifacts).  Any entry point imports this module before
importing member code; it adds every member folder to ``sys.path`` so the
original flat imports (``import robot_utils as ru``) keep working unchanged.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

MEMBER_DIRS = {
    "member1": ROOT / "member1_base_stage1",
    "member2": ROOT / "member2_stage2",
    "member3": ROOT / "member3_stage3",
    "member4": ROOT / "member4_vision",
    "member5": ROOT / "member5_logging",
}

for _path in MEMBER_DIRS.values():
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
