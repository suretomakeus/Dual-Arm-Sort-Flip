"""Package Member 1's Phase 1 Base Kit into a clean, portable `base_kit.zip`."""

from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent.parent
ZIP_PATH = ROOT / "base_kit.zip"

INCLUDE_FILES = [
    ("member1_base_stage1/robot_utils.py", "robot_utils.py"),
    ("HANDOFF_BASE.md", "HANDOFF_BASE.md"),
]
INCLUDE_DIRS = [
    "assets",
]
EXCLUDE_PARTS = {"__pycache__", ".git", ".pytest_cache"}


def build_zip() -> Path:
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src, dest in INCLUDE_FILES:
            p = ROOT / src
            if not p.exists():
                raise FileNotFoundError(f"Missing required base_kit file: {p}")
            zf.write(p, arcname=f"Dual-Arm-Sort-Flip/{dest}")

        for drel in INCLUDE_DIRS:
            d = ROOT / drel
            for f in sorted(d.rglob("*")):
                if f.is_dir():
                    continue
                if any(part in EXCLUDE_PARTS for part in f.parts):
                    continue
                rel_path = f.relative_to(ROOT).as_posix()
                zf.write(f, arcname=f"Dual-Arm-Sort-Flip/{rel_path}")

    size_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"[package_base_kit] Created {ZIP_PATH} ({size_mb:.2f} MB)")
    return ZIP_PATH


if __name__ == "__main__":
    build_zip()
