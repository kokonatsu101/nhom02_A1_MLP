""" Nguoi cham tai CIFAR-10 bang scripts/prepare_data.py.
"""
import argparse
import fnmatch
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 100 * 1024 * 1024
DE_TAI = "A1"

EXCLUDE_DIRS = {".venv", "venv", "env", "__pycache__", ".pytest_cache", ".git", ".idea", ".vscode",
                "cifar-10-batches-py"}
EXCLUDE_GLOBS = ["*.pyc", "*.partial.pt", "*.tar.gz", "*.zip", "data/cifar-10-*"]

ap = argparse.ArgumentParser()
ap.add_argument("--nhom", required=True, help="ma nhom, vi du NH01")
a = ap.parse_args()
root_name = f"doan-{DE_TAI}-{a.nhom}"
out = ROOT.parent / f"{a.nhom}_{DE_TAI}.zip"


def skip(p: Path) -> bool:
    rel = p.relative_to(ROOT)
    if any(part in EXCLUDE_DIRS for part in rel.parts):
        return True
    s = rel.as_posix()
    return any(fnmatch.fnmatch(s, g) or fnmatch.fnmatch(p.name, g) for g in EXCLUDE_GLOBS)


files = [p for p in sorted(ROOT.rglob("*")) if p.is_file() and not skip(p)]
if out.exists():
    out.unlink()
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in files:
        z.write(p, f"{root_name}/{p.relative_to(ROOT).as_posix()}")

size = out.stat().st_size
print(f"{out}  ({size/1e6:.2f} MB, {len(files)} tep)")
for p in sorted(files, key=lambda q: q.stat().st_size, reverse=True)[:5]:
    print(f"  {p.stat().st_size/1e6:8.3f} MB  {p.relative_to(ROOT).as_posix()}")
if size > LIMIT:
    print("LOI: vuot 100 MB - xem 5 tep lon nhat o tren va loai bo.")
    sys.exit(1)
print("OK: duoi 100 MB.")
