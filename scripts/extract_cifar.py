"""Giai nen CIFAR-10 TU TEP DA TAI TAY, khong can mang, khong dung torchvision.

  python scripts/extract_cifar.py                      # tu tim tep .tar.gz trong data/
  python scripts/extract_cifar.py --archive "C:/Users/ASUS/Downloads/cifar-10-python.tar.gz"
Ket qua mong doi: data/cifar-10-batches-py/ co batches.meta, data_batch_1..5, test_batch.
"""
import argparse
import shutil
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FOLDER = "cifar-10-batches-py"
TEST_FILES = ["batches.meta", "test_batch"]
TRAIN_FILES = [f"data_batch_{i}" for i in range(1, 6)]


def complete(need_train: bool) -> bool:
    d = DATA / FOLDER
    names = TEST_FILES + (TRAIN_FILES if need_train else [])
    return all((d / n).is_file() for n in names)


def find_archives() -> list[Path]:
    cands = []
    for base in (DATA, ROOT):
        if base.is_dir():
            for p in base.iterdir():
                if p.is_file() and "cifar" in p.name.lower() and \
                        (p.suffix in {".gz", ".tgz", ".tar"} or ".tar" in p.name.lower()):
                    cands.append(p)
    return cands


def relocate_folder():
    """Neu da giai nen nham cho (vd data/data/cifar-10-batches-py) thi dua ve data/cifar-10-batches-py."""
    target = DATA / FOLDER
    if target.exists():
        return
    for p in DATA.rglob(FOLDER):
        if p.is_dir():
            print(f"Thay thu muc o {p} -> chuyen ve {target}")
            shutil.move(str(p), str(target))
            return


def extract(archive: Path):
    print("Giai nen:", archive, f"({archive.stat().st_size/1e6:.1f} MB)")
    try:
        with tarfile.open(archive, "r:*") as t:
            try:
                t.extractall(DATA, filter="data")
            except TypeError:                      # Python cu khong co tham so filter
                t.extractall(DATA)
    except (tarfile.TarError, EOFError, OSError) as e:
        sys.exit(f"LOI: tep khong giai nen duoc ({e}). Tep tai ve co the bi hong/thieu - hay tai lai "
                 f"(kich thuoc dung khoang 170 MB).")


def ensure(need_train: bool = True, archive: Path | None = None) -> bool:
    """True neu data/cifar-10-batches-py da day du sau khi chay."""
    DATA.mkdir(exist_ok=True)
    relocate_folder()
    if complete(need_train):
        return True
    for a in ([archive] if archive else find_archives()):
        extract(a)
        relocate_folder()
        if complete(need_train):
            return True
    return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, default=None)
    ap.add_argument("--test-only", action="store_true", help="chi can tap test")
    a = ap.parse_args()
    ok = ensure(need_train=not a.test_only, archive=a.archive)
    if ok:
        print("OK: data/cifar-10-batches-py day du.")
    else:
        print("CHUA DU. Noi dung data/ hien tai:")
        for p in sorted(DATA.rglob("*"))[:40]:
            print("  ", p.relative_to(ROOT))
        sys.exit("Khong tim thay tep CIFAR-10 hop le. Dung --archive <duong_dan_tep_tar.gz>.")
