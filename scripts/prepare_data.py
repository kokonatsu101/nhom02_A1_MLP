"""Chuan bi CIFAR-10 trong data/. Uu tien dung tep da co (khong can mang); chi tai khi thieu.

  python scripts/prepare_data.py --train                 # (can cho huan luyen)
  python scripts/prepare_data.py --train --insecure      # neu tai bi loi chung chi SSL
  python scripts/prepare_data.py --train --archive <duong_dan_tar.gz>   # dung tep tai tay o cho khac
"""
import argparse
import ssl
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_cifar as X

ap = argparse.ArgumentParser()
ap.add_argument("--train", action="store_true", help="can ca tap train (de huan luyen)")
ap.add_argument("--insecure", action="store_true", help="bo kiem tra chung chi SSL khi tai")
ap.add_argument("--archive", type=Path, default=None, help="tep cifar-10-python.tar.gz tai tay")
args = ap.parse_args()

if X.ensure(need_train=args.train, archive=args.archive):
    print("Da co san du lieu trong data/cifar-10-batches-py - KHONG tai lai.")
else:
    print("Chua co tep local -> thu tai ve (can mang)...")
    if args.insecure:
        ssl._create_default_https_context = ssl._create_unverified_context
    import torchvision
    from src import common as C
    root = str(C.resolve(C.load_config()["paths"]["data_dir"]))
    torchvision.datasets.CIFAR10(root=root, train=False, download=True)
    if args.train:
        torchvision.datasets.CIFAR10(root=root, train=True, download=True)

# Kiem tra cuoi: torchvision doc duoc (kiem MD5 tung tep) - khong tai gi
import torchvision
from src import common as C
root = str(C.resolve(C.load_config()["paths"]["data_dir"]))
te = torchvision.datasets.CIFAR10(root=root, train=False, download=False)
print("Tap test:", len(te), "anh")
if args.train:
    print("Tap train:", len(torchvision.datasets.CIFAR10(root=root, train=True, download=False)), "anh")
print("Xong. Nguon/giay phep o data/README.md.")
