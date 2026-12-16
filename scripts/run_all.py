"""Diem vao duy nhat: python scripts/run_all.py --config config.yaml

Quy uoc moi module phuong an: co ham run(cfg) -> list[dict] (dung common.make_row).
Them module cua ban vao STEPS; module chua ton tai se duoc bo qua kem canh bao.
"""
import argparse
import importlib
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import common as C

STEPS = ["src.baseline",      # Buoc 1: moc FP32 
         "src.tv1_fp16",
         "src.tv2_int8",
         "src.tv3_bf16"]

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
args = ap.parse_args()
cfg = C.load_config(args.config)

rows = []
for name in STEPS:
    if importlib.util.find_spec(name) is None:
        print(f"[run_all] BO QUA {name}: chua co module")
        continue
    rows += importlib.import_module(name).run(cfg)

C.write_csv(C.resolve(cfg["paths"]["results_dir"]) / "ket_qua.csv", rows)
print(f"[run_all] da ghi {len(rows)} dong vao results/ket_qua.csv")
