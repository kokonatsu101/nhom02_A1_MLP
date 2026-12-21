"""Diem vao duy nhat: python scripts/run_all.py --config config.yaml

Chay: Buoc 1 (baseline FP32) + Buoc 3 cua TV1/TV2/TV3 + do bac do phuc tap (T4) cua ca 3
(khoi chung do_phuc_tap trong config.yaml) + Buoc 4 cua TV1 (250 anh, nhanh).
KHONG chay phan dai cua Buoc 4 (TV2 --mode outlier, TV3 --mode can_thiep):
dung scripts/run_buoc4_dai.py, ket qua da luu nop kem (de muc 5.2).

Quy uoc moi module phuong an: co ham run(cfg) -> list[dict] (dung common.make_row).
Module chua ton tai se duoc bo qua kem canh bao.
"""
import argparse
import importlib
import importlib.util
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import common as C

STEPS = ["src.baseline",      # Buoc 1: moc FP32
         "src.tv1_fp16",      # Buoc 3 + T4 + Buoc 4 (include_in_run_all)
         "src.tv2_int8",      # Buoc 3
         "src.tv3_bf16"]      # Buoc 3

# Do bac do phuc tap (T4) cua TV2/TV3 nam o ham rieng; TV1 da do trong run().
DO_PHUC_TAP = {"src.tv2_int8": "run_do_phuc_tap",
               "src.tv3_bf16": "run_do_phuc_tap"}


def _dong_hop_le(rows) -> list[dict]:
    """Chi nhan dong co du 7 cot chung (common.make_row)."""
    return [r for r in rows or [] if isinstance(r, dict) and set(C.CSV_COLUMNS) <= set(r)]


ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
args = ap.parse_args()
cfg = C.load_config(args.config)

t_bat_dau = time.perf_counter()
rows, thoi_gian = [], {}
for name in STEPS:
    if importlib.util.find_spec(name) is None:
        print(f"[run_all] BO QUA {name}: chua co module")
        continue
    mod = importlib.import_module(name)
    t0 = time.perf_counter()
    rows += mod.run(cfg)
    thoi_gian[name] = time.perf_counter() - t0

    ham = DO_PHUC_TAP.get(name)
    if ham and "do_phuc_tap" in cfg:
        if not hasattr(mod, ham):
            print(f"[run_all] BO QUA do phuc tap {name}: chua co ham {ham}")
            continue
        t0 = time.perf_counter()
        rows += _dong_hop_le(getattr(mod, ham)(cfg))
        thoi_gian[name + ".do_phuc_tap"] = time.perf_counter() - t0

C.write_csv(C.resolve(cfg["paths"]["results_dir"]) / "ket_qua.csv", rows)
for k, v in thoi_gian.items():
    print(f"[run_all] {k}: {v:.1f} s")
print(f"[run_all] da ghi {len(rows)} dong vao results/ket_qua.csv; "
      f"tong thoi gian {time.perf_counter() - t_bat_dau:.1f} s")
