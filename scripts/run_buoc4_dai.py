"""Các phần chạy lâu của Bước 4, TÁCH KHỎI run_all.py theo mục 5.2 của đề.

    python scripts/run_buoc4_dai.py --config config.yaml

Chạy lần lượt:
    TV2 - chèn ngoại lai INT8 trên 10.000 ảnh  (src.tv2_int8 --mode outlier)
    TV3 - nhân alpha*W cho BF16/FP16, 396 mức   (src.tv3_bf16 --mode can_thiep)
Bước 4 của TV1 (FP16, 250 ảnh, ~1 phút) đã nằm trong run_all.py.
Thời gian chạy từng phần được in ra và ghi vào results/buoc4_dai_thoi_gian.json;
chép con số đó vào README.md (đề yêu cầu ghi thời gian chạy của phần tách riêng).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import common as C  # noqa: E402
from src import tv2_int8, tv3_bf16  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--chi", choices=["tv2", "tv3"], help="chỉ chạy một phần")
args = ap.parse_args()
cfg = C.load_config(args.config)

phan = [("tv2_ngoai_lai", tv2_int8.run_ngoai_lai), ("tv3_can_thiep", tv3_bf16.run_can_thiep)]
if args.chi:
    phan = [p for p in phan if p[0].startswith(args.chi)]

thoi_gian = {}
for ten, ham in phan:
    t0 = time.perf_counter()
    ham(cfg)
    thoi_gian[ten] = time.perf_counter() - t0
    print(f"[buoc4_dai] {ten}: {thoi_gian[ten]:.1f} s", flush=True)

out = C.resolve(cfg["paths"]["results_dir"]) / "buoc4_dai_thoi_gian.json"
out.write_text(json.dumps(thoi_gian, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"[buoc4_dai] da ghi {out}")
