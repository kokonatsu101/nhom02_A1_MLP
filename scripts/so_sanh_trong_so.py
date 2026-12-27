"""So sánh sai số logits của FP16, BF16, INT8 trong cùng điều kiện: chỉ làm tròn trọng số.

    python scripts/so_sanh_trong_so.py --config config.yaml

Trong kết quả chính, FP16 và BF16 chạy cả mô hình ở định dạng đó (ảnh vào, bias, activation
đều bị làm tròn), còn INT8 chỉ làm tròn trọng số. Ở đây cả ba được xử lý giống nhau:
    1. Làm tròn ba ma trận trọng số net.1, net.3, net.5 sang định dạng cần xét.
    2. Đổi trọng số đã làm tròn về FP32.
    3. Suy luận hoàn toàn bằng FP32 trên cùng 10.000 ảnh test; bias giữ nguyên FP32.
Mốc so sánh là logits FP32 tính ngay trong lần chạy này. Không đo thời gian.

"""
import argparse
import copy
import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import common as C  # noqa: E402
from src import tv2_int8 as T2  # noqa: E402

TENSORS = ("net.1.weight", "net.3.weight", "net.5.weight")
COT = ["dinh_dang", "acc_pct", "l2_logits", "l2_tuong_doi", "du_doan_giong_fp32_pct",
       "l2_tuong_doi_trong_so", "n_anh"]


def lam_tron_int8(w: torch.Tensor) -> torch.Tensor:
    """INT8 đối xứng per-tensor, s = max|W|/127, dùng lại hàm của src/tv2_int8.py."""
    q, s = T2.luong_tu_hoa(w)
    return T2.giai_luong_tu(q, s)


LAM_TRON = {
    "FP32": lambda w: w.clone(),
    "FP16": lambda w: w.half().float(),
    "BF16": lambda w: w.bfloat16().float(),
    "INT8": lam_tron_int8,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    cfg = C.load_config(ap.parse_args().config)
    C.setup(cfg)

    goc = C.load_fp32_model(cfg)
    sd_goc = goc.state_dict()
    x, y = C.load_test_set(cfg)

    rows, ref = [], None
    for ten, lam_tron in LAM_TRON.items():
        sd = copy.deepcopy(sd_goc)
        for t in TENSORS:
            sd[t] = lam_tron(sd_goc[t])
        mo_hinh = copy.deepcopy(goc)
        mo_hinh.load_state_dict(sd)
        if any(p.dtype != torch.float32 for p in mo_hinh.parameters()):
            raise RuntimeError(f"{ten}: mô hình phải ở FP32 khi suy luận")

        kq = C.evaluate(mo_hinh, x, y, batch_size=cfg["eval"]["batch_size"],
                        repeats=1, warmup_batches=0)
        if ref is None:                       # FP32 chạy đầu tiên, làm mốc
            ref = kq["logits"]
        ss = C.error_metrics(kq["logits"], ref)

        lech = sum(float(((sd[t].double() - sd_goc[t].double()) ** 2).sum()) for t in TENSORS)
        goc2 = sum(float((sd_goc[t].double() ** 2).sum()) for t in TENSORS)
        rows.append({
            "dinh_dang": ten,
            "acc_pct": kq["acc"],
            "l2_logits": ss["l2"],
            "l2_tuong_doi": ss["l2"] / float(np.linalg.norm(ref.astype(np.float64))),
            "du_doan_giong_fp32_pct": ss["top1_agree"],
            "l2_tuong_doi_trong_so": (lech / goc2) ** 0.5,
            "n_anh": len(y),
        })

    out = C.resolve(cfg["paths"]["results_dir"]) / "so_sanh_trong_so.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COT)
        w.writeheader()
        for r in rows:
            w.writerow({k: format(v, ".10g") if isinstance(v, float) else v for k, v in r.items()})

    print(f"{'':6}{'Accuracy':>10}{'L2 logits':>12}{'L2 tuong doi':>15}{'Giong FP32':>12}")
    for r in rows:
        print(f"{r['dinh_dang']:6}{r['acc_pct']:9.2f}%{r['l2_logits']:12.4f}"
              f"{r['l2_tuong_doi']:15.3e}{r['du_doan_giong_fp32_pct']:11.2f}%")
    print(f"Da ghi results/{out.name}")


if __name__ == "__main__":
    main()
