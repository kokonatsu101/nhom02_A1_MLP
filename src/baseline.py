"""BUOC 1 - Baseline FP32: moc doi chung cho ca nhom.

Chay chinh thuc :  python -m src.baseline            (bat buoc du 10.000 anh, logits [10000,10])
Chay thu/go loi :  python -m src.baseline --debug    (cho phep n_test nho, ghi vao results/debug/)
Sinh ra (chinh thuc):
  results/y_fp32.npy          logits y_FP32 [10000,10]
  results/baseline_fp32.json  acc, loss, hash checkpoint/logits/nhan, cau hinh du lieu
Cac module tv1/tv2/tv3 dung load_reference(cfg) - ham nay KIEM TRA baseline con khop truoc khi tra ve.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform

import numpy as np
import torch

from . import common as C

N_OFFICIAL = 10_000


def _sha(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _data_cfg(cfg: dict) -> dict:
    return {"n_test": cfg["data"]["n_test"], "mean": cfg["data"]["mean"],
            "std": cfg["data"]["std"], "num_classes": cfg["model"]["num_classes"],
            "arch": cfg["model"]["arch"], "hidden": cfg["model"].get("hidden")}


def run(cfg: dict, debug: bool = False) -> list[dict]:
    """Giao dien chung cua moi module: run(cfg) -> list dong ket_qua."""
    C.setup(cfg)
    ev = cfg["eval"]
    nc = cfg["model"]["num_classes"]
    model = C.load_fp32_model(cfg)
    x, y = C.load_test_set(cfg)
    if not debug and (len(x) != N_OFFICIAL or len(y) != N_OFFICIAL):
        raise ValueError(f"Baseline chinh thuc phai dung du {N_OFFICIAL} anh test CIFAR-10 "
                         f"(dang co {len(x)}). Dung --debug neu chi go loi.")
    res = C.evaluate(model, x, y, batch_size=ev["batch_size"],
                     repeats=ev["repeats"], warmup_batches=ev["warmup_batches"])
    if res["logits"].shape != (len(y), nc):
        raise ValueError(f"Logits phai co shape {(len(y), nc)}, nhan {res['logits'].shape}")
    if res["n_nonfinite"] != 0:
        raise RuntimeError("Baseline FP32 co gia tri khong huu han - mo hinh/du lieu loi.")

    out_dir = C.resolve(cfg["paths"]["results_dir"])
    if debug:
        out_dir = out_dir / "debug"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "y_fp32.npy", res["logits"])
    ckpt = C.resolve(cfg["model"]["fp32_checkpoint"])
    meta = {
        "official": not debug,
        "n_images": int(len(y)),
        "logits_shape": list(res["logits"].shape),
        "accuracy_pct": res["acc"],
        "cross_entropy_loss": res["loss"],
        "logits_sha256": _sha(res["logits"]),
        "labels_sha256": _sha(y.numpy()),
        "checkpoint_sha256": C.sha256_file(ckpt),
        "data_cfg": _data_cfg(cfg),
        # Logits FP32 lệch nhẹ giữa các phiên bản PyTorch/CPU (thứ tự cộng trong BLAS),
        # nên ghi lại môi trường đã sinh ra baseline.
        "moi_truong": {"torch": torch.__version__, "numpy": np.__version__,
                       "python": platform.python_version(), "cpu": platform.processor(),
                       "he_dieu_hanh": platform.platform(),
                       "num_threads": cfg["eval"]["num_threads"]},
    }
    (out_dir / "baseline_fp32.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    size = C.file_size(ckpt)
    row = C.make_row(
        "FP32", ev["batch_size"], 0.0, res["time_median"], size,
        C.note(nguoi_phu_trach=cfg["baseline_owner"], acc_pct=res["acc"], loss=res["loss"],
               time_std=res["time_std"], repeats=ev["repeats"], seed=cfg["seed"],
               nhiem_vu="doi_chung_sai_so=0"))
    print(f"[baseline{' DEBUG' if debug else ''}] FP32: acc={res['acc']:.2f}%  "
          f"loss={res['loss']:.4f}  time={res['time_median']:.2f}s  size={size/1e6:.1f}MB")
    return [row]


def load_reference(cfg: dict):
    """Tra ve (x, y, y_fp32). Tu choi neu baseline da cu/khong khop voi cau hinh va checkpoint hien tai."""
    out_dir = C.resolve(cfg["paths"]["results_dir"])
    ref_path, meta_path = out_dir / "y_fp32.npy", out_dir / "baseline_fp32.json"
    if not ref_path.exists() or not meta_path.exists():
        raise FileNotFoundError("Chua co baseline - chay `python -m src.baseline` truoc.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not meta.get("official"):
        raise RuntimeError("Baseline hien tai la ban --debug; chay lai baseline chinh thuc.")

    ref = np.load(ref_path)
    x, y = C.load_test_set(cfg)
    nc = cfg["model"]["num_classes"]
    problems = []
    if ref.shape != (len(y), nc):
        problems.append(f"shape logits {ref.shape} != {(len(y), nc)}")
    if _sha(ref) != meta["logits_sha256"]:
        problems.append("hash logits khong khop metadata (y_fp32.npy bi doi?)")
    if C.sha256_file(C.resolve(cfg["model"]["fp32_checkpoint"])) != meta["checkpoint_sha256"]:
        problems.append("checkpoint FP32 da thay doi ke tu khi tao baseline")
    if _sha(y.numpy()) != meta["labels_sha256"]:
        problems.append("nhan/thu tu du lieu khong khop luc tao baseline")
    if meta["data_cfg"] != _data_cfg(cfg):
        problems.append("cau hinh du lieu (n_test/mean/std/num_classes) khac luc tao baseline")
    if problems:
        raise RuntimeError("Baseline khong con hop le: " + "; ".join(problems)
                           + ". Chay lai `python -m src.baseline`.")
    return x, y, ref


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    rows = run(cfg, debug=a.debug)
    d = C.resolve(cfg["paths"]["results_dir"]) / ("debug" if a.debug else "")
    C.write_csv(d / "ket_qua_baseline.csv", rows)
