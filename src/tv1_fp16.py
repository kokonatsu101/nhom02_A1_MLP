"""TV1 — MLP FP16: chuyển/lưu, đo cơ bản và khảo sát tràn.

Bước 3:
    python -m src.tv1_fp16 --mode basic

Bước 4:
    python -m src.tv1_fp16 --mode overflow

run(cfg) được run_all.py gọi: luôn chạy Bước 3 (kèm khoảng tin cậy của hiệu
accuracy và đo bậc độ phức tạp theo khối chung do_phuc_tap); chạy thêm Bước 4 khi
tv1.overflow.include_in_run_all = true (Bước 4 chỉ dùng 250 ảnh nên nhanh).
Không huấn luyện lại.

Tham số định dạng FP16 (IEEE 754 binary16) dùng để giải thích mọi kết luận:
    1 bit dấu, 5 bit mũ, 10 bit phần định trị (11 bit có nghĩa).
    Giá trị hữu hạn lớn nhất 65504; |x| >= 65520 làm tròn thành Inf.
    Số chuẩn nhỏ nhất 2^-14; dưới mức này là số dưới chuẩn (subnormal).
    epsilon = 2^-10, đơn vị làm tròn u = 2^-11.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import baseline as B
from . import common as C


# ---------------------------- tham số định dạng FP16

_FI = torch.finfo(torch.float16)
FP16_MAX = float(_FI.max)                    # 65504
FP16_TINY = float(_FI.tiny)                  # 2^-14, số chuẩn nhỏ nhất
FP16_EPS = float(_FI.eps)                    # 2^-10
FP16_U = FP16_EPS / 2.0                      # 2^-11, đơn vị làm tròn
# Nửa khoảng cách giữa 65504 và số kế tiếp (2^16) là 2^4 = 16:
# mọi |x| >= 65504 + 16 đều làm tròn thành Inf (làm tròn gần nhất, chẵn).
FP16_OVERFLOW_AT = FP16_MAX + 2.0 ** (15 - 11)   # 65520
# Sai số tuyệt đối lớn nhất của vùng dưới chuẩn: nửa bước 2^-24.
FP16_SUBNORMAL_HALF_STEP = 2.0 ** -25


def format_params() -> dict:
    return {
        "bits_dau": 1, "bits_mu": 5, "bits_dinh_tri": 10,
        "max_finite": FP16_MAX, "overflow_at": FP16_OVERFLOW_AT,
        "min_normal": FP16_TINY, "eps": FP16_EPS, "unit_roundoff": FP16_U,
    }


# ---------------------------- checkpoint và tiện ích

def convert_to_fp16(model_fp32: nn.Module) -> nn.Module:
    return copy.deepcopy(model_fp32).half().eval()


def save_fp16_checkpoint(model_fp16: nn.Module, path: Path) -> int:
    """Chỉ lưu checkpoint điều kiện thường, không chấp nhận Inf/NaN."""
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        name: tensor.detach().cpu()
        for name, tensor in model_fp16.state_dict().items()
    }

    for name, tensor in state.items():
        if tensor.is_floating_point():
            if tensor.dtype != torch.float16:
                raise TypeError(f"{name}: dtype không phải FP16.")
            if not torch.isfinite(tensor).all().item():
                raise ValueError(f"{name}: có Inf/NaN.")

    temp = path.with_name(path.name + ".tmp")
    torch.save(state, temp)
    temp.replace(path)
    return C.file_size(path)


def verify_checkpoint(path: Path, model_fp32: nn.Module) -> int:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    source = model_fp32.state_dict()

    if set(saved) != set(source):
        raise RuntimeError("Tên tensor không khớp mô hình gốc.")

    count = 0
    for name, original in source.items():
        original = original.detach().cpu()
        expected = original.half() if original.is_floating_point() else original
        actual = saved[name]

        if actual.dtype != expected.dtype or actual.shape != expected.shape:
            raise RuntimeError(f"{name}: dtype hoặc shape không đúng.")
        if not torch.equal(actual, expected):
            raise RuntimeError(f"{name}: không khớp phép chuyển từ FP32.")

        if actual.is_floating_point():
            count += 1
            if not torch.isfinite(actual).all().item():
                raise RuntimeError(f"{name}: có Inf/NaN.")
    return count


def json_safe(value):
    """NaN/Inf được ghi thành null, không sửa số liệu thành 0."""
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, content: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(
        json.dumps(
            json_safe(content),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    temp.replace(path)


def check_cpu(cfg):
    if cfg["eval"].get("device", "cpu") != "cpu":
        raise ValueError("Phiên bản này chỉ đo trên CPU.")


def _ten_cpu_windows() -> str:
    """Tên CPU trên Windows (không có /proc/cpuinfo), đọc từ registry."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
    except Exception:
        return ""


def dieu_kien_may() -> dict:
    """Cấu hình máy đo. Cờ CPU chỉ đọc được từ /proc/cpuinfo (Linux);
    không đọc được thì ghi None (không phải False)."""
    model_name, flags = "", None
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            txt = f.read()
        model_name = next((l.split(":", 1)[1].strip() for l in txt.splitlines()
                           if l.startswith("model name")), "")
        dong = next((l.split(":", 1)[1] for l in txt.splitlines()
                     if l.startswith("flags")), None)
        if dong is not None:
            flags = set(dong.split())
    except OSError:
        pass
    if not model_name and platform.system() == "Windows":
        model_name = _ten_cpu_windows()
    try:
        cap = torch.backends.cpu.get_cpu_capability()
    except Exception:
        cap = None

    def co(ten):
        return None if flags is None else (ten in flags)

    return {
        "cpu": model_name or platform.processor(),
        "so_cpu_logic": os.cpu_count(),
        "he_dieu_hanh": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cpu_co_avx512_fp16": co("avx512_fp16"),
        "cpu_co_f16c": co("f16c"),
        "torch_cpu_capability": cap,
        "torch_num_threads": torch.get_num_threads(),
        "ghi_chu_may": "Cờ CPU = None nghĩa là không đọc được (vd Windows), không phải CPU không có. "
                       "torch_cpu_capability là mức tập lệnh PyTorch dùng.",
    }


def kiem_tra_sha_fp32(cfg, sha_truoc: str) -> None:
    """Kiểm tra lại checkpoint FP32 không bị thay đổi trong lúc chạy."""
    if C.sha256_file(C.resolve(cfg["model"]["fp32_checkpoint"])) != sha_truoc:
        raise RuntimeError("Checkpoint FP32 bị thay đổi trong lúc chạy!")


def load_reference(cfg):
    x, y, ref = B.load_reference(cfg)
    shape = (10_000, cfg["model"]["num_classes"])

    if len(x) != 10_000 or len(y) != 10_000 or ref.shape != shape:
        raise ValueError("Cần bộ baseline đầy đủ 10.000 ảnh.")
    if ref.dtype != np.float32 or not np.isfinite(ref).all():
        raise ValueError("Logits FP32 phải là float32 và hữu hạn.")

    root = C.resolve(cfg["paths"]["results_dir"])
    meta = json.loads(
        (root / "baseline_fp32.json").read_text(encoding="utf-8")
    )
    checkpoint_sha = C.sha256_file(
        C.resolve(cfg["model"]["fp32_checkpoint"])
    )
    if checkpoint_sha != meta["checkpoint_sha256"]:
        raise RuntimeError("Checkpoint FP32 không khớp baseline.")
    if hashlib.sha256(ref.tobytes()).hexdigest() != meta["logits_sha256"]:
        raise RuntimeError("Hash logits FP32 không khớp.")

    return x, y, ref, checkpoint_sha


def error_if_valid(a, b):
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return {
            "l2": None,
            "mse": None,
            "cosine": None,
            "top1_agree": None,
        }
    return C.error_metrics(a, b)


# ---------------------------- tách nguồn sai số khi ép kiểu

def cast_error_split(tensor: torch.Tensor) -> dict:
    """Tách sai số ép FP32 -> FP16 của một tensor thành ba nguồn (tính bằng FP64).

    cat_bien : |x| >= 65520, phần tử thành Inf. Sai số vô hạn nên chỉ đếm.
    tran_duoi: 0 < |x| < 2^-14, phần tử thành số dưới chuẩn hoặc 0;
               sai số tuyệt đối <= 2^-25 nhưng sai số tương đối có thể > u.
    lam_tron : phần tử trong dải chuẩn; sai số tương đối <= u = 2^-11.
    """
    x = tensor.detach().double().flatten()
    h = tensor.detach().float().half().double().flatten()
    a = x.abs()
    over = a >= FP16_OVERFLOW_AT
    under = (a > 0) & (a < FP16_TINY)
    normal = (a >= FP16_TINY) & ~over
    d = h - x

    rel = d[normal].abs() / a[normal]
    return {
        "n": int(x.numel()),
        "n_cat_bien": int(over.sum().item()),
        "n_tran_duoi": int(under.sum().item()),
        "n_tran_duoi_ve_0": int((under & (h == 0)).sum().item()),
        "n_lam_tron": int(normal.sum().item()),
        "l2_lam_tron": float(d[normal].norm().item()),
        "l2_tran_duoi": float(d[under].norm().item()),
        "max_rel_lam_tron": float(rel.max().item()) if rel.numel() else 0.0,
        "max_abs_tran_duoi": (
            float(d[under].abs().max().item()) if under.any() else 0.0
        ),
    }


def model_cast_errors(model_fp32: nn.Module) -> dict:
    """cast_error_split cho mọi tensor dấu phẩy động và tổng cả mô hình."""
    per_tensor = {
        name: cast_error_split(t)
        for name, t in model_fp32.state_dict().items()
        if t.is_floating_point()
    }
    total = {
        key: sum(v[key] for v in per_tensor.values())
        for key in ("n", "n_cat_bien", "n_tran_duoi",
                    "n_tran_duoi_ve_0", "n_lam_tron")
    }
    total["l2_lam_tron"] = math.sqrt(
        sum(v["l2_lam_tron"] ** 2 for v in per_tensor.values())
    )
    total["l2_tran_duoi"] = math.sqrt(
        sum(v["l2_tran_duoi"] ** 2 for v in per_tensor.values())
    )
    total["max_rel_lam_tron"] = max(
        v["max_rel_lam_tron"] for v in per_tensor.values()
    )
    return {"tong": total, "theo_tensor": per_tensor}


def bisect_alpha(is_finite, lo: float, hi: float,
                 steps: int, relative_tolerance: float) -> dict:
    """Chia đôi trên alpha: is_finite(lo) đúng, is_finite(hi) sai.

    Trả về khoảng [lo, hi] sau khi hẹp tới relative_tolerance hoặc hết steps.
    Giả định chuyển tiếp đơn điệu giữa lo và hi; kết quả là MỘT điểm
    chuyển tiếp, không chứng minh là duy nhất.
    """
    if steps <= 0 or relative_tolerance <= 0:
        raise ValueError("steps và relative_tolerance phải dương.")
    if not lo < hi:
        raise ValueError("Cần lo < hi.")
    if not is_finite(lo) or is_finite(hi):
        raise ValueError("Cần is_finite(lo) đúng và is_finite(hi) sai.")
    iterations = 0
    for _ in range(steps):
        if (hi - lo) / hi <= relative_tolerance:
            break
        mid = (lo + hi) / 2.0
        if is_finite(mid):
            lo = mid
        else:
            hi = mid
        iterations += 1
    return {
        "alpha_last_finite": lo,
        "alpha_first_nonfinite": hi,
        "relative_interval_width": (hi - lo) / hi,
        "iterations": iterations,
        "requested_relative_tolerance": relative_tolerance,
    }


def predict_weight_overflow_alpha(weight: torch.Tensor) -> float:
    """Dự báo từ tham số định dạng: alpha* = 65520 / max|W|."""
    return FP16_OVERFLOW_AT / float(weight.detach().abs().max().item())


def predict_logits_overflow_alpha(logits_fp32: np.ndarray,
                                  bias: np.ndarray) -> float:
    """Dự báo alpha nhỏ nhất làm một logit vượt 65520.

    Lớp cuối: logit = alpha * z + b với z = logit_FP32(alpha=1) - b.
    Với từng phần tử: |alpha z + b| = 65520  =>
    alpha = (65520 - sign(z) * b) / |z|. Lấy nhỏ nhất.
    Dự báo dựa trên FP32 nên chỉ gần đúng với phép tính FP16 thật.
    """
    out = logits_fp32.astype(np.float64)
    b = bias.astype(np.float64).reshape(1, -1)
    z = out - b
    nz = z != 0
    alpha = (FP16_OVERFLOW_AT - np.sign(z) * b) / np.where(nz, np.abs(z), 1)
    alpha = np.where(nz & (alpha > 0), alpha, np.inf)
    return float(alpha.min())


# ---------------------------- Bước 3

def run(cfg: dict) -> list[dict]:
    """10.000 ảnh, 5 lần lặp; không tự chạy thí nghiệm tràn."""
    check_cpu(cfg)
    C.setup(cfg)
    ev = cfg["eval"]

    if int(ev["repeats"]) != 5:
        raise ValueError("Bước 3 yêu cầu eval.repeats = 5.")

    print("[TV1] Nạp baseline...", flush=True)
    x, y, ref, source_sha = load_reference(cfg)
    root = C.resolve(cfg["paths"]["results_dir"])

    ref_tensor = torch.from_numpy(ref)
    ref_acc = (
        (ref_tensor.argmax(1) == y).float().mean().item() * 100.0
    )
    ref_loss = F.cross_entropy(ref_tensor, y).item()

    model32 = C.load_fp32_model(cfg)
    model16 = convert_to_fp16(model32)
    path = C.resolve(cfg["paths"]["models_dir"]) / "mlp_fp16.pt"

    if path.resolve() == C.resolve(
        cfg["model"]["fp32_checkpoint"]
    ).resolve():
        raise ValueError("Không được ghi đè checkpoint FP32.")

    size = save_fp16_checkpoint(model16, path)
    verify_checkpoint(path, model32)
    model32_for_cast = model32

    fp16_sha = C.sha256_file(path)
    path.with_suffix(".sha256").write_text(
        f"{fp16_sha}  {path.name}\n", encoding="utf-8"
    )

    summary_path = root / "fp16_summary.json"
    write_json(summary_path, {
        "complete": False,
        "status": "running",
        "note": "CSV/logits cũ, nếu có, không đại diện cho lượt đang chạy.",
    })

    print(
        "[TV1] Đo 10.000 ảnh, 5 lần lặp. "
        "Kết quả in sau khi hoàn tất.",
        flush=True,
    )
    res = C.evaluate(
        model16, x, y,
        input_dtype=torch.float16,
        batch_size=ev["batch_size"],
        repeats=ev["repeats"],
        warmup_batches=ev["warmup_batches"],
    )

    if res["n_nonfinite"] or not math.isfinite(res["loss"]):
        raise RuntimeError("Kết quả FP16 điều kiện thường không hữu hạn.")
    if res["logits"].shape != ref.shape or len(res["times"]) != 5:
        raise RuntimeError("Shape logits hoặc số lần đo không đúng.")

    err = C.error_metrics(res["logits"], ref)
    drop = ref_acc - res["acc"]
    cast = model_cast_errors(model32_for_cast)
    ct = cast["tong"]

    # T3: khoảng tin cậy bootstrap ghép cặp cho hiệu accuracy FP16 - FP32.
    bc = cfg["tv1"].get("bat_dinh", {})
    ci = C.paired_bootstrap_acc_diff(
        res["logits"].argmax(1), ref.argmax(1), y.numpy(),
        n_boot=int(bc.get("n_boot", 2000)), seed=int(cfg["seed"]),
        conf=float(bc.get("do_tin_cay", 0.95)),
    )

    row = C.make_row(
        "FP16", ev["batch_size"], err["l2"],
        res["time_median"], size,
        C.note(
            nguoi_phu_trach=cfg["baseline_owner"],
            n_images=len(y),
            acc_pct=res["acc"],
            loss=res["loss"],
            accuracy_drop_pp=drop,
            mse=err["mse"],
            cosine=err["cosine"],
            top1_agree=err["top1_agree"],
            seed=cfg["seed"],
            repeats=ev["repeats"],
            nonfinite=res["n_nonfinite"],
            time_statistic="median",
            time_std=res["time_std"],
            time_std_ddof=0,
            ep_kieu_cat_bien=ct["n_cat_bien"],
            ep_kieu_tran_duoi=ct["n_tran_duoi"],
            ep_kieu_ve_0=ct["n_tran_duoi_ve_0"],
            ep_kieu_l2_lam_tron=ct["l2_lam_tron"],
            ep_kieu_l2_tran_duoi=ct["l2_tran_duoi"],
            ep_kieu_max_rel_lam_tron=ct["max_rel_lam_tron"],
            acc_hieu_pp=ci["hieu_pp"],
            acc_hieu_ci95=f"[{ci['ci_thap_pp']:.4f};{ci['ci_cao_pp']:.4f}]",
        ),
    )

    summary = {
        "complete": True,
        "experiment": "MLP_FP16_basic",
        "owner": str(cfg["baseline_owner"]),
        "n_images": len(y),
        "logits_shape": list(res["logits"].shape),
        "seed": cfg["seed"],
        "device": "cpu",
        "torch_version": str(torch.__version__),
        "may": dieu_kien_may(),
        "hidden": cfg["model"]["hidden"],
        "batch_size": ev["batch_size"],
        "num_threads": ev["num_threads"],
        "warmup_batches": ev["warmup_batches"],
        "repeats": ev["repeats"],
        "logits_source": "first_timed_repeat",
        "fp32_accuracy_pct": ref_acc,
        "fp32_loss": ref_loss,
        "accuracy_pct": res["acc"],
        "loss": res["loss"],
        "accuracy_drop_pp": drop,
        "l2": err["l2"],
        "mse": err["mse"],
        "cosine": err["cosine"],
        "top1_agree_pct": err["top1_agree"],
        "n_nonfinite_logits": res["n_nonfinite"],
        "times_s": res["times"],
        "time_median_s": res["time_median"],
        "time_std_s": res["time_std"],
        "time_std_ddof": 0,
        "size_bytes": size,
        "checkpoint_fp32_sha256": source_sha,
        "checkpoint_fp16_sha256": fp16_sha,
        "reference_logits_sha256": hashlib.sha256(ref.tobytes()).hexdigest(),
        "fp16_logits_sha256": hashlib.sha256(
            res["logits"].tobytes()
        ).hexdigest(),
        "format_fp16": format_params(),
        "sai_so_ep_kieu_trong_so": cast,
        "khoang_tin_cay_hieu_accuracy_fp16_tru_fp32": ci,
    }

    np.save(root / "y_fp16.npy", res["logits"])
    C.write_csv(root / "ket_qua_fp16.csv", [row])
    write_json(summary_path, summary)

    for i, seconds in enumerate(res["times"], 1):
        print(f"[TV1] Lượt {i}/5: {seconds:.4f}s")
    print(
        f"[TV1] acc={res['acc']:.4f}% loss={res['loss']:.6f} "
        f"L2={err['l2']:.6g} time_median={res['time_median']:.4f}s"
    )
    print(
        f"[TV1] Ép trọng số: cắt biên={ct['n_cat_bien']}, "
        f"dưới chuẩn={ct['n_tran_duoi']} (về 0: {ct['n_tran_duoi_ve_0']}), "
        f"max sai số tương đối làm tròn={ct['max_rel_lam_tron']:.3g} "
        f"(u={FP16_U:.3g})"
    )
    print(
        f"[TV1] Hiệu accuracy FP16 - FP32 = {ci['hieu_pp']:+.4f} pp, "
        f"CI95 [{ci['ci_thap_pp']:+.4f}; {ci['ci_cao_pp']:+.4f}] "
        f"({ci['so_anh_a_dung_b_sai']} ảnh FP16 đúng/FP32 sai, "
        f"{ci['so_anh_a_sai_b_dung']} ảnh ngược lại)"
    )
    rows = [row]
    if "do_phuc_tap" in cfg:
        rows += run_complexity(cfg, model32_for_cast, model16, x)
    kiem_tra_sha_fp32(cfg, source_sha)
    if cfg["tv1"]["overflow"].get("include_in_run_all", False):
        rows += run_overflow(cfg)
    return rows


# ---------------------------- T4: bậc độ phức tạp theo số ảnh

def run_complexity(cfg, model32: nn.Module, model16: nn.Module,
                   x: torch.Tensor) -> list[dict]:
    """Đo thời gian FP16 và FP32 (cùng máy, cùng tiến trình) ở nhiều số ảnh N.

    Lý thuyết: mỗi ảnh tốn cùng một số phép toán (mô hình cố định), nên
    thời gian ∝ N, độ dốc log-log = 1. Độ dốc đo được < 1 ở N nhỏ cho thấy
    chi phí cố định (gọi hàm, cấp phát) chưa bị khấu hao.
    """
    dc = cfg["do_phuc_tap"]                     # khối chung cho cả 3 phương án
    ev = cfg["eval"]
    sizes = [int(n) for n in dc["kich_co_n"]]
    if len(sizes) < 4:
        raise ValueError("Đề yêu cầu ít nhất 4 kích cỡ để ước lượng bậc.")
    flop1 = C.matmul_flops_per_image(model32)
    root = C.resolve(cfg["paths"]["results_dir"])
    rows, out = [], {"sizes": sizes, "repeats": int(dc["repeats"]),
                     "flop_nhan_cong_moi_anh": flop1,
                     "bac_ly_thuyet_theo_N": 1.0, "may": dieu_kien_may(),
                     "ket_qua": {}}
    for ten, model, dtype in (("FP32", model32, torch.float32),
                              ("FP16", model16, torch.float16)):
        pts = C.time_scaling(model, x, dtype, sizes, int(dc["repeats"]),
                             ev["batch_size"], ev["warmup_batches"])
        fit = C.loglog_slope(pts, float(dc.get("do_tin_cay", 0.95)))
        out["ket_qua"][ten] = {"diem": pts, "hoi_quy": fit}
        for pt in pts:
            rows.append(C.make_row(
                ten, pt["n"], "", pt["time_median"], "",
                C.note(nguoi_phu_trach=cfg["baseline_owner"],
                       thi_nghiem="do_phuc_tap_theo_so_anh",
                       vai_tro="doi_chung_cung_may" if ten == "FP32" else "phuong_an",
                       repeats=dc["repeats"], batch_size=ev["batch_size"],
                       gflop_moi_giay=flop1 * pt["n"] / pt["time_median"] / 1e9,
                       do_doc=fit["do_doc"],
                       do_doc_ci=f"[{fit['ci_thap']:.4f};{fit['ci_cao']:.4f}]"),
            ))
        print(f"[TV1] Độ phức tạp {ten}: độ dốc log-log = {fit['do_doc']:.3f} "
              f"CI95 [{fit['ci_thap']:.3f}; {fit['ci_cao']:.3f}] (lý thuyết 1)",
              flush=True)
    C.write_csv(root / "fp16_do_phuc_tap.csv", rows)
    write_json(root / "fp16_do_phuc_tap.json", out)
    return rows


# ---------------------------- Bước 4: hàm can thiệp

def scaled_weight(weight: torch.Tensor, alpha: float) -> torch.Tensor:
    """Định nghĩa phép can thiệp: nhân FP64, làm tròn về FP32.

    Sau đó mới chuyển FP16 để khảo sát ảnh hưởng biểu diễn.
    """
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha phải dương và hữu hạn.")
    return (weight.detach().double() * float(alpha)).float()


def make_scaled_model(
    base: nn.Module, tensor_name: str, alpha: float
) -> nn.Module:
    """Luôn tạo từ mô hình gốc, không nhân cộng dồn."""
    result = copy.deepcopy(base).eval()
    parameters = dict(result.named_parameters())

    if tensor_name not in parameters:
        raise ValueError(f"Không tìm thấy parameter: {tensor_name}")

    with torch.no_grad():
        changed = scaled_weight(parameters[tensor_name], alpha)
        parameters[tensor_name].copy_(changed)

    return result


def find_weight_boundary(
    weight: torch.Tensor, steps: int, relative_tolerance: float
) -> dict:
    """Tìm khoảng alpha gây tràn khi chuyển trọng số FP32 -> FP16.

    Không cần suy luận hoặc ảnh. Kèm dự báo 65520 / max|W| để đối chiếu.
    """
    if not torch.isfinite(weight).all().item():
        raise ValueError("Trọng số gốc chứa Inf/NaN.")
    if not torch.isfinite(weight.half()).all().item():
        raise ValueError("Trọng số gốc đã tràn khi chuyển FP16.")

    max_abs = float(weight.abs().max().item())
    if max_abs == 0:
        raise ValueError("Tensor toàn 0 không thể gây tràn bằng nhân tỷ lệ.")

    def finite(alpha):
        candidate = scaled_weight(weight, alpha).half()
        return bool(torch.isfinite(candidate).all().item())

    hi = max(2.0, 2.0 * FP16_MAX / max_abs)
    if finite(hi):
        raise RuntimeError("Chưa tìm được cận trên gây tràn.")

    result = bisect_alpha(finite, 1.0, hi, steps, relative_tolerance)
    lo, hi = result["alpha_last_finite"], result["alpha_first_nonfinite"]
    predicted = predict_weight_overflow_alpha(weight)
    result.update({
        "original_max_abs": max_abs,
        "max_abs_fp32_at_lo": float(
            scaled_weight(weight, lo).abs().max().item()
        ),
        "max_abs_fp32_at_hi": float(
            scaled_weight(weight, hi).abs().max().item()
        ),
        "alpha_du_bao": predicted,
        "du_bao_nam_trong_khoang": bool(lo <= predicted <= hi),
        # Phép nhân được làm tròn về FP32 trước khi ép FP16, nên dự báo
        # chỉ chính xác tới sai số tương đối cỡ u_FP32 = 2^-24.
        "lech_tuong_doi_du_bao": (predicted - (lo + hi) / 2) / ((lo + hi) / 2),
        "du_bao_khop": bool(
            abs(predicted - (lo + hi) / 2) / ((lo + hi) / 2)
            <= result["relative_interval_width"] + 2.0 ** -23
        ),
    })
    return result


def nonfinite_counts(tensor: torch.Tensor) -> dict:
    return {
        "inf": int(torch.isinf(tensor).sum().item()),
        "nan": int(torch.isnan(tensor).sum().item()),
        "total": int((~torch.isfinite(tensor)).sum().item()),
    }


# ---------------------------- Bước 4: chạy khảo sát

def shared_intervention(cfg) -> tuple[str, int]:
    """Tensor và số ảnh của thí nghiệm alpha * W, dùng chung với TV3.

    Ưu tiên khối chung cfg["can_thiep"] (TV3 cũng đọc khối này). Nếu
    tv1.overflow còn khai báo riêng mà khác khối chung thì báo lỗi, để
    FP16 và BF16 không bao giờ chạy trên hai điều kiện khác nhau.
    """
    oc = cfg["tv1"]["overflow"]
    shared = cfg.get("can_thiep")
    if shared is None:
        return oc["tensor_name"], int(oc["n_images"])
    tensors = list(shared["tensors"])
    if len(tensors) != 1:
        raise ValueError("TV1 khảo sát đúng một tensor; can_thiep.tensors "
                         f"đang có {tensors}.")
    name, n = tensors[0], int(shared["n_anh"])
    if "tensor_name" in oc and oc["tensor_name"] != name:
        raise ValueError(f"tv1.overflow.tensor_name={oc['tensor_name']} "
                         f"khác can_thiep.tensors={name}.")
    if "n_images" in oc and int(oc["n_images"]) != n:
        raise ValueError(f"tv1.overflow.n_images={oc['n_images']} "
                         f"khác can_thiep.n_anh={n}.")
    return name, n


@torch.inference_mode()
def forward_logits(model: nn.Module, x: torch.Tensor, dtype,
                   batch_size: int) -> np.ndarray:
    """Suy luận không bấm giờ; trả logits float32 để kiểm tra hữu hạn."""
    xc = x.to(dtype)
    out = torch.cat([
        model(xc[i:i + batch_size]) for i in range(0, len(xc), batch_size)
    ])
    return out.float().cpu().numpy()


def run_overflow(cfg) -> list[dict]:
    """Bước 4: nhân một tensor trọng số với alpha, so FP16 với FP32 cùng can thiệp.

    Hai ngưỡng được tìm bằng chia đôi và đối chiếu với dự báo từ tham số FP16:
      1. Trọng số tràn khi ép kiểu:  dự báo 65520 / max|W|.
      2. Logits tràn khi suy luận:    dự báo từ |alpha z + b| = 65520.
    """
    check_cpu(cfg)
    C.setup(cfg)

    oc = cfg["tv1"]["overflow"]
    bs = int(cfg["eval"]["batch_size"])
    name, n = shared_intervention(cfg)
    if not 1 <= n <= 10_000:
        raise ValueError("overflow.n_images phải trong khoảng 1..10000.")
    if int(oc["repeats"]) <= 0 or int(oc["warmup_batches"]) < 0:
        raise ValueError("Cấu hình lặp/warmup không hợp lệ.")
    steps = int(oc["bisect_steps"])
    tol = float(oc["relative_tolerance"])

    x, y, _, source_sha = load_reference(cfg)
    x, y = x[:n], y[:n]

    base = C.load_fp32_model(cfg)
    parameters = dict(base.named_parameters())
    if name not in parameters:
        raise ValueError(
            f"Không có {name}. Các parameter: {list(parameters)}"
        )
    original = parameters[name].detach().clone()

    # --- 1. Ngưỡng tràn trọng số (không cần ảnh)
    boundary = find_weight_boundary(original, steps, tol)
    lo = boundary["alpha_last_finite"]
    hi = boundary["alpha_first_nonfinite"]

    # --- 2. Dự báo ngưỡng tràn logits (chỉ áp dụng cho lớp Linear cuối)
    bias_name = name.rsplit(".", 1)[0] + ".bias"
    logits_pred = None
    if name == _last_linear_weight(base) and bias_name in parameters:
        logits1 = forward_logits(base, x, torch.float32, bs)
        logits_pred = predict_logits_overflow_alpha(
            logits1, parameters[bias_name].detach().numpy()
        )

    def logits16_finite(alpha: float) -> bool:
        m16 = convert_to_fp16(make_scaled_model(base, name, alpha))
        return bool(np.isfinite(forward_logits(m16, x, torch.float16, bs)).all())

    out = C.resolve(cfg["paths"]["results_dir"]) / "fp16_overflow"
    out.mkdir(parents=True, exist_ok=True)

    report = {
        "complete": False,
        "experiment": "MLP_FP16_weight_scaling",
        "owner": str(cfg["baseline_owner"]),
        "checkpoint_fp32_sha256": source_sha,
        "seed": cfg["seed"],
        "tensor_name": name,
        "n_images": n,
        "selection": f"first_{n}_test_images",
        "batch_size": bs,
        "num_threads": cfg["eval"]["num_threads"],
        "torch_version": str(torch.__version__),
        "may": dieu_kien_may(),
        "format_fp16": format_params(),
        "scaling_rule": "float64 multiplication, then cast to float32",
        "comparison": "FP16 versus FP32 with identical intervention",
        "weight_boundary": boundary,
        "logits_boundary": None,
        "first_observed_logits_transition": None,
        "trials": [],
    }
    write_json(out / "summary.json", report)

    print(f"[Overflow] Tensor: {name}; khảo sát {n} ảnh đầu.", flush=True)
    print(
        f"[Overflow] Trọng số FP16 hữu hạn tại alpha={lo:.10g}; "
        f"không hữu hạn tại alpha={hi:.10g}; "
        f"dự báo 65520/max|W|={boundary['alpha_du_bao']:.10g}.",
        flush=True,
    )

    def trial(alpha: float) -> tuple[dict, dict]:
        model32 = make_scaled_model(base, name, alpha)
        model16 = convert_to_fp16(model32)
        weight32 = dict(model32.named_parameters())[name].detach()
        weight16 = dict(model16.named_parameters())[name].detach()
        wcounts = nonfinite_counts(weight16)
        split = cast_error_split(weight32)

        # Đánh giá FP32 chịu cùng can thiệp, không dùng y_FP32 nguyên bản.
        res32 = C.evaluate(
            model32, x, y, input_dtype=torch.float32, batch_size=bs,
            repeats=oc["repeats"], warmup_batches=oc["warmup_batches"],
        )
        res16 = C.evaluate(
            model16, x, y, input_dtype=torch.float16, batch_size=bs,
            repeats=oc["repeats"], warmup_batches=oc["warmup_batches"],
        )
        l32 = nonfinite_counts(torch.from_numpy(res32["logits"]))
        l16 = nonfinite_counts(torch.from_numpy(res16["logits"]))
        valid32 = l32["total"] == 0
        valid16 = l16["total"] == 0
        err = error_if_valid(res16["logits"], res32["logits"])
        rel_l2 = None
        if err["l2"] is not None:
            ref_norm = float(np.linalg.norm(res32["logits"].astype(np.float64)))
            rel_l2 = err["l2"] / ref_norm if ref_norm > 0 else None

        record = {
            "alpha": alpha,
            "max_abs_weight_fp32": float(weight32.abs().max().item()),
            "max_abs_weight_fp16": float(weight16.abs().max().item()),
            "max_abs_logits_fp32": (
                float(np.abs(res32["logits"]).max()) if valid32 else None
            ),
            "weight_fp16_nonfinite": wcounts,
            "ep_kieu_trong_so": split,
            "logits_fp32_nonfinite": l32,
            "logits_fp16_nonfinite": l16,
            "accuracy_fp32_pct": res32["acc"] if valid32 else None,
            "accuracy_fp16_pct": res16["acc"] if valid16 else None,
            "loss_fp32": res32["loss"] if valid32 else None,
            "loss_fp16": res16["loss"] if valid16 else None,
            "l2_vs_modified_fp32": err["l2"],
            "l2_rel_vs_modified_fp32": rel_l2,
            "mse_vs_modified_fp32": err["mse"],
            "cosine_vs_modified_fp32": err["cosine"],
            "top1_agree_pct": err["top1_agree"],
            "fp32_reference_valid": valid32,
        }
        row = C.make_row(
            "FP16_overflow",
            alpha,                                    # kich_co = đại lượng quét
            err["l2"] if err["l2"] is not None else "",
            "",
            "",
            C.note(
                nguoi_phu_trach=cfg["baseline_owner"],
                tensor=name,
                n_images=n,
                batch_size=bs,
                selection="first_n_test_images",
                weight_nonfinite=wcounts["total"],
                logits_fp32_nonfinite=l32["total"],
                logits_fp16_nonfinite=l16["total"],
                l2_rel=rel_l2 if rel_l2 is not None else "undefined",
                acc_fp32_pct=res32["acc"] if valid32 else "undefined",
                acc_fp16_pct=res16["acc"] if valid16 else "undefined",
                doi_chung="FP32_cung_can_thiep",
                time_not_benchmarked=True,
                checkpoint_not_saved=True,
            ),
        )
        print(
            f"  alpha={alpha:.10g}: trọng số Inf/NaN={wcounts['total']}; "
            f"logits FP32 Inf/NaN={l32['total']}; "
            f"logits FP16 Inf/NaN={l16['total']}; L2={err['l2']}",
            flush=True,
        )
        return record, row

    # --- 3. Lưới alpha cố định
    scales = {1.0, lo, hi}
    scales.update(float(a) for a in oc["scales"])
    scales.update(hi * float(f) for f in oc["near_boundary_factors"])
    if any(not math.isfinite(a) or a < 1 for a in scales):
        raise ValueError("Các alpha khảo sát phải hữu hạn và >= 1.")

    results = {}
    for index, alpha in enumerate(sorted(scales), 1):
        print(f"[Overflow] {index}/{len(scales)}: alpha={alpha:.10g}", flush=True)
        results[alpha] = trial(alpha)

    # Khoảng chuyển tiếp thô giữa các mức lưới đã khảo sát.
    previous = None
    for alpha in sorted(results):
        finite16 = results[alpha][0]["logits_fp16_nonfinite"]["total"] == 0
        if previous is not None and previous[1] and not finite16:
            report["first_observed_logits_transition"] = {
                "last_sampled_finite_alpha": previous[0],
                "first_sampled_nonfinite_alpha": alpha,
                "fp32_reference_valid_at_upper":
                    results[alpha][0]["fp32_reference_valid"],
                "note": "Khoảng thô giữa các mức lưới đã khảo sát.",
            }
            break
        previous = (alpha, finite16)

    # --- 4. Chia đôi ngưỡng tràn logits trong khoảng thô
    coarse = report["first_observed_logits_transition"]
    if coarse is not None:
        lb = bisect_alpha(
            logits16_finite,
            coarse["last_sampled_finite_alpha"],
            coarse["first_sampled_nonfinite_alpha"],
            steps, tol,
        )
        lb["alpha_du_bao"] = logits_pred
        if logits_pred is not None:
            lb["du_bao_nam_trong_khoang"] = bool(
                lb["alpha_last_finite"] <= logits_pred
                <= lb["alpha_first_nonfinite"]
            )
            mid = (lb["alpha_last_finite"] + lb["alpha_first_nonfinite"]) / 2
            lb["lech_tuong_doi_du_bao"] = (logits_pred - mid) / mid
        lb["ty_le_nguong_trong_so_tren_nguong_logits"] = (
            lo / lb["alpha_first_nonfinite"]
        )
        lb["note"] = (
            f"Chia đôi trên {n} ảnh đầu, giả định chuyển tiếp đơn điệu; "
            "không khẳng định là ngưỡng duy nhất."
        )
        report["logits_boundary"] = lb
        print(
            f"[Overflow] Logits FP16 hữu hạn tại alpha="
            f"{lb['alpha_last_finite']:.10g}; không hữu hạn tại "
            f"{lb['alpha_first_nonfinite']:.10g}; dự báo={logits_pred}",
            flush=True,
        )
        for alpha in (lb["alpha_last_finite"], lb["alpha_first_nonfinite"]):
            if alpha not in results:
                results[alpha] = trial(alpha)

    report["trials"] = [results[a][0] for a in sorted(results)]
    rows = [results[a][1] for a in sorted(results)]
    kiem_tra_sha_fp32(cfg, source_sha)
    report["complete"] = True
    C.write_csv(out / "ket_qua_overflow.csv", rows)
    write_json(out / "summary.json", report)

    print(f"[Overflow] Hoàn tất khảo sát trên {n} ảnh.")
    print(f"[Overflow] Kết quả: {out}")
    return rows


def _last_linear_weight(model: nn.Module) -> str | None:
    """Tên trọng số của lớp Linear cuối (ví dụ net.5.weight)."""
    last = None
    for mod_name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            last = f"{mod_name}.weight"
    return last


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--mode",
        choices=["basic", "overflow"],
        default="basic",
    )
    args = parser.parse_args()

    cfg = C.load_config(args.config)
    if args.mode == "basic":
        run(cfg)
    else:
        run_overflow(cfg)
