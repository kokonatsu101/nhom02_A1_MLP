"""Kiểm thử các hàm đo dùng chung (T3, T4) trong src/common.py."""
import numpy as np
import pytest
import torch

from src import common as C


def test_do_doc_hoi_quy_tinh_tay():
    """t = 2 * N^1.5 chính xác -> độ dốc 1,5, khoảng tin cậy co về một điểm."""
    pts = [{"n": n, "times": [2.0 * n ** 1.5] * 3} for n in (10, 100, 1000, 10000)]
    fit = C.loglog_slope(pts)
    assert fit["do_doc"] == pytest.approx(1.5, abs=1e-9)
    assert fit["ci_thap"] == pytest.approx(1.5, abs=1e-6)
    assert fit["ci_cao"] == pytest.approx(1.5, abs=1e-6)
    assert fit["so_diem"] == 12


def test_khoang_tin_cay_do_doc_chua_gia_tri_that():
    """Tính chất: thêm nhiễu nhân vào t = N^1 thì CI95 vẫn chứa 1."""
    rng = np.random.default_rng(0)
    pts = [{"n": n, "times": list(n * np.exp(0.05 * rng.normal(size=5)))}
           for n in (250, 500, 1000, 2000, 4000)]
    fit = C.loglog_slope(pts)
    assert fit["ci_thap"] < 1.0 < fit["ci_cao"]


def test_bootstrap_hieu_accuracy_tinh_tay():
    """10 ảnh: a đúng 7, b đúng 5 -> hiệu 20 pp; đếm đúng số ảnh đổi; xác định theo seed."""
    y = np.zeros(10, dtype=int)
    a = np.array([0] * 7 + [1] * 3)
    b = np.array([0] * 5 + [1] * 5)
    r1 = C.paired_bootstrap_acc_diff(a, b, y, n_boot=500, seed=0)
    r2 = C.paired_bootstrap_acc_diff(a, b, y, n_boot=500, seed=0)
    assert r1["hieu_pp"] == pytest.approx(20.0)
    assert r1["so_anh_a_dung_b_sai"] == 2 and r1["so_anh_a_sai_b_dung"] == 0
    assert r1 == r2
    assert r1["ci_thap_pp"] <= 20.0 <= r1["ci_cao_pp"]


def test_flop_mlp():
    m = C.build_model()
    assert C.matmul_flops_per_image(m) == 2 * (3072 * 1024 + 1024 * 512 + 512 * 10)


def test_time_scaling_tra_du_kich_co():
    torch.manual_seed(0)
    m = C.build_model().eval()
    x = torch.randn(64, 3, 32, 32)
    pts = C.time_scaling(m, x, sizes=(8, 16, 32, 64), repeats=2, batch_size=16, warmup_batches=1)
    assert [p["n"] for p in pts] == [8, 16, 32, 64]
    assert all(len(p["times"]) == 2 and p["time_median"] > 0 for p in pts)
    with pytest.raises(ValueError):
        C.time_scaling(m, x, sizes=(8, 128))
