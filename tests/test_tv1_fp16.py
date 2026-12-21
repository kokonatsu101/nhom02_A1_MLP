import pytest
import torch
from torch import nn

import numpy as np

from src import tv1_fp16 as T
from src.tv1_fp16 import (
    FP16_OVERFLOW_AT,
    FP16_SUBNORMAL_HALF_STEP,
    FP16_U,
    bisect_alpha,
    cast_error_split,
    convert_to_fp16,
    save_fp16_checkpoint,
    verify_checkpoint,
    scaled_weight,
    make_scaled_model,
    find_weight_boundary,
    predict_logits_overflow_alpha,
    predict_weight_overflow_alpha,
)


def small_model():
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Linear(4, 3),
        nn.ReLU(),
        nn.Linear(3, 2),
    ).eval()


def test_conversion_preserves_fp32_source():
    source = small_model()
    before = {
        name: tensor.clone()
        for name, tensor in source.state_dict().items()
    }

    converted = convert_to_fp16(source)

    assert converted is not source
    assert not converted.training

    for name, tensor in source.state_dict().items():
        assert tensor.dtype == torch.float32
        assert torch.equal(tensor, before[name])

    for name, tensor in converted.state_dict().items():
        assert tensor.dtype == torch.float16
        assert torch.equal(tensor, before[name].half())


def test_save_and_reload(tmp_path):
    source = small_model()
    converted = convert_to_fp16(source)
    path = tmp_path / "mlp_fp16.pt"

    size = save_fp16_checkpoint(converted, path)

    assert path.exists()
    assert size == path.stat().st_size
    assert size > 0
    assert verify_checkpoint(path, source) == 4

    state = torch.load(path, map_location="cpu", weights_only=True)
    restored = small_model().half().eval()
    restored.load_state_dict(state, strict=True)

    for name, tensor in restored.state_dict().items():
        assert torch.equal(tensor, converted.state_dict()[name])


def test_reject_nonfinite_checkpoint(tmp_path):
    model = small_model().half()

    with torch.no_grad():
        model[0].weight[0, 0] = float("inf")

    with pytest.raises(ValueError, match="Inf/NaN"):
        save_fp16_checkpoint(model, tmp_path / "bad.pt")


def test_scaling_does_not_modify_source_or_accumulate():
    base = small_model()
    before = {
        name: tensor.clone()
        for name, tensor in base.state_dict().items()
    }

    a = make_scaled_model(base, "0.weight", 2.0)
    b = make_scaled_model(base, "0.weight", 3.0)

    assert torch.equal(
        a[0].weight, scaled_weight(before["0.weight"], 2.0)
    )
    assert torch.equal(
        b[0].weight, scaled_weight(before["0.weight"], 3.0)
    )

    # Các tensor không được chọn phải giữ nguyên.
    for name, tensor in a.state_dict().items():
        if name != "0.weight":
            assert torch.equal(tensor, before[name])

    for name, tensor in base.state_dict().items():
        assert torch.equal(tensor, before[name])


def test_weight_boundary_has_finite_and_nonfinite_sides():
    weight = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float32)
    result = find_weight_boundary(
        weight,
        steps=50,
        relative_tolerance=1e-6,
    )

    lo = result["alpha_last_finite"]
    hi = result["alpha_first_nonfinite"]

    assert lo < hi
    assert torch.isfinite(scaled_weight(weight, lo).half()).all().item()
    assert not torch.isfinite(
        scaled_weight(weight, hi).half()
    ).all().item()
    assert result["relative_interval_width"] <= 1e-6


def test_zero_tensor_has_no_scaling_overflow_boundary():
    with pytest.raises(ValueError, match="toàn 0"):
        find_weight_boundary(
            torch.zeros(4, dtype=torch.float32),
            steps=40,
            relative_tolerance=1e-6,
        )


def test_overflow_threshold_is_65520():
    """Tham số định dạng: 65504 là số hữu hạn lớn nhất, từ 65520 thành Inf."""
    below = torch.tensor([65519.99], dtype=torch.float32).half()
    at = torch.tensor([FP16_OVERFLOW_AT], dtype=torch.float32).half()
    assert below.item() == 65504.0
    assert torch.isinf(at).all()


def test_cast_error_split_hand_case():
    """Ca tính tay: 1 phần tử cắt biên, 2 dưới chuẩn (1 về 0), 2 làm tròn."""
    t = torch.tensor([70000.0, 1e-6, 1e-9, 1.0, 1.0 + 2.0 ** -12])
    s = cast_error_split(t)
    assert s["n_cat_bien"] == 1
    assert s["n_tran_duoi"] == 2
    assert s["n_tran_duoi_ve_0"] == 1
    assert s["n_lam_tron"] == 2
    # 1 + 2^-12 nằm giữa 1 và 1 + 2^-10, làm tròn về 1: sai số 2^-12.
    assert s["l2_lam_tron"] == pytest.approx(2.0 ** -12, rel=1e-6)


def test_rounding_error_bounded_by_unit_roundoff():
    """Tính chất: trong dải chuẩn, sai số tương đối <= u = 2^-11;
    vùng dưới chuẩn, sai số tuyệt đối <= 2^-25."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(100_000, generator=g) * 10.0 ** torch.randint(
        -9, 5, (100_000,), generator=g
    ).float()
    s = cast_error_split(x)
    assert s["n_cat_bien"] == 0
    assert s["max_rel_lam_tron"] <= FP16_U
    assert s["max_abs_tran_duoi"] <= FP16_SUBNORMAL_HALF_STEP


def test_weight_prediction_inside_bisection_interval():
    weight = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float32)
    result = find_weight_boundary(weight, steps=60, relative_tolerance=1e-9)
    assert predict_weight_overflow_alpha(weight) == pytest.approx(32760.0)
    # Khớp tới sai số làm tròn FP32 của phép nhân alpha * W.
    assert result["du_bao_khop"]


def test_bisect_alpha_finds_known_threshold():
    result = bisect_alpha(lambda a: a < 123.456, 1.0, 1000.0, 80, 1e-9)
    assert result["alpha_last_finite"] < 123.456 <= result["alpha_first_nonfinite"]
    with pytest.raises(ValueError):
        bisect_alpha(lambda a: True, 1.0, 2.0, 10, 1e-3)


def test_logits_prediction_hand_case():
    """logit = alpha*z + b. z=[100,-50], b=[20,10]:
    phần tử 1: (65520-20)/100 = 655; phần tử 2: (65520+10)/50 = 1310.6."""
    logits = np.array([[120.0, -40.0]])
    bias = np.array([20.0, 10.0])
    assert predict_logits_overflow_alpha(logits, bias) == pytest.approx(655.0)


def test_dieu_kien_may_khong_doc_duoc_co_thi_ghi_none(monkeypatch):
    """Không đọc được /proc/cpuinfo (vd Windows) -> cờ CPU là None, không phải False."""
    import builtins
    mo_goc = builtins.open

    def mo_gia(path, *a, **k):
        if str(path) == "/proc/cpuinfo":
            raise OSError("khong co")
        return mo_goc(path, *a, **k)
    monkeypatch.setattr(builtins, "open", mo_gia)
    d = T.dieu_kien_may()
    assert d["cpu_co_avx512_fp16"] is None and d["cpu_co_f16c"] is None
    assert "torch_cpu_capability" in d


def test_kiem_tra_sha_fp32_bao_loi_khi_checkpoint_doi(tmp_path, monkeypatch):
    p = tmp_path / "mlp_fp32.pt"
    p.write_bytes(b"goc")
    monkeypatch.setattr(T.C, "resolve", lambda rel: p)
    cfg = {"model": {"fp32_checkpoint": "models/mlp_fp32.pt"}}
    sha = T.C.sha256_file(p)
    T.kiem_tra_sha_fp32(cfg, sha)            # không đổi -> không lỗi
    p.write_bytes(b"da sua")
    with pytest.raises(RuntimeError):
        T.kiem_tra_sha_fp32(cfg, sha)


def test_do_doc_log_log_tinh_tay():
    """t = 2e-3 * N chính xác -> độ dốc 1 (hàm chung C.loglog_slope mà TV1 dùng)."""
    pts = [{"n": n, "times": [2e-3 * n] * 3} for n in (625, 1250, 2500, 5000, 10000)]
    fit = T.C.loglog_slope(pts)
    assert fit["do_doc"] == pytest.approx(1.0, abs=1e-9)
