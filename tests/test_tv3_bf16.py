"""Kiem thu TV3 (24110043) - BF16. Khong can du lieu CIFAR-10 hay checkpoint that."""
import numpy as np
import pytest
import torch

from src import common as C
from src import tv3_bf16 as T


def _mlp():
    torch.manual_seed(0)
    return C.build_model().eval()


def test_tham_so_dinh_dang_bf16_fp16():
    """Gia tri tinh tay: BF16 p=8, eps=2^-7, max=(2-2^-7)*2^127; FP16 max=65504, nguong Inf=65520."""
    b = T.thong_tin_dinh_dang(torch.bfloat16)
    assert b["p"] == 8 and b["eps"] == 2.0 ** -7 and b["u"] == 2.0 ** -8
    assert b["max"] == pytest.approx((2 - 2 ** -7) * 2.0 ** 127)
    assert b["tiny"] == pytest.approx(2.0 ** -126)
    h = T.thong_tin_dinh_dang(torch.float16)
    assert h["max"] == 65504.0 and h["nguong_inf"] == 65520.0


def test_lam_tron_bf16_truong_hop_nho():
    """1 + 2^-8 nam giua 1 va 1+2^-7 -> lam tron ve chan (1); 1 + 3*2^-8 -> 1 + 2^-6.
    Gia tri FP16 bieu dien duoc 1 + 2^-8 chinh xac nhung BF16 thi khong."""
    x = torch.tensor([1 + 2 ** -8, 1 + 3 * 2 ** -8, 1 + 2 ** -7], dtype=torch.float32)
    assert x.to(torch.bfloat16).float().tolist() == [1.0, 1 + 2 ** -6, 1 + 2 ** -7]
    assert x[0].to(torch.float16).float().item() == 1 + 2 ** -8


def test_chuyen_bf16_la_ban_sao_va_dung_dtype():
    m32 = _mlp()
    w_truoc = m32.net[1].weight.clone()
    m16 = T.chuyen_bf16(m32)
    T.kiem_tra_dtype(m16, torch.bfloat16)
    T.kiem_tra_dtype(m32, torch.float32)          # ban goc KHONG bi doi
    assert torch.equal(m32.net[1].weight, w_truoc)
    with pytest.raises(TypeError):
        T.kiem_tra_dtype(m32, torch.bfloat16)


def test_luu_nap_checkpoint_giu_dtype(tmp_path):
    m16 = T.chuyen_bf16(_mlp())
    p = tmp_path / "mlp_bf16.pt"
    size = T.luu_checkpoint(m16, p)
    assert size == p.stat().st_size and size > 0
    raw = torch.load(p, map_location="cpu", weights_only=True)
    assert all(v.dtype == torch.bfloat16 for v in raw.values())
    m2 = T.nap_checkpoint(p)
    for (k, a), (_, b) in zip(m16.state_dict().items(), m2.state_dict().items()):
        assert torch.equal(a, b), k
    # dung luong ~ 2 byte/tham so + phan pickle nho
    n = sum(v.numel() for v in raw.values())
    assert 2 * n < size < 2 * n + 20_000


def test_tu_choi_ghi_de_fp32(tmp_path):
    p = tmp_path / "mlp_fp32.pt"
    with pytest.raises(ValueError):
        T.luu_checkpoint(T.chuyen_bf16(_mlp()), p, fp32_path=p)


def test_nap_checkpoint_sai_dtype_bao_loi(tmp_path):
    p = tmp_path / "x.pt"
    torch.save(_mlp().state_dict(), p)            # FP32
    with pytest.raises(TypeError):
        T.nap_checkpoint(p)


def test_huu_han_dieu_kien_thuong():
    m16 = T.chuyen_bf16(_mlp())
    x = torch.randn(32, 3, 32, 32)
    y = torch.randint(0, 10, (32,))
    r = C.evaluate(m16, x, y, input_dtype=torch.bfloat16, batch_size=8, repeats=1, warmup_batches=0)
    assert r["n_nonfinite"] == 0 and r["logits"].dtype == np.float32


def test_tach_sai_so_cat_bien_va_lam_tron():
    """Truong hop tinh tay cho FP16: 1e5 > 65504 -> Inf (cat bien bao hoa = 1e5-65504);
    1e-6 < 2^-14 -> duoi tran; 1+2^-12 -> lam tron ve 1 (sai so 2^-12)."""
    w = torch.tensor([1e5, 1e-6, 1 + 2 ** -12], dtype=torch.float32)
    s = T.tach_sai_so_tensor(w, torch.float16)
    assert s["n_tran_inf"] == 1
    assert s["e_cat_bien"] == pytest.approx(1e5 - 65504, rel=1e-6)
    assert s["n_duoi_chuan"] == 1
    assert s["e_lam_tron"] == pytest.approx(2 ** -12, rel=1e-6)
    b = T.tach_sai_so_tensor(w, torch.bfloat16)    # BF16: khong tran, khong duoi tran
    assert b["n_tran_inf"] == 0 and b["e_cat_bien"] == 0 and b["n_duoi_chuan"] == 0
    assert b["max_sai_so_tuong_doi_phan_tu"] <= 2 ** -8


def test_bf16_tran_o_bien_tren_fp32():
    """Tinh chat: gia tri FP32 >= (2-2^-8)*2^127 huu han trong FP32 nhung thanh Inf o BF16."""
    v = torch.tensor([3.3962e38, 3.39e38], dtype=torch.float32)
    q = v.to(torch.bfloat16)
    assert torch.isfinite(v).all()
    assert torch.isinf(q[0]) and torch.isfinite(q[1])


def test_nhan_alpha_khong_tao_nan():
    """alpha > max FP32: 0*alpha phai la 0 (khong NaN), phan tu khac 0 thanh Inf."""
    w = torch.tensor([0.0, 1.0, -1e-30])
    r = T.nhan_fp32(w, 1e39)
    assert r[0] == 0 and torch.isinf(r[1]) and r[2] == pytest.approx(-1e9)
    assert not torch.isnan(r).any()


def test_luoi_alpha_chung():
    g = T.luoi_alpha([{"k_min": 0, "k_max": 2, "buoc": 1}, {"k_min": 1, "k_max": 1.5, "buoc": 0.5}])
    assert g == pytest.approx([1, 10, 10 ** 1.5, 100])


def test_nhan_alpha_khong_cong_don():
    """Moi muc alpha bat dau tu mo hinh goc: nhan 2 lan voi alpha=10 van chi gap 10."""
    m = _mlp()
    m1 = T.mo_hinh_nhan_alpha(m, "net.5.weight", 10.0)
    m2 = T.mo_hinh_nhan_alpha(m, "net.5.weight", 10.0)
    assert torch.equal(m1.net[5].weight, m2.net[5].weight)
    assert torch.allclose(m1.net[5].weight, 10 * m.net[5].weight)
    assert torch.equal(m1.net[3].weight, m.net[3].weight)


def test_luoi_chung_chua_cac_muc_tv1():
    """Luoi chung trong config.yaml -> can_thiep chua du cac muc scales cua TV1 (1, 10, 100, 1000)."""
    cfg = C.load_config()
    g = T.luoi_alpha(cfg["can_thiep"]["luoi_alpha"])
    for a in (1.0, 10.0, 100.0, 1000.0):
        assert any(abs(x - a) <= 1e-9 * a for x in g)
    assert g == sorted(g) and len(g) == len(set(g))


def test_dieu_kien_may_khong_doan_co_cpu(monkeypatch):
    """Khong doc duoc /proc/cpuinfo (vi du Windows) -> co lenh CPU la None, khong phai False."""
    def _loi(*a, **k):
        raise OSError("khong co /proc/cpuinfo")
    monkeypatch.setattr(T, "open", _loi, raising=False)
    d = T.dieu_kien_may()
    assert d["cpu_co_avx512_bf16"] is None and d["cpu_co_amx_bf16"] is None
    assert d["cpu"]


def test_bien_65504_den_65520_la_lam_tron_khong_phai_cat_bien():
    """FP16: 65510 lam tron ve 65504 (huu han) -> sai so LAM TRON 6; 65530 >= 65520 -> Inf -> CAT BIEN 26.
    Khop cast_error_split cua TV1."""
    w = torch.tensor([65510.0, 65530.0, 1.0])
    s = T.tach_sai_so_tensor(w, torch.float16)
    assert s["n_tran_inf"] == 1
    assert s["e_cat_bien"] == pytest.approx(26.0, rel=1e-9)
    assert s["e_lam_tron"] == pytest.approx(6.0, rel=1e-9)


def test_do_doc_loglog_ham_chung():
    """t = 0,002*N chinh xac (3 lan do moi co) -> C.loglog_slope cho do doc 1, khoang tin cay co ve 1."""
    pts = [{"n": n, "times": [2e-3 * n] * 3} for n in (625, 1250, 2500, 5000, 10000)]
    fit = C.loglog_slope(pts, conf=0.95)
    assert fit["do_doc"] == pytest.approx(1.0, abs=1e-9)
    assert fit["ci_thap"] == pytest.approx(1.0, abs=1e-6) and fit["ci_cao"] == pytest.approx(1.0, abs=1e-6)
    assert fit["so_diem"] == 15 and fit["so_kich_co"] == 5


def test_khoang_tin_cay_hieu_accuracy_tinh_tay():
    """BF16 dung 3 anh ma FP32 sai, sai 1 anh ma FP32 dung tren 100 anh -> hieu = +2 pp, CI chua +2."""
    y = np.zeros(100, dtype=int)
    p32 = np.zeros(100, dtype=int)
    p32[:3] = 1                                   # FP32 sai 3 anh dau
    p16 = np.zeros(100, dtype=int)
    p16[3] = 1                                    # BF16 sai anh thu 4
    ci = C.paired_bootstrap_acc_diff(p16, p32, y, n_boot=2000, seed=0, conf=0.95)
    assert ci["hieu_pp"] == pytest.approx(2.0)
    assert ci["so_anh_a_dung_b_sai"] == 3 and ci["so_anh_a_sai_b_dung"] == 1
    assert ci["ci_thap_pp"] <= 2.0 <= ci["ci_cao_pp"]