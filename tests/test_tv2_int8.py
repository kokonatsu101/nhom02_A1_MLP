"""Kiem thu TV2 (24110014) - INT8 doi xung per-tensor. Khong can du lieu CIFAR-10 hay checkpoint that."""
import numpy as np
import pytest
import torch

from src import common as C
from src import tv2_int8 as T


def _mlp():
    torch.manual_seed(0)
    return C.build_model().eval()


def test_luong_tu_hoa_truong_hop_nho_tinh_tay():
    """max|W| = 1,27 -> s = 0,01. W/s = [-127, 50, 0.4, 127] -> q = [-127, 50, 0, 127]."""
    w = torch.tensor([[-1.27, 0.5], [0.004, 1.27]])
    q, s = T.luong_tu_hoa(w)
    assert float(s) == pytest.approx(0.01, rel=1e-7)
    assert q.dtype == torch.int8
    assert q.tolist() == [[-127, 50], [0, 127]]
    assert torch.allclose(T.giai_luong_tu(q, s), torch.tensor([[-1.27, 0.5], [0.0, 1.27]]), atol=1e-6)


def test_lam_tron_hoa_ve_so_chan():
    """max = 127 -> s = 1 chinh xac; 0.5 -> 0, 1.5 -> 2, 2.5 -> 2, -0.5 -> 0 (round half to even)."""
    w = torch.tensor([127.0, 0.5, 1.5, 2.5, -0.5, -1.5])
    q, s = T.luong_tu_hoa(w)
    assert float(s) == 1.0
    assert q.tolist() == [127, 0, 2, 2, 0, -2]


def test_tensor_toan_0_khong_chia_cho_0():
    w = torch.zeros(4, 3)
    q, s = T.luong_tu_hoa(w)
    assert torch.isfinite(s) and float(s) > 0
    assert torch.equal(q, torch.zeros(4, 3, dtype=torch.int8))
    assert torch.equal(T.giai_luong_tu(q, s), w)
    e = T.tach_sai_so_int8(w, q, s)
    assert e["e_tong"] == 0.0 and e["n_cat_bien"] == 0


def test_gioi_han_q_va_khong_dung_minus_128():
    torch.manual_seed(1)
    for w in (torch.randn(1000) * 1e3, torch.randn(1000) * 1e-6,
              torch.tensor([-3.0, 3.0, -2.999999, 1e-30])):
        q, s = T.luong_tu_hoa(w)
        assert q.dtype == torch.int8
        assert int(q.min()) >= -127 and int(q.max()) <= 127
        assert int(q.abs().max()) == 127            # phan tu max luon dat muc 127


def test_sai_so_lam_tron_khong_qua_nua_buoc_va_cat_bien_bang_0():
    torch.manual_seed(2)
    w = torch.randn(512, 256) * 0.03
    q, s = T.luong_tu_hoa(w)
    e = T.tach_sai_so_int8(w, q, s)
    assert e["n_cat_bien"] == 0 and e["e_cat_bien"] == 0.0
    assert e["max_sai_so_chia_s"] <= 0.5 + 1e-9
    assert e["e_lam_tron"] == pytest.approx(e["e_tong"])
    # sai so phan bo gan deu tren [-s/2, s/2] -> RMS ~ s/sqrt(12)
    rms = e["e_lam_tron"] / np.sqrt(w.numel())
    assert rms == pytest.approx(float(s) / np.sqrt(12), rel=0.05)


def test_trong_so_khong_huu_han_bao_loi():
    with pytest.raises(ValueError):
        T.luong_tu_hoa(torch.tensor([1.0, float("inf")]))
    with pytest.raises(ValueError):
        T.luong_tu_hoa(torch.tensor([1.0, float("nan")]))


def test_bat_bien_ti_le_luy_thua_2():
    """Nhan W voi 2^k: q giu nguyen, s nhan 2^k (phep chia/nhan luy thua 2 chinh xac)."""
    torch.manual_seed(3)
    w = torch.randn(100)
    q1, s1 = T.luong_tu_hoa(w)
    q2, s2 = T.luong_tu_hoa(w * 8.0)
    assert torch.equal(q1, q2) and float(s2) == 8.0 * float(s1)


def test_luu_nap_checkpoint_int8(tmp_path):
    m = _mlp()
    ck = T.tao_checkpoint(m, (1024, 512), 10, "24110014")
    p = tmp_path / "mlp_int8.pt"
    size = T.luu_checkpoint(ck, p)
    ck2 = T.nap_checkpoint(p)
    for ten, l in ck["lop"].items():
        assert ck2["lop"][ten]["q"].dtype == torch.int8          # luu dung int8, khong luu W_hat FP32
        assert torch.equal(l["q"], ck2["lop"][ten]["q"])
        assert torch.equal(l["s"], ck2["lop"][ten]["s"])
        assert ck2["lop"][ten]["bias"].dtype == torch.float32
    # khong co tensor dau phay dong nao kich thuoc bang ma tran trong so
    so_float = sum(v.numel() for l in ck2["lop"].values() for v in (l["s"], l["bias"]))
    assert so_float < 2000
    # dung luong ~ 1/4 tep FP32 tuong ung
    p32 = tmp_path / "fp32.pt"
    torch.save(m.state_dict(), p32)
    assert 0.24 < size / C.file_size(p32) < 0.27
    # mo hinh nap lai: trong so = s*q, bias giu FP32
    m8 = T.mo_hinh_tu_checkpoint(ck2)
    l1 = ck2["lop"]["net.1"]
    assert torch.equal(m8.net[1].weight, l1["q"].float() * l1["s"])
    assert torch.equal(m8.net[1].bias, m.net[1].bias)


def test_tu_choi_ghi_de_fp32_va_checkpoint_sai(tmp_path):
    m = _mlp()
    p = tmp_path / "mlp_fp32.pt"
    ck = T.tao_checkpoint(m, (1024, 512), 10)
    with pytest.raises(ValueError):
        T.luu_checkpoint(ck, p, fp32_path=p)
    ck["lop"]["net.1"]["q"] = ck["lop"]["net.1"]["q"].float()       # gia mao "INT8" bang FP32
    with pytest.raises(TypeError):
        T.kiem_tra_checkpoint(ck)


def test_mo_hinh_goc_khong_bi_doi_va_logits_huu_han():
    m = _mlp()
    w_truoc = m.net[1].weight.clone()
    qs = T.luong_tu_hoa_mo_hinh(m)
    m8 = T.mo_hinh_giai_luong_tu(m, qs)
    assert torch.equal(m.net[1].weight, w_truoc)
    x = torch.randn(32, 3, 32, 32)
    with torch.inference_mode():
        y32, y8 = m(x), m8(x)
    assert torch.isfinite(y8).all()
    rel = float((y8 - y32).norm() / y32.norm())
    assert 0 < rel < 0.05


def test_kernel_int8_that_gan_mo_phong():
    """Kernel INT8 that (luong tu hoa dong activation) cho logits gan ban mo phong chi luong tu hoa trong so."""
    m = _mlp()
    ck = T.tao_checkpoint(m, (1024, 512), 10)
    mk = T.mo_hinh_kernel_int8(ck, "auto")
    m8 = T.mo_hinh_tu_checkpoint(ck)
    x = torch.randn(16, 3, 32, 32)
    with torch.inference_mode():
        yk, y8 = mk(x), m8(x)
    assert torch.isfinite(yk).all()
    assert float((yk - y8).norm() / y8.norm()) < 0.05


def test_ngoai_lai_tang_scale_dung_k_lan_va_p99():
    torch.manual_seed(4)
    w = torch.randn(200, 100) * 0.02
    idx = int(w.abs().argmax())
    w2 = T.chen_ngoai_lai(w, idx, 10.0, float(w.abs().max()))
    q0, s0 = T.luong_tu_hoa(w)
    q1, s1 = T.luong_tu_hoa(w2)
    assert float(s1) == pytest.approx(10 * float(s0), rel=1e-6)
    assert int(q1.flatten()[idx]) == 127 * int(np.sign(float(w.flatten()[idx])))
    # P99 gan nhu khong doi khi chen 1 phan tu
    assert T.p99_abs(w2) == pytest.approx(T.p99_abs(w), rel=1e-2)
    # P99 = 0 (tensor gan toan 0) -> ti so bao la inf, khong chia cho 0
    z = torch.zeros(1000)
    z[0] = 1.0
    st = T.thong_ke_dai(z)
    assert st["p99_bang_0"] and st["ti_so_max_p99"] == float("inf")


def test_dieu_kien_may_khong_doc_duoc_co_thi_ghi_none(monkeypatch):
    import builtins
    mo_goc = builtins.open

    def mo_gia(path, *a, **k):
        if str(path) == "/proc/cpuinfo":
            raise OSError("khong co")
        return mo_goc(path, *a, **k)
    monkeypatch.setattr(builtins, "open", mo_gia)
    d = T.dieu_kien_may()
    assert d["cpu_co_avx512_vnni"] is None and d["cpu_co_avx_vnni"] is None and d["cpu_co_amx_int8"] is None
    assert d["nguon_co_cpu"] == "khong_doc_duoc"
    assert "torch_cpu_capability" in d

def test_loglog_slope_thoi_gian_tuyen_tinh_cho_do_doc_1():
    """t = 0,002*N (tuyen tinh tuyet doi) -> C.loglog_slope phai ra do doc 1, khoang tin cay chua 1."""
    ns = [625, 1250, 2500, 5000, 10000]
    pts = [{"n": n, "times": [0.002 * n] * 3, "time_median": 0.002 * n} for n in ns]
    hq = C.loglog_slope(pts, conf=0.95)
    assert hq["do_doc"] == pytest.approx(1.0, abs=1e-9)
    assert hq["ci_thap"] <= 1.0 + 1e-9 and hq["ci_cao"] >= 1.0 - 1e-9
    assert hq["so_diem"] == 15 and hq["so_kich_co"] == 5


def test_config_do_phuc_tap_dung_khoi_chung():
    """run_do_phuc_tap chi doc khoi chung do_phuc_tap; khoi tv2 khong con do_phuc_tap rieng."""
    cfg = C.load_config()
    dc = cfg["do_phuc_tap"]
    assert len(dc["kich_co_n"]) >= 4 and int(dc["repeats"]) >= 1 and 0 < float(dc["do_tin_cay"]) < 1
    assert "do_phuc_tap" not in cfg["tv2"]