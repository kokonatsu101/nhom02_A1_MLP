import csv
import numpy as np
import pytest
import torch

from src import common as C


def test_cung_hat_giong_cung_mo_hinh():
    """Test 1 (de bai 5.5): cung hat giong -> cung trong so khoi tao."""
    torch.manual_seed(0); a = C.build_model()
    torch.manual_seed(0); b = C.build_model()
    for (k, pa), (_, pb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(pa, pb), k


def test_sai_so_tay():
    """Test 2: truong hop nho tinh tay. ||[3,4]-[0,0]||_2 = 5; cosine cua 2 vecto cung huong = 1."""
    ref = np.array([[3.0, 4.0]], dtype=np.float32)
    m = C.error_metrics(np.zeros((1, 2), np.float32), ref)
    assert m["l2"] == pytest.approx(5.0, rel=1e-6)
    same = C.error_metrics(2 * ref, ref)
    assert same["cosine"] == pytest.approx(1.0)
    assert same["top1_agree"] == 100.0


def test_logits_khong_phu_thuoc_co_lo():
    """Test 3 (tinh chat): FP32 cho cung logits (sai khac ~epsilon may) voi moi co lo."""
    torch.manual_seed(0)
    model = C.build_model().eval()
    x = torch.randn(16, 3, 32, 32)
    y = torch.randint(0, 10, (16,))
    r1 = C.evaluate(model, x, y, batch_size=1, repeats=1, warmup_batches=0)
    r2 = C.evaluate(model, x, y, batch_size=8, repeats=1, warmup_batches=0)
    assert np.allclose(r1["logits"], r2["logits"], atol=1e-4)
    assert r1["n_nonfinite"] == 0


def test_ghi_csv_du_bay_cot(tmp_path):
    row = C.make_row("FP32", 250, 0.0, 1.5, 123, C.note(nguoi_phu_trach="X"))
    p = tmp_path / "kq.csv"
    C.write_csv(p, [row])
    with open(p, encoding="utf-8") as f:
        assert next(csv.reader(f)) == C.CSV_COLUMNS
    with pytest.raises(ValueError):
        C.write_csv(p, [{"phuong_an": "x"}])


def test_baseline_chinh_thuc_tu_choi_it_anh(monkeypatch):
    """Tinh chat: baseline chinh thuc phai bao loi neu khong du 10.000 anh."""
    from src import baseline as B
    monkeypatch.setattr(B.C, "setup", lambda cfg: None)
    monkeypatch.setattr(B.C, "load_fp32_model", lambda cfg: C.build_model().eval())
    monkeypatch.setattr(B.C, "load_test_set",
                        lambda cfg: (torch.randn(8, 3, 32, 32), torch.zeros(8, dtype=torch.int64)))
    cfg = {"eval": {"batch_size": 4, "repeats": 1, "warmup_batches": 0},
           "model": {"num_classes": 10}}
    with pytest.raises(ValueError):
        B.run(cfg)


def test_mlp_hinh_dang_va_so_tham_so():
    """Tinh chat: dau ra [N,10] cho moi N; so tham so = 3072*1024+1024 + 1024*512+512 + 512*10+10."""
    m = C.build_model().eval()
    assert m(torch.randn(3, 3, 32, 32)).shape == (3, 10)
    assert sum(p.numel() for p in m.parameters()) == 3072*1024+1024 + 1024*512+512 + 512*10+10


def test_nap_du_lieu_xac_dinh():
    """De bai 5.5 (test 1): cung cau hinh -> cung du lieu, cung thu tu (bo qua neu chua co CIFAR-10)."""
    cfg = C.load_config()
    if not (C.resolve(cfg["paths"]["data_dir"]) / "cifar-10-batches-py").exists():
        pytest.skip("Chua co CIFAR-10 trong data/ - chay scripts/prepare_data.py")
    cfg["data"] = dict(cfg["data"], n_test=200)
    x1, y1 = C.load_test_set(cfg)
    x2, y2 = C.load_test_set(cfg)
    assert torch.equal(x1, x2) and torch.equal(y1, y2)
    assert x1.shape == (200, 3, 32, 32) and x1.dtype == torch.float32
