"""Kiểm thử phần cấu hình của sổ tay: điều kiện đo giữ nguyên, kết quả ghi ra thư mục riêng."""
from src import common as C
from src import so_tay as S


def test_so_tay_giu_dieu_kien_va_ghi_rieng():
    goc, cfg = C.load_config(), S.cau_hinh()
    for khoa in ("seed", "data", "model"):
        assert cfg[khoa] == goc[khoa]
    for khoa in ("batch_size", "num_threads", "warmup_batches", "device"):
        assert cfg["eval"][khoa] == goc["eval"][khoa]
    assert cfg["do_phuc_tap"]["kich_co_n"] == goc["do_phuc_tap"]["kich_co_n"]
    assert S.thu_muc(cfg) != C.resolve(goc["paths"]["results_dir"])
    assert goc["paths"]["results_dir"] == cfg["paths"]["results_goc"]


def test_bang_dinh_dang_khop_so_bit():
    b = S.bang_dinh_dang()
    assert (b["epsilon"] == 2.0 ** -b["bit định trị"]).all()
    assert b.loc["FP16", "số lớn nhất"] == 65504
