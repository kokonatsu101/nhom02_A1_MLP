"""Ham dung chung cho ca nhom: cau hinh, mo hinh, du lieu, do luong, ghi ket qua.

Moi phuong an (FP16/BF16/INT8) phai dung evaluate()/error_metrics()/make_row()
o day de dieu kien do dong nhat (tieu chi T1).
"""
from __future__ import annotations

import csv
import hashlib
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]

# Bay cot bat buoc, dung ten va thu tu (de bai muc 5.3)
CSV_COLUMNS = ["phuong_an", "bai_toan", "kich_co", "sai_so",
               "thoi_gian_s", "bo_nho_byte", "ghi_chu"]
BAI_TOAN = "MLP-CIFAR10"


# ----------------------------------------------------------------- cau hinh
def load_config(path: str = "config.yaml") -> dict:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(rel: str) -> Path:
    """Duong dan tinh tu thu muc goc du an (khong dung duong dan tuyet doi)."""
    return ROOT / rel


def utf8_console() -> None:
    """In tieng Viet khong loi ca khi output bi chuyen ra tep (vd `python run_all.py > log.txt`).

    Windows dung bang ma cu (cp1252/cp1258) cho stdout khi bi chuyen huong, khong ma hoa duoc
    chu co dau nhu "ả" -> UnicodeEncodeError. Doi stdout/stderr sang UTF-8 neu co the.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="backslashreplace")
            except (ValueError, OSError):
                pass


def setup(cfg: dict) -> None:
    """Dat hat giong va so luong thread. Goi o dau moi diem vao."""
    utf8_console()
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(cfg["eval"]["num_threads"])


# ----------------------------------------------------------------- mo hinh
class MLP(nn.Module):
    """Flatten(3x32x32=3072) -> [Linear+ReLU]*k -> Linear(num_classes). Khong BatchNorm/Dropout
    (de cac phuong an luong tu hoa chi phai xu ly cac lop Linear)."""

    def __init__(self, hidden=(1024, 512), num_classes: int = 10, in_dim: int = 3 * 32 * 32):
        super().__init__()
        dims = [in_dim, *hidden]
        layers = [nn.Flatten()]
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        layers.append(nn.Linear(dims[-1], num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def build_model(num_classes: int = 10, hidden=(1024, 512)) -> nn.Module:
    """MLP mac dinh 3072-1024-512-10 (~3,7 trieu tham so, ~14,8 MB o FP32)."""
    return MLP(tuple(hidden), num_classes)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_fp32_model(cfg: dict) -> nn.Module:
    """Nap MLP FP32 da huan luyen; kiem tra sha256 neu co tep .sha256 canh no."""
    ckpt = resolve(cfg["model"]["fp32_checkpoint"])
    if not ckpt.exists():
        raise FileNotFoundError(
            f"Thieu {ckpt}. Chay scripts/train_fp32.py (1 lan) hoac tai tep trong so cua nhom.")
    sha_file = ckpt.with_suffix(".sha256")
    if sha_file.exists():
        expect = sha_file.read_text().split()[0]
        got = sha256_file(ckpt)
        if got != expect:
            raise RuntimeError(f"sha256 cua {ckpt.name} khong khop: {got} != {expect}")
    model = build_model(cfg["model"]["num_classes"], cfg["model"].get("hidden", (1024, 512)))
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval()


# ----------------------------------------------------------------- du lieu
def _load_split(cfg: dict, train: bool, n: int | None):
    import torchvision
    root = resolve(cfg["paths"]["data_dir"])
    ds = torchvision.datasets.CIFAR10(root=str(root), train=train, download=False)
    n = len(ds.data) if n is None else n
    imgs = torch.from_numpy(np.asarray(ds.data[:n]))            # uint8 [N,32,32,3]
    x = imgs.permute(0, 3, 1, 2).float().div(255.0)
    mean = torch.tensor(cfg["data"]["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(cfg["data"]["std"]).view(1, 3, 1, 1)
    x = ((x - mean) / std).contiguous()
    y = torch.tensor(ds.targets[:n], dtype=torch.int64)
    return x, y


def load_test_set(cfg: dict):
    """(x, y): x float32 [N,3,32,32] da chuan hoa, y int64 [N]. Thu tu co dinh. Khong tai mang."""
    return _load_split(cfg, train=False, n=cfg["data"]["n_test"])


def load_train_set(cfg: dict, n: int | None = None):
    """Chi dung cho scripts/train_fp32.py. n=None: du 50.000 anh."""
    return _load_split(cfg, train=True, n=n)


# ----------------------------------------------------------------- do luong
@torch.inference_mode()
def _forward_all(model: nn.Module, x: torch.Tensor, bs: int) -> torch.Tensor:
    return torch.cat([model(x[i:i + bs]) for i in range(0, len(x), bs)])


def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
             input_dtype: torch.dtype = torch.float32,
             batch_size: int = 250, repeats: int = 5, warmup_batches: int = 2) -> dict:
    """Suy luan tren toan bo (x, y), do chinh xac + thoi gian trong cung dieu kien.

    - Anh dau vao duoc ep sang input_dtype TRUOC khi bam gio (khong tinh vao thoi gian).
    - Logits luon duoc doi ve float32 de tinh loss/sai so (loss tinh o float32 de cong bang).
    - Thoi gian = median cua `repeats` lan chay het tap, sau `warmup_batches` batch khoi dong.
    """
    model.eval()
    xc = x.to(input_dtype)
    with torch.inference_mode():
        for i in range(min(warmup_batches, (len(xc) + batch_size - 1) // batch_size)):
            model(xc[i * batch_size:(i + 1) * batch_size])
    times, logits = [], None
    for r in range(repeats):
        t0 = time.perf_counter()
        out = _forward_all(model, xc, batch_size)
        times.append(time.perf_counter() - t0)
        if r == 0:
            logits = out.float().cpu()
    finite = torch.isfinite(logits)
    pred = logits.argmax(dim=1)
    acc = (pred == y).float().mean().item() * 100.0
    loss = F.cross_entropy(logits, y).item()          # nan neu logits chua inf/nan
    return {
        "logits": logits.numpy().astype(np.float32),
        "acc": acc,
        "loss": loss,
        "n_nonfinite": int((~finite).sum().item()),
        "times": times,
        "time_median": float(np.median(times)),
        "time_std": float(np.std(times)),
    }


def error_metrics(logits: np.ndarray, ref: np.ndarray) -> dict:
    """Sai so so hoc so voi logits tham chieu FP32 (tinh bang float64).

    l2      : ||y - y_ref||_2 tren toan ma tran logits (chuan Euclid/Frobenius)
    mse     : trung binh binh phuong chenh lech tung phan tu
    cosine  : trung binh cosine similarity theo tung anh
    top1_agree: ty le anh cho cung nhan du doan voi FP32 (%)
    Neu logits chua inf/nan thi l2/mse = inf/nan - day la dau hieu tran so, khong phai loi.
    """
    a = logits.astype(np.float64)
    b = ref.astype(np.float64)
    d = a - b
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return {
        "l2": float(np.linalg.norm(d)),
        "mse": float(np.mean(d ** 2)),
        "cosine": float(np.mean(cos)),
        "top1_agree": float((a.argmax(1) == b.argmax(1)).mean() * 100.0),
    }


# ----------------------------------------------------------------- do phuc tap (T4)
def matmul_flops_per_image(model: nn.Module) -> int:
    """So phep toan nhan-cong cua cac lop Linear cho MOT anh: 2 * sum(in*out)."""
    return int(sum(2 * m.in_features * m.out_features
                   for m in model.modules() if isinstance(m, nn.Linear)))


def time_scaling(model: nn.Module, x: torch.Tensor, input_dtype: torch.dtype = torch.float32,
                 sizes=(250, 500, 1000, 2000, 4000), repeats: int = 3,
                 batch_size: int = 250, warmup_batches: int = 2) -> list[dict]:
    """Do thoi gian suy luan theo so anh N (kich co quet) de uoc luong bac do phuc tap.

    Mo hinh va du lieu giu co dinh; chi doi so anh N. Moi N chay `repeats` lan,
    dung N anh DAU cua x. Anh duoc ep kieu truoc khi bam gio (giong evaluate()).
    """
    if any(int(n) < 1 or int(n) > len(x) for n in sizes):
        raise ValueError(f"sizes phai trong 1..{len(x)}")
    model.eval()
    xc_all = x.to(input_dtype)
    with torch.inference_mode():
        for i in range(min(warmup_batches, (len(xc_all) + batch_size - 1) // batch_size)):
            model(xc_all[i * batch_size:(i + 1) * batch_size])
    out = []
    for n in sizes:
        xc = xc_all[:int(n)]
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _forward_all(model, xc, batch_size)
            times.append(time.perf_counter() - t0)
        out.append({"n": int(n), "times": times, "time_median": float(np.median(times))})
    return out


def loglog_slope(points: list[dict], conf: float = 0.95) -> dict:
    """Hoi quy binh phuong toi tieu log10(t) = a + p*log10(N) tren MOI lan do.

    Tra ve do doc p (bac do phuc tap thuc nghiem) va khoang tin cay `conf` cua p
    theo phan phoi t (gia dinh: sai so log-thoi gian doc lap, cung phuong sai).
    """
    from scipy import stats
    ln = np.array([np.log10(pt["n"]) for pt in points for _ in pt["times"]])
    lt = np.array([np.log10(t) for pt in points for t in pt["times"]])
    if len(set(ln.tolist())) < 2:
        raise ValueError("Can it nhat 2 kich co khac nhau")
    A = np.column_stack([np.ones_like(ln), ln])
    coef, *_ = np.linalg.lstsq(A, lt, rcond=None)
    resid = lt - A @ coef
    dof = len(lt) - 2
    s2 = float(resid @ resid / dof) if dof > 0 else float("nan")
    se = float(np.sqrt(s2 / np.sum((ln - ln.mean()) ** 2))) if dof > 0 else float("nan")
    tq = float(stats.t.ppf(0.5 + conf / 2, dof)) if dof > 0 else float("nan")
    return {"do_doc": float(coef[1]), "he_so_chan": float(coef[0]),
            "ci_thap": float(coef[1] - tq * se), "ci_cao": float(coef[1] + tq * se),
            "do_tin_cay": conf, "sai_so_chuan": se, "so_diem": int(len(lt)),
            "so_kich_co": int(len(points))}


# ----------------------------------------------------------------- bat dinh (T3)
def paired_bootstrap_acc_diff(pred_a: np.ndarray, pred_b: np.ndarray, y: np.ndarray,
                              n_boot: int = 2000, seed: int = 0, conf: float = 0.95) -> dict:
    """Khoang tin cay bootstrap ghep cap cho hieu accuracy (a - b), don vi diem phan tram.

    Ghep cap: lay mau lai CUNG chi so anh cho ca hai phuong an, nen nhieu do chon anh
    triet tieu. Gia dinh: anh test doc lap cung phan phoi voi tong the anh can suy rong.
    """
    pred_a, pred_b, y = (np.asarray(v).ravel() for v in (pred_a, pred_b, y))
    d = (pred_a == y).astype(np.float64) - (pred_b == y).astype(np.float64)
    n = len(d)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for i in range(n_boot):
        means[i] = d[rng.integers(0, n, n)].mean()
    lo, hi = np.percentile(means * 100.0, [50 * (1 - conf), 50 * (1 + conf)])
    return {"hieu_pp": float(d.mean() * 100.0), "ci_thap_pp": float(lo), "ci_cao_pp": float(hi),
            "do_tin_cay": conf, "n_boot": int(n_boot), "seed": int(seed), "n_anh": int(n),
            "so_anh_a_dung_b_sai": int((d > 0).sum()), "so_anh_a_sai_b_dung": int((d < 0).sum())}


def file_size(path: Path) -> int:
    return os.path.getsize(path)


# ----------------------------------------------------------------- ket qua
def _fmt(v):
    if isinstance(v, float):
        return format(v, ".10g")
    return v


def make_row(phuong_an, kich_co, sai_so, thoi_gian_s, bo_nho_byte, ghi_chu,
             bai_toan: str = BAI_TOAN) -> dict:
    """Tao 1 dong ket_qua.csv. ghi_chu nen la chuoi 'khoa=gia_tri; ...' va co nguoi_phu_trach=..."""
    return {"phuong_an": phuong_an, "bai_toan": bai_toan, "kich_co": kich_co,
            "sai_so": sai_so, "thoi_gian_s": thoi_gian_s,
            "bo_nho_byte": bo_nho_byte, "ghi_chu": ghi_chu}


def note(**kv) -> str:
    return "; ".join(f"{k}={_fmt(v)}" for k, v in kv.items())


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for r in rows:
            missing = set(CSV_COLUMNS) - set(r)
            if missing:
                raise ValueError(f"Dong thieu cot: {missing}")
            w.writerow({c: _fmt(r[c]) for c in CSV_COLUMNS})