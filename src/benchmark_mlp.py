"""Thử tốc độ MLP của project trước khi huấn luyện.

Chạy thử ít ảnh:
    python -m src.benchmark_mlp

Chạy đủ tập test:
    python -m src.benchmark_mlp --full

Dùng trọng số khởi tạo, không huấn luyện, không lưu checkpoint.
Không dùng Accuracy của phép thử này làm kết quả đồ án.
"""

import argparse
import copy

import torch

from . import common as C


def run(cfg, full=False):
    if cfg["eval"].get("device", "cpu") != "cpu":
        raise ValueError("Phép thử này chỉ dành cho CPU.")

    C.setup(cfg)
    ev = cfg["eval"]
    test = cfg["speed_test"]

    # Dựng đúng kiến trúc được khai báo trong cấu hình.
    base = C.build_model(
        num_classes=cfg["model"]["num_classes"],
        hidden=cfg["model"]["hidden"],
    ).eval()

    x, y = C.load_test_set(cfg)

    n = len(y) if full else int(test["n_images"])
    repeats = int(test["repeats"])

    if not 1 <= n <= len(y):
        raise ValueError("Số ảnh thử không hợp lệ.")
    if repeats < 1:
        raise ValueError("Số lượt đo phải ít nhất là 1.")

    x = x[:n]
    y = y[:n]

    print(f"PyTorch: {torch.__version__}")
    print(f"Hidden layers: {cfg['model']['hidden']}")
    print(f"Số tham số: {sum(p.numel() for p in base.parameters()):,}")
    print(
        f"Ảnh: {n}; batch: {ev['batch_size']}; "
        f"threads: {ev['num_threads']}; repeats: {repeats}"
    )
    print("CHỈ THỬ TỐC ĐỘ: mô hình chưa huấn luyện.", flush=True)

    modes = [
        ("FP32", torch.float32),
        ("FP16", torch.float16),
        ("BF16", torch.bfloat16),
    ]

    rows = []
    out = (
        C.resolve(cfg["paths"]["results_dir"])
        / f"benchmark_mlp_{n}.csv"
    )

    for name, dtype in modes:
        # Ba phương án xuất phát từ cùng trọng số FP32 khởi tạo.
        model = copy.deepcopy(base).to(dtype=dtype).eval()

        print(f"[{name}] Đang warmup và đo {n} ảnh...", flush=True)

        try:
            res = C.evaluate(
                model,
                x,
                y,
                input_dtype=dtype,
                batch_size=ev["batch_size"],
                repeats=repeats,
                warmup_batches=ev["warmup_batches"],
            )

            seconds = res["time_median"]
            status = "ok" if res["n_nonfinite"] == 0 else "nonfinite"

            print(
                f"[{name}] time={seconds:.4f}s; "
                f"nonfinite={res['n_nonfinite']}",
                flush=True,
            )

            rows.append(C.make_row(
                phuong_an=name,
                kich_co=ev["batch_size"],
                sai_so="",
                thoi_gian_s=seconds,
                bo_nho_byte="",
                ghi_chu=C.note(
                    nguoi_phu_trach=cfg["baseline_owner"],
                    purpose="speed_test_untrained",
                    status=status,
                    n_images=n,
                    repeats=repeats,
                    warmup_batches=ev["warmup_batches"],
                    num_threads=ev["num_threads"],
                    hidden=cfg["model"]["hidden"],
                    nonfinite=res["n_nonfinite"],
                ),
            ))

        except (RuntimeError, NotImplementedError) as exc:
            print(f"[{name}] Không chạy được: {exc}", flush=True)

            rows.append(C.make_row(
                phuong_an=name,
                kich_co=ev["batch_size"],
                sai_so="",
                thoi_gian_s="",
                bo_nho_byte="",
                ghi_chu=C.note(
                    purpose="speed_test_untrained",
                    status="error",
                    n_images=n,
                    error=str(exc),
                ),
            ))

        finally:
            del model

        C.write_csv(out, rows)

    print(f"Đã lưu: {out}")
    print("Chưa đo INT8 hoặc toàn bộ pipeline; chưa kết luận đạt 15 phút.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()

    run(C.load_config(args.config), full=args.full)
