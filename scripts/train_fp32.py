"""Huấn luyện MLP FP32 một lần, dùng checkpoint chung cho cả nhóm.

Ví dụ:
    python scripts/train_fp32.py --epochs 10
- Không truyền --epochs: dùng train.epochs trong config.
- Không truyền --subset: dùng toàn bộ tập train.
- Lưu tiến độ sau mỗi epoch.
- Bị ngắt: chạy lại cùng lệnh, cùng cấu hình và dữ liệu.
- Tiếp tục từ epoch đã lưu, không tiếp tục giữa một batch/epoch.
- Không tự ghi đè checkpoint FP32 đã hoàn thành.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from src import common as C


FORMAT_VERSION = 1


def atomic_torch_save(obj, path: Path) -> None:
    """Ghi tệp tạm rồi thay thế để hạn chế làm hỏng checkpoint cũ."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    torch.save(obj, temp)
    temp.replace(path)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


@torch.inference_mode()
def test_accuracy(model, x, y, batch_size: int) -> float:
    model.eval()
    correct = 0

    for begin in range(0, len(y), batch_size):
        logits = model(x[begin:begin + batch_size])

        if not torch.isfinite(logits).all().item():
            raise RuntimeError("Logits FP32 khi đánh giá chứa Inf/NaN.")

        prediction = logits.argmax(dim=1)
        target = y[begin:begin + batch_size]
        correct += int((prediction == target).sum().item())

    return 100.0 * correct / len(y)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Tổng số epoch; mặc định lấy từ config.yaml.",
    )
    parser.add_argument(
        "--subset",
        type=int,
        default=None,
        help="Dùng N ảnh đầu tập train; bỏ tùy chọn để dùng toàn bộ.",
    )
    args = parser.parse_args()

    cfg = C.load_config(args.config)
    tr = cfg["train"]

    epochs = (
        int(tr["epochs"]) if args.epochs is None else args.epochs
    )
    batch_size = int(tr["batch_size"])
    eval_batch_size = int(cfg["eval"]["batch_size"])

    if epochs <= 0:
        raise ValueError("--epochs phải lớn hơn 0.")
    if args.subset is not None and args.subset <= 0:
        raise ValueError("--subset phải lớn hơn 0.")
    if batch_size <= 0 or eval_batch_size <= 0:
        raise ValueError("Batch size phải lớn hơn 0.")
    if int(cfg["eval"]["num_threads"]) <= 0:
        raise ValueError("Số thread phải lớn hơn 0.")

    C.setup(cfg)

    out = C.resolve(cfg["model"]["fp32_checkpoint"])
    partial = out.with_suffix(".partial.pt")
    sha_path = out.with_suffix(".sha256")
    info_path = out.with_suffix(".training.json")

    out.parent.mkdir(parents=True, exist_ok=True)

    # Tránh vô tình thay checkpoint mà cả nhóm đang dùng.
    if out.exists():
        raise FileExistsError(
            f"Đã có checkpoint cuối: {out}\n"
            "Script không ghi đè. Nếu đây là mô hình đã chốt thì không "
            "cần train lại. Nếu muốn thử mô hình khác, dùng đường dẫn "
            "checkpoint hoặc thư mục dự án riêng."
        )

    print(f"Device: CPU | Tổng epoch: {epochs}", flush=True)
    print("Đang nạp dữ liệu có sẵn, không tải mạng...", flush=True)

    x, y = C.load_train_set(cfg, n=args.subset)
    xt, yt = C.load_test_set(cfg)

    n_train = len(y)
    n_test = len(yt)

    if n_train == 0 or n_test == 0:
        raise ValueError("Tập train/test không được rỗng.")
    if args.subset is not None and n_train != args.subset:
        raise ValueError(
            f"Yêu cầu {args.subset} ảnh train nhưng chỉ nạp được {n_train}."
        )
    if n_test != int(cfg["data"]["n_test"]):
        raise ValueError("Số ảnh test thực tế không khớp cấu hình.")

    print(
        f"Train: {n_train} ảnh | Test: {n_test} ảnh | "
        f"Batch train: {batch_size}",
        flush=True,
    )

    # Ghi cấu hình thực tế sau khi áp dụng các tham số dòng lệnh.
    effective_train = copy.deepcopy(tr)
    effective_train["epochs"] = epochs
    effective_train["batch_size"] = batch_size

    run_spec = {
        "seed": int(cfg["seed"]),
        "subset_argument": args.subset,
        "n_train": n_train,
        "n_test": n_test,
        "model": copy.deepcopy(cfg["model"]),
        "data": copy.deepcopy(cfg["data"]),
        "train": effective_train,
        "num_threads": int(cfg["eval"]["num_threads"]),
        "eval_batch_size": eval_batch_size,
        "torch_version": str(torch.__version__),
    }

    model = C.build_model(
        num_classes=cfg["model"]["num_classes"],
        hidden=cfg["model"].get("hidden", (1024, 512)),
    ).float().cpu()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=tr["lr"],
        weight_decay=tr["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )

    # Cùng generator cho xáo trộn ảnh và lật ngang.
    generator = torch.Generator().manual_seed(cfg["seed"])

    start_epoch = 0
    history = []

    if partial.exists():
        state = torch.load(
            partial,
            map_location="cpu",
            weights_only=True,
        )

        required = {
            "format_version", "run_spec", "model", "optimizer",
            "scheduler", "completed_epochs", "generator_state",
            "torch_rng_state", "history",
        }
        missing = required - set(state)

        if missing:
            raise RuntimeError(
                f"Partial cũ không tương thích, thiếu: {sorted(missing)}.\n"
                "Không tự xóa hoặc ghi đè tiến độ. Hãy lưu bản sao và "
                "chọn đường dẫn checkpoint khác nếu cần bắt đầu lượt mới."
            )

        if state["format_version"] != FORMAT_VERSION:
            raise RuntimeError("Phiên bản partial không tương thích.")

        if state["run_spec"] != run_spec:
            raise RuntimeError(
                "Cấu hình hiện tại khác lượt huấn luyện đang lưu.\n"
                "Giữ nguyên --epochs, --subset, cấu hình và môi trường "
                "để tiếp tục. Script đã dừng, không train lại từ đầu."
            )

        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])

        generator.set_state(state["generator_state"])
        torch.set_rng_state(state["torch_rng_state"])

        start_epoch = int(state["completed_epochs"])
        history = state["history"]

        if not 0 <= start_epoch <= epochs:
            raise RuntimeError("Số epoch trong partial không hợp lệ.")

        print(
            f"Tiếp tục: đã lưu {start_epoch}/{epochs} epoch.",
            flush=True,
        )
    else:
        print("Chưa có partial: bắt đầu lượt huấn luyện mới.", flush=True)

    try:
        for ep in range(start_epoch, epochs):
            started = time.perf_counter()
            model.train()

            permutation = torch.randperm(n_train, generator=generator)
            loss_sum = 0.0
            seen = 0

            print(f"[Train] Bắt đầu epoch {ep + 1}/{epochs}...", flush=True)

            # Bao gồm cả batch cuối không đủ batch_size.
            for begin in range(0, n_train, batch_size):
                indices = permutation[begin:begin + batch_size]
                xb = x[indices]
                yb = y[indices]
                actual_batch = len(indices)

                flip = torch.rand(
                    actual_batch, generator=generator
                ) < 0.5
                xb = torch.where(
                    flip.view(-1, 1, 1, 1),
                    xb.flip(3),
                    xb,
                )

                optimizer.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)

                if not torch.isfinite(loss).item():
                    raise RuntimeError(
                        f"Loss không hữu hạn tại epoch {ep + 1}. "
                        "Partial của epoch trước vẫn được giữ."
                    )

                loss.backward()
                optimizer.step()

                loss_sum += loss.item() * actual_batch
                seen += actual_batch

            scheduler.step()

            train_loss = loss_sum / seen
            acc = test_accuracy(model, xt, yt, eval_batch_size)
            elapsed = time.perf_counter() - started

            history.append({
                "epoch": ep + 1,
                "train_loss": train_loss,
                "test_accuracy_pct": acc,
                "epoch_seconds_excluding_checkpoint_save": elapsed,
            })

            atomic_torch_save({
                "format_version": FORMAT_VERSION,
                "run_spec": run_spec,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "completed_epochs": ep + 1,
                "generator_state": generator.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "history": history,
            }, partial)

            # Chỉ báo đã lưu sau khi ghi partial thành công.
            print(
                f"epoch {ep + 1}/{epochs} "
                f"train_loss={train_loss:.4f} "
                f"test_acc={acc:.2f}% "
                f"({elapsed:.1f}s) | Đã lưu partial",
                flush=True,
            )

    except KeyboardInterrupt:
        print(
            "\nĐã dừng. Chạy lại đúng lệnh để tiếp tục từ epoch "
            "đã lưu gần nhất. Phần epoch đang dở không được lưu.",
            flush=True,
        )
        return

    # Định dạng checkpoint cuối tương thích common.load_fp32_model().
    final_state = {
        name: tensor.detach().cpu()
        for name, tensor in model.state_dict().items()
    }
    atomic_torch_save(final_state, out)

    sha = C.sha256_file(out)
    atomic_write_text(sha_path, f"{sha}  {out.name}\n")

    training_info = {
        "complete": True,
        "checkpoint_sha256": sha,
        "run_spec": run_spec,
        "history": history,
        "note": (
            "Thời gian epoch không gồm ghi checkpoint; "
            "không phải thời gian benchmark suy luận."
        ),
    }
    atomic_write_text(
        info_path,
        json.dumps(
            training_info,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
    )

    # Chỉ bỏ partial sau khi đã lưu checkpoint và metadata cuối.
    partial.unlink(missing_ok=True)

    print(f"\nDa luu {out}", flush=True)
    print(f"sha256 = {sha}", flush=True)
    print(f"Thông tin huấn luyện: {info_path}", flush=True)


if __name__ == "__main__":
    main()

