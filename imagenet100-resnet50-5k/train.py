from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import models, transforms as T

from src.dataset import BlockShuffledQuantileK, Imagenet100QuantileK
from src.model import NormalizedModel


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_k_stats(h5_dir: Path, num_channels: int):
    stats_path = h5_dir / f"k{num_channels}_stats.json"
    if stats_path.exists():
        with open(stats_path, encoding="utf-8") as f:
            data = json.load(f)
        return list(data["mean"]), list(data["std"])
    with h5py.File(h5_dir / f"train_k{num_channels}.h5", "r") as f:
        return f.attrs["mean"].tolist(), f.attrs["std"].tolist()


def build_resnet50_multich(num_channels: int, num_classes: int = 100) -> nn.Module:
    backbone = models.resnet50(weights=None, num_classes=num_classes)
    if num_channels != 3:
        backbone.conv1 = nn.Conv2d(
            num_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
    return backbone


def maybe_stage_kaggle_h5(h5_dir: Path, num_channels: int, disable_stage: bool = False) -> tuple[Path, bool]:
    if not str(h5_dir).startswith("/kaggle/input"):
        return h5_dir, False
    if disable_stage:
        print(f"[kaggle] --no-stage set -> using BlockShuffledQuantileK directly on {h5_dir}", flush=True)
        return h5_dir, True

    need_files = [
        f"train_k{num_channels}.h5",
        f"validation_k{num_channels}.h5",
        f"k{num_channels}_stats.json",
    ]
    existing = [h5_dir / fn for fn in need_files if (h5_dir / fn).exists()]
    need_bytes = sum(p.stat().st_size for p in existing)
    free_bytes = shutil.disk_usage("/tmp").free
    headroom = 2 * (1024 ** 3)
    print(
        f"[kaggle] /tmp free={free_bytes / (1024**3):.1f} GB | HDF5 size={need_bytes / (1024**3):.1f} GB",
        flush=True,
    )
    if free_bytes >= need_bytes + headroom:
        dst_dir = Path("/tmp/h5_local")
        dst_dir.mkdir(parents=True, exist_ok=True)
        for src in existing:
            dst = dst_dir / src.name
            if dst.exists() and dst.stat().st_size == src.stat().st_size:
                print(f"[kaggle] already cached: {dst}", flush=True)
                continue
            t0 = time.perf_counter()
            print(f"[kaggle] staging {src.name} ({src.stat().st_size / (1024**3):.2f} GB) -> {dst} ...", flush=True)
            shutil.copyfile(src, dst)
            dt = max(time.perf_counter() - t0, 1e-6)
            mb_s = (src.stat().st_size / (1024**2)) / dt
            print(f"[kaggle]   done in {dt:.1f}s ({mb_s:.1f} MB/s)", flush=True)
        return dst_dir, False

    print(
        "[kaggle] not enough space in /tmp for full HDF5 staging -> "
        "switching to BlockShuffledQuantileK (64x fewer seeks).",
        flush=True,
    )
    return h5_dir, True


def build_datasets(
    h5_dir: Path,
    num_channels: int,
    max_samples: int | None,
    use_block_shuffle: bool = False,
    seed: int = 42,
):
    train_tf = T.Compose([
        T.RandomHorizontalFlip(p=0.5),
        T.RandomCrop(224, padding=28, padding_mode="reflect"),
        T.RandomErasing(p=0.25, scale=(0.02, 0.20), value=0),
    ])
    if use_block_shuffle:
        train_ds = BlockShuffledQuantileK(
            h5_dir / f"train_k{num_channels}.h5",
            transform=train_tf,
            block_size=64,
            pool_blocks=64,
            seed=seed,
            max_samples=max_samples,
        )
    else:
        train_ds = Imagenet100QuantileK(h5_dir / f"train_k{num_channels}.h5", transform=train_tf)
        if max_samples is not None:
            train_ds = Subset(train_ds, range(min(len(train_ds), max_samples)))

    val_ds = Imagenet100QuantileK(h5_dir / f"validation_k{num_channels}.h5", transform=None)
    if max_samples is not None:
        val_ds = Subset(val_ds, range(min(len(val_ds), max_samples)))

    mean, std = load_k_stats(h5_dir, num_channels)
    return train_ds, val_ds, mean, std


def apply_cutmix(x: torch.Tensor, y: torch.Tensor, alpha: float = 1.0):
    b, _, h, w = x.shape
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(b, device=x.device)

    cut_rat = float(np.sqrt(1.0 - lam))
    cut_w = int(w * cut_rat)
    cut_h = int(h * cut_rat)

    cx = random.randint(0, w - 1)
    cy = random.randint(0, h - 1)

    x1 = max(cx - cut_w // 2, 0)
    y1 = max(cy - cut_h // 2, 0)
    x2 = min(cx + cut_w // 2, w)
    y2 = min(cy + cut_h // 2, h)

    x_mixed = x.clone()
    x_mixed[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
    lam_adj = 1.0 - ((x2 - x1) * (y2 - y1) / float(w * h))
    return x_mixed, y, y[perm], lam_adj


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += float(loss.item()) * y.size(0)
        correct += int((logits.argmax(dim=1) == y).sum().item())
        total += int(y.size(0))
    return total_loss / max(total, 1), correct / max(total, 1)


def save_training_curves(history: list[dict], out_path: Path, title: str):
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    fig.suptitle(title, fontsize=13)

    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="Val loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend()

    axes[1].plot(epochs, [h["train_acc"] * 100.0 for h in history], label="Train acc (%)")
    axes[1].plot(epochs, [h["val_acc"] * 100.0 for h in history], label="Val acc (%)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 100)
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend()

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    run_t0 = time.perf_counter()
    exp_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train 5-channel quantile-La JND K ResNet-50 on ImageNet-100")
    parser.add_argument("--h5-dir", type=Path, default=exp_dir / "preprocessed_k5")
    parser.add_argument("--num-channels", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=exp_dir / "checkpoints")
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--cutmix-prob", type=float, default=0.5)
    parser.add_argument("--cutmix-alpha", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-dp", action="store_true")
    parser.add_argument("--no-stage", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--max-minutes", type=float, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and (not args.no_amp)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    n_gpus = torch.cuda.device_count() if device.type == "cuda" else 0
    use_dp = (n_gpus > 1) and (not args.no_dp)

    if args.max_minutes is None:
        max_minutes = 680.0 if Path("/kaggle/working").exists() else 0.0
    else:
        max_minutes = float(args.max_minutes)

    tag = f"k{args.num_channels}"
    run_dir = args.out_dir / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    res_dir = args.results_dir if args.results_dir is not None else run_dir
    res_dir.mkdir(parents=True, exist_ok=True)

    active_h5_dir, use_block_shuffle = maybe_stage_kaggle_h5(
        args.h5_dir, args.num_channels, disable_stage=args.no_stage
    )
    train_ds, val_ds, mean, std = build_datasets(
        active_h5_dir,
        args.num_channels,
        args.max_samples,
        use_block_shuffle=use_block_shuffle,
        seed=args.seed,
    )
    print(
        f"[{tag}] ResNet-50 ({args.num_channels}ch) | device={device}, gpus={n_gpus}, dp={use_dp}, amp={use_amp}, "
        f"block_shuffle={use_block_shuffle}, h5_dir={active_h5_dir}, "
        f"max_minutes={max_minutes:g}, "
        f"train={len(train_ds)}, val={len(val_ds)}, "
        f"label_smoothing={args.label_smoothing}, cutmix_p={args.cutmix_prob}, warmup={args.warmup_epochs}",
        flush=True,
    )
    print(f"[{tag}] mean={[round(v, 4) for v in mean]}, std={[round(v, 4) for v in std]}", flush=True)

    train_workers = min(args.num_workers, 2) if use_block_shuffle else args.num_workers
    train_loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=train_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(train_workers > 0 and not use_block_shuffle),
    )
    if train_workers > 0:
        train_loader_kwargs["prefetch_factor"] = 2
        train_loader_kwargs["multiprocessing_context"] = "spawn"
    train_loader = DataLoader(train_ds, shuffle=(not use_block_shuffle), **train_loader_kwargs)

    val_loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )
    if args.num_workers > 0:
        val_loader_kwargs["prefetch_factor"] = 2
        val_loader_kwargs["multiprocessing_context"] = "spawn"
    val_loader = DataLoader(val_ds, shuffle=False, **val_loader_kwargs)

    backbone = build_resnet50_multich(num_channels=args.num_channels, num_classes=100)
    raw_model = NormalizedModel(backbone, mean=mean, std=std).to(device)

    train_criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    val_criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        raw_model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    warmup_ep = min(args.warmup_epochs, max(args.epochs - 1, 0))
    if warmup_ep > 0:
        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_ep
        )
        cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(args.epochs - warmup_ep, 1)
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_ep]
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    best_val_acc = -1.0
    history = []

    if args.resume is not None:
        if args.resume.exists():
            ckpt = torch.load(args.resume, map_location=device, weights_only=False)
            raw_model.load_state_dict(ckpt["model_state_dict"])
            if "optimizer_state_dict" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if "scheduler_state_dict" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if "scaler_state_dict" in ckpt:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            resumed_ep = int(ckpt["epoch"])
            start_epoch = resumed_ep + 1
            best_val_acc = float(ckpt.get("best_val_acc", ckpt.get("val_acc", -1.0)))
            hist_path = res_dir / "train_history.json"
            if hist_path.exists():
                with open(hist_path, encoding="utf-8") as f:
                    history = [h for h in json.load(f) if int(h.get("epoch", 0)) <= resumed_ep]
            print(
                f"[{tag}] Resumed from {args.resume} (epoch={resumed_ep}, best_val_acc={best_val_acc*100:.2f}%)",
                flush=True,
            )
        else:
            print(f"[{tag}] --resume path not found ({args.resume}), starting from epoch 1.", flush=True)

    model = nn.DataParallel(raw_model) if use_dp else raw_model
    last_epoch_sec = 0.0

    for epoch in range(start_epoch, args.epochs + 1):
        if max_minutes > 0.0 and last_epoch_sec > 0.0:
            elapsed_s = time.perf_counter() - run_t0
            if elapsed_s + last_epoch_sec * 1.15 > max_minutes * 60.0:
                print(
                    f"[{tag}] Soft time limit reached ({elapsed_s/60:.1f}/{max_minutes:.1f} min, "
                    f"last_epoch={last_epoch_sec:.1f}s) -> stopping cleanly before epoch {epoch} so outputs are saved.",
                    flush=True,
                )
                break
        if use_block_shuffle:
            train_ds.set_epoch(epoch)
        t0 = time.perf_counter()
        model.train()
        tr_loss_sum = 0.0
        tr_correct = 0.0
        tr_total = 0

        num_batches = len(train_loader)
        for batch_idx, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            use_cm = (args.cutmix_prob > 0.0) and (x.size(0) > 1) and (random.random() < args.cutmix_prob)
            if use_cm:
                x, y_a, y_b, lam = apply_cutmix(x, y, alpha=args.cutmix_alpha)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                if use_cm:
                    loss = lam * train_criterion(logits, y_a) + (1.0 - lam) * train_criterion(logits, y_b)
                else:
                    loss = train_criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            tr_loss_sum += float(loss.item()) * y.size(0)
            preds = logits.argmax(dim=1)
            if use_cm:
                tr_correct += float(lam * (preds == y_a).sum().item() + (1.0 - lam) * (preds == y_b).sum().item())
            else:
                tr_correct += int((preds == y).sum().item())
            tr_total += int(y.size(0))

            if args.log_every > 0 and (
                batch_idx % args.log_every == 0 or (epoch == start_epoch and batch_idx == 10)
            ):
                elapsed = max(time.perf_counter() - t0, 1e-6)
                ips = tr_total / elapsed
                print(
                    f"[{tag}] Ep {epoch:03d} | batch {batch_idx}/{num_batches} | "
                    f"loss={tr_loss_sum / max(tr_total, 1):.4f} | {ips:.1f} img/s | {elapsed:.1f}s",
                    flush=True,
                )

        scheduler.step()
        tr_loss = tr_loss_sum / max(tr_total, 1)
        tr_acc = tr_correct / max(tr_total, 1)
        val_loss, val_acc = evaluate(model, val_loader, val_criterion, device)
        dt = time.perf_counter() - t0
        last_epoch_sec = dt
        cur_lr = float(optimizer.param_groups[0]["lr"])

        rec = {
            "epoch": epoch,
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": cur_lr,
            "epoch_sec": dt,
        }
        history.append(rec)

        print(
            f"[{tag}] Epoch {epoch:03d}/{args.epochs} | "
            f"tr_loss={tr_loss:.4f} tr_acc={tr_acc*100:.2f}% | "
            f"val_loss={val_loss:.4f} val_acc={val_acc*100:.2f}% | "
            f"lr={cur_lr:.2e} | {dt:.1f}s",
            flush=True,
        )

        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc

        base_ckpt = {
            "mode": tag,
            "num_channels": int(args.num_channels),
            "epoch": epoch,
            "val_acc": val_acc,
            "best_val_acc": best_val_acc,
            "mean": mean,
            "std": std,
            "model_state_dict": raw_model.state_dict(),
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        }
        if is_best:
            torch.save(base_ckpt, run_dir / "best.pt")

        last_ckpt = {
            **base_ckpt,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
        }
        torch.save(last_ckpt, run_dir / "last.pt")

        with open(res_dir / "train_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        save_training_curves(history, res_dir / "training_curves.png", f"ResNet-50 Quantile-{tag.upper()}")

    print(f"[{tag}] Finished. Best val_acc = {best_val_acc*100:.2f}% | weights={run_dir}", flush=True)


if __name__ == "__main__":
    main()
