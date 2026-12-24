from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent
for _p in (str(REPO_ROOT), str(EXP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import models, transforms as T
from tqdm.auto import tqdm

from plot_eval_summary import plot_all_models_summary, plot_single_model_curves
from src.dataset import Imagenet100
from src.geometry import ViewingGeometry
from src.model import NormalizedModel
from src.utils.converter import ImageConverter
from src.utils.quantile_k import QuantileKBPDAModelWrapper, init_quantile_k_worker


def load_trained_model(ckpt_path: Path, device: torch.device) -> tuple[NormalizedModel, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    num_channels = int(ckpt.get("num_channels", len(ckpt["mean"])))
    backbone = models.resnet50(weights=None, num_classes=100)
    if num_channels != 3:
        backbone.conv1 = nn.Conv2d(
            num_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
    model = NormalizedModel(backbone, mean=ckpt["mean"], std=ckpt["std"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def fgsm_attack(model: nn.Module, x: torch.Tensor, y: torch.Tensor, eps: float) -> torch.Tensor:
    criterion = nn.CrossEntropyLoss()
    x_adv = x.detach().clone().requires_grad_(True)
    loss = criterion(model(x_adv), y)
    grad = torch.autograd.grad(loss, x_adv)[0]
    return (x_adv + eps * grad.sign()).clamp(0.0, 1.0).detach()


def pgd_attack(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    steps: int = 10,
    alpha: float | None = None,
    random_start: bool = True,
) -> torch.Tensor:
    if alpha is None or alpha <= 0:
        alpha = max(1.0 / 255.0, eps / 4.0)
    criterion = nn.CrossEntropyLoss()

    if random_start:
        x_adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0.0, 1.0).detach()
    else:
        x_adv = x.detach().clone()

    for _ in range(steps):
        x_adv = x_adv.detach()
        x_adv.requires_grad_(True)
        loss = criterion(model(x_adv), y)
        grad = torch.autograd.grad(loss, x_adv)[0]
        x_adv = x_adv.detach() + alpha * grad.sign()
        delta = torch.clamp(x_adv - x, min=-eps, max=eps)
        x_adv = torch.clamp(x + delta, min=0.0, max=1.0).detach()

    return x_adv


@torch.no_grad()
def eval_clean(model: nn.Module, loader: DataLoader, device: torch.device, desc: str) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in tqdm(loader, desc=desc):
        x = x.to(device)
        y = y.to(device)
        preds = model(x).argmax(dim=1)
        correct += int((preds == y).sum().item())
        total += int(y.size(0))
    return correct / max(total, 1)


def eval_rgb_and_transfer(
    rgb_model: nn.Module,
    k5_wrapper: nn.Module | None,
    loader: DataLoader,
    device: torch.device,
    attack_name: str,
    eps: float,
    pgd_steps: int,
    pgd_alpha: float | None,
) -> tuple[float, float | None]:
    rgb_correct = 0
    tr_correct = 0
    total = 0

    for x, y in tqdm(loader, desc=f"RGB+Transfer {attack_name} eps={eps*255:.0f}/255"):
        x = x.to(device)
        y = y.to(device)
        if attack_name == "fgsm":
            x_adv = fgsm_attack(rgb_model, x, y, eps=eps)
        else:
            x_adv = pgd_attack(rgb_model, x, y, eps=eps, steps=pgd_steps, alpha=pgd_alpha)

        with torch.no_grad():
            rgb_preds = rgb_model(x_adv).argmax(dim=1)
            rgb_correct += int((rgb_preds == y).sum().item())
            if k5_wrapper is not None:
                tr_preds = k5_wrapper(x_adv).argmax(dim=1)
                tr_correct += int((tr_preds == y).sum().item())
        total += int(y.size(0))

    rgb_acc = rgb_correct / max(total, 1)
    tr_acc = (tr_correct / max(total, 1)) if k5_wrapper is not None else None
    return rgb_acc, tr_acc


def eval_bpda(
    k5_wrapper: nn.Module,
    loader: DataLoader,
    device: torch.device,
    attack_name: str,
    eps: float,
    pgd_steps: int,
    pgd_alpha: float | None,
) -> float:
    correct = 0
    total = 0

    for x, y in tqdm(loader, desc=f"BPDA K5 {attack_name} eps={eps*255:.0f}/255"):
        x = x.to(device)
        y = y.to(device)
        if attack_name == "fgsm":
            x_adv = fgsm_attack(k5_wrapper, x, y, eps=eps)
        else:
            x_adv = pgd_attack(k5_wrapper, x, y, eps=eps, steps=pgd_steps, alpha=pgd_alpha)

        with torch.no_grad():
            preds = k5_wrapper(x_adv).argmax(dim=1)
            correct += int((preds == y).sum().item())
        total += int(y.size(0))

    return correct / max(total, 1)


def main():
    exp_dir = Path(__file__).resolve().parent
    default_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    parser = argparse.ArgumentParser(description="Evaluate Clean, Transfer, and BPDA attacks on 5xK ResNet-50")
    parser.add_argument("--data-dir", type=Path, default=exp_dir / "imagenet100")
    parser.add_argument("--h5-dir", type=Path, default=exp_dir / "preprocessed_k5")
    parser.add_argument("--num-channels", type=int, default=5)
    parser.add_argument("--rgb-ckpt", type=Path, default=Path("/home/misavinov/weights/imagenet100-resnet50/rgb/best.pt"))
    parser.add_argument("--k5-ckpt", type=Path, default=Path("/home/misavinov/weights/imagenet100-resnet50-5k/k5/best.pt"))
    parser.add_argument("--out-dir", type=Path, default=exp_dir / "results" / "k5")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=default_workers)
    parser.add_argument("--eps", nargs="+", type=float, default=[1, 2, 4, 8])
    parser.add_argument("--pgd-steps", type=int, default=10)
    parser.add_argument("--pgd-alpha", type=float, default=0.0)
    parser.add_argument("--skip-clean", action="store_true")
    parser.add_argument("--skip-bpda", action="store_true")
    parser.add_argument("--no-summary", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    stats_path = args.h5_dir / f"k{args.num_channels}_stats.json"
    if stats_path.exists():
        with open(stats_path, encoding="utf-8") as f:
            st = json.load(f)
        l_min = float(st.get("L_MIN", 0.1))
        l_max = float(st.get("L_MAX", 300.0))
        view_dist_mm = float(st.get("view_dist_mm", 600.0))
        width_px = int(st.get("width_px", 1920))
        height_px = int(st.get("height_px", 1080))
        diagonal_inch = float(st.get("diagonal_inch", 16.0))
        scale_to_screen = bool(st.get("scale_to_screen", False))
        num_channels = int(st.get("num_channels", args.num_channels))
    else:
        l_min, l_max, view_dist_mm = 0.1, 300.0, 600.0
        width_px, height_px, diagonal_inch, scale_to_screen = 1920, 1080, 16.0, False
        num_channels = int(args.num_channels)

    pool = None
    if args.k5_ckpt.exists() and args.num_workers > 1:
        pool = Pool(
            processes=args.num_workers,
            initializer=init_quantile_k_worker,
            initargs=(
                l_min,
                l_max,
                view_dist_mm,
                diagonal_inch,
                width_px,
                height_px,
                scale_to_screen,
                num_channels,
            ),
        )

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        test_tf = T.Compose([
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
        ])
        test_ds = Imagenet100(args.data_dir, split="test", transform=test_tf)
        if args.max_samples is not None:
            test_ds = Subset(test_ds, range(min(len(test_ds), args.max_samples)))
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
        print(
            f"Test set: {len(test_ds)} samples | ResNet-50 Quantile-{num_channels}xK | device={device} | "
            f"screen={width_px}x{height_px} {diagonal_inch}\" (scale={scale_to_screen}) | "
            f"batch_size={args.batch_size} | cpu_workers={args.num_workers}",
            flush=True,
        )

        rgb_model = None
        if args.rgb_ckpt.exists():
            rgb_model, _ = load_trained_model(args.rgb_ckpt, device)
            print(f"Loaded RGB baseline checkpoint: {args.rgb_ckpt}", flush=True)

        k5_wrapper = None
        if args.k5_ckpt.exists():
            k5_model, ckpt = load_trained_model(args.k5_ckpt, device)
            ckpt_ch = int(ckpt.get("num_channels", len(ckpt["mean"])))
            if ckpt_ch != num_channels:
                raise ValueError(f"Channel mismatch: stats/args={num_channels}, checkpoint={ckpt_ch}")
            geometry = ViewingGeometry(
                view_dist_mm=view_dist_mm,
                l_min=l_min,
                l_max=l_max,
                width_px=width_px,
                height_px=height_px,
                diagonal_inch=diagonal_inch,
                scale_to_screen=scale_to_screen,
            )
            converter = ImageConverter(L_MIN=l_min, L_MAX=l_max)
            k5_wrapper = QuantileKBPDAModelWrapper(
                classifier=k5_model,
                geometry=geometry,
                converter=converter,
                num_channels=num_channels,
                pool=pool,
            ).to(device)
            k5_wrapper.eval()
            print(f"Loaded Quantile {num_channels}xK checkpoint: {args.k5_ckpt}", flush=True)

        rows = []

        if not args.skip_clean:
            if rgb_model is not None:
                rgb_clean = eval_clean(rgb_model, test_loader, device, desc="Clean RGB")
                rows.append({"scenario": "rgb_clean", "attack": "none", "eps_255": 0, "accuracy": rgb_clean})
                print(f"  [DONE] rgb_clean = {rgb_clean*100:.2f}%", flush=True)
            if k5_wrapper is not None:
                k5_clean = eval_clean(k5_wrapper, test_loader, device, desc=f"Clean K{num_channels}")
                rows.append({"scenario": "k5_clean", "attack": "none", "eps_255": 0, "accuracy": k5_clean})
                print(f"  [DONE] k5_clean = {k5_clean*100:.2f}%", flush=True)

        alpha_val = (args.pgd_alpha / 255.0) if args.pgd_alpha > 0 else None

        for eps_255 in args.eps:
            eps = float(eps_255) / 255.0
            for attack_name in ["fgsm", "pgd"]:
                if rgb_model is not None:
                    rgb_acc, tr_acc = eval_rgb_and_transfer(
                        rgb_model=rgb_model,
                        k5_wrapper=k5_wrapper,
                        loader=test_loader,
                        device=device,
                        attack_name=attack_name,
                        eps=eps,
                        pgd_steps=args.pgd_steps,
                        pgd_alpha=alpha_val,
                    )
                    rows.append({
                        "scenario": "rgb_whitebox",
                        "attack": attack_name,
                        "eps_255": eps_255,
                        "accuracy": rgb_acc,
                    })
                    print(f"  [DONE] rgb_whitebox {attack_name} eps={eps_255:g}/255 = {rgb_acc*100:.2f}%", flush=True)
                    if tr_acc is not None:
                        rows.append({
                            "scenario": "transfer_rgb_to_k5",
                            "attack": attack_name,
                            "eps_255": eps_255,
                            "accuracy": tr_acc,
                        })
                        print(f"  [DONE] transfer_rgb_to_k5 {attack_name} eps={eps_255:g}/255 = {tr_acc*100:.2f}%", flush=True)

                if k5_wrapper is not None and not args.skip_bpda:
                    bpda_acc = eval_bpda(
                        k5_wrapper=k5_wrapper,
                        loader=test_loader,
                        device=device,
                        attack_name=attack_name,
                        eps=eps,
                        pgd_steps=args.pgd_steps,
                        pgd_alpha=alpha_val,
                    )
                    rows.append({
                        "scenario": "k5_bpda_whitebox",
                        "attack": attack_name,
                        "eps_255": eps_255,
                        "accuracy": bpda_acc,
                    })
                    print(f"  [DONE] k5_bpda_whitebox {attack_name} eps={eps_255:g}/255 = {bpda_acc*100:.2f}%", flush=True)

        print("\n=== Evaluation Summary ===", flush=True)
        for r in rows:
            print(f"  {r['scenario']:22s} | {r['attack']:5s} | eps={r['eps_255']:4g}/255 | acc={r['accuracy']*100:6.2f}%", flush=True)

        with open(args.out_dir / "eval_results.json", "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
        with open(args.out_dir / "eval_results.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["scenario", "attack", "eps_255", "accuracy"])
            writer.writeheader()
            writer.writerows(rows)

        if not args.no_summary:
            plot_single_model_curves(rows, args.out_dir / "attack_curves.png", model_name=args.out_dir.name)
            plot_all_models_summary(args.out_dir.parent)
        print(f"Saved results -> {args.out_dir}", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()


if __name__ == "__main__":
    main()
