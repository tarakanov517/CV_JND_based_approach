from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import h5py
import numpy as np
from torchvision import transforms as T
from tqdm.auto import tqdm

from src.dataset import Imagenet100
from src.utils.quantile_k import init_quantile_k_worker, quantile_k_worker


def preprocess_split(
    data_dir: Path,
    out_dir: Path,
    split: str,
    pool,
    num_channels: int,
    dtype_str: str,
    l_min: float,
    l_max: float,
    view_dist_mm: float,
    width_px: int,
    height_px: int,
    diagonal_inch: float,
    scale_to_screen: bool,
    batch_size: int = 128,
    max_samples: int | None = None,
):
    ds = Imagenet100(
        data_dir,
        split=split,
        transform=T.Compose([T.Resize(256), T.CenterCrop(224)]),
    )
    total_n = len(ds) if max_samples is None else min(len(ds), max_samples)
    if total_n == 0:
        print(f"[{split}] 0 samples found in {data_dir}, skipping.")
        return None

    out_path = out_dir / f"{split}_k{num_channels}.h5"
    np_dtype = np.dtype(dtype_str)
    ch_sum = np.zeros(num_channels, dtype=np.float64)
    ch_sq_sum = np.zeros(num_channels, dtype=np.float64)
    global_k_min = float("inf")
    global_k_max = float("-inf")

    with h5py.File(out_path, "w") as f:
        k_ds = f.create_dataset(
            "k5",
            shape=(total_n, num_channels, 224, 224),
            dtype=dtype_str,
        )
        lbl_ds = f.create_dataset("labels", shape=(total_n,), dtype="int64")

        pbar = tqdm(total=total_n, desc=f"Preprocess [quantile_k{num_channels}] {split}")
        for start in range(0, total_n, batch_size):
            end = min(start + batch_size, total_n)
            tasks = []
            lbls_batch = []
            for i in range(start, end):
                img, label = ds[i]
                tasks.append((np.asarray(img, dtype=np.uint8), False))
                lbls_batch.append(int(label))

            if pool is not None:
                results = pool.map(quantile_k_worker, tasks)
            else:
                results = [quantile_k_worker(t) for t in tasks]

            k_arr = np.stack([r[0] for r in results], axis=0)
            b_min = float(k_arr.min())
            b_max = float(k_arr.max())
            global_k_min = min(global_k_min, b_min)
            global_k_max = max(global_k_max, b_max)

            if np_dtype == np.int8 and (b_min < -128 or b_max > 127):
                raise ValueError(
                    f"K values [{b_min}, {b_max}] overflow int8! Re-run with --dtype int16 or float16."
                )

            k_ds[start:end] = k_arr.astype(np_dtype)
            lbl_ds[start:end] = np.asarray(lbls_batch, dtype=np.int64)

            if split == "train":
                k64 = k_arr.astype(np.float64)
                ch_sum += k64.sum(axis=(0, 2, 3))
                ch_sq_sum += (k64 ** 2).sum(axis=(0, 2, 3))

            pbar.update(end - start)
        pbar.close()

        f.attrs["method"] = "quantile_bin_means"
        f.attrs["num_channels"] = int(num_channels)
        f.attrs["dtype"] = dtype_str
        f.attrs["L_MIN"] = float(l_min)
        f.attrs["L_MAX"] = float(l_max)
        f.attrs["view_dist_mm"] = float(view_dist_mm)
        f.attrs["width_px"] = int(width_px)
        f.attrs["height_px"] = int(height_px)
        f.attrs["diagonal_inch"] = float(diagonal_inch)
        f.attrs["scale_to_screen"] = bool(scale_to_screen)
        f.attrs["k_min"] = float(global_k_min)
        f.attrs["k_max"] = float(global_k_max)

        stats = None
        if split == "train":
            total_px = float(total_n * 224 * 224)
            mean = ch_sum / total_px
            var = np.maximum(ch_sq_sum / total_px - mean ** 2, 1e-12)
            std = np.sqrt(var)
            f.attrs["mean"] = mean
            f.attrs["std"] = std
            stats = {
                "method": "quantile_bin_means",
                "num_channels": int(num_channels),
                "dtype": dtype_str,
                "mean": mean.tolist(),
                "std": std.tolist(),
                "k_min": float(global_k_min),
                "k_max": float(global_k_max),
                "L_MIN": float(l_min),
                "L_MAX": float(l_max),
                "view_dist_mm": float(view_dist_mm),
                "width_px": int(width_px),
                "height_px": int(height_px),
                "diagonal_inch": float(diagonal_inch),
                "scale_to_screen": bool(scale_to_screen),
                "num_train_samples": int(total_n),
            }
            with open(out_dir / f"k{num_channels}_stats.json", "w", encoding="utf-8") as sf:
                json.dump(stats, sf, indent=2)
            print(
                f"[train] mean={mean.round(4).tolist()}, std={std.round(4).tolist()}, "
                f"k_range=[{global_k_min:.0f}, {global_k_max:.0f}]"
            )

    print(f"[{split}] saved {total_n} samples (range [{global_k_min:.0f}, {global_k_max:.0f}]) -> {out_path}")
    return stats


def main():
    exp_dir = Path(__file__).resolve().parent
    default_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    parser = argparse.ArgumentParser(
        description="Preprocess ImageNet-100 RGB -> 5-channel quantile-La JND K HDF5 (CPU only, no saliency)"
    )
    parser.add_argument("--data-dir", type=Path, default=exp_dir / "imagenet100")
    parser.add_argument("--out-dir", type=Path, default=exp_dir / "preprocessed_k5")
    parser.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    parser.add_argument("--num-channels", type=int, default=5)
    parser.add_argument("--dtype", type=str, default="int8", choices=["int8", "int16", "float16"])
    parser.add_argument("--l-min", type=float, default=0.1)
    parser.add_argument("--l-max", type=float, default=300.0)
    parser.add_argument("--view-dist-mm", type=float, default=600.0)
    parser.add_argument("--width-px", type=int, default=1920)
    parser.add_argument("--height-px", type=int, default=1080)
    parser.add_argument("--diagonal-inch", type=float, default=16.0)
    parser.add_argument("--scale-to-screen", action="store_true", default=False)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=default_workers)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    worker_args = (
        args.l_min,
        args.l_max,
        args.view_dist_mm,
        args.diagonal_inch,
        args.width_px,
        args.height_px,
        args.scale_to_screen,
        args.num_channels,
    )
    pool = None
    if args.num_workers > 1:
        pool = Pool(
            processes=args.num_workers,
            initializer=init_quantile_k_worker,
            initargs=worker_args,
        )
    else:
        init_quantile_k_worker(*worker_args)

    try:
        print(
            f"[preprocess] quantile_k{args.num_channels}, dtype={args.dtype}, "
            f"batch_size={args.batch_size}, cpu_workers={args.num_workers}, "
            f"screen={args.width_px}x{args.height_px} {args.diagonal_inch}\" "
            f"(scale_to_screen={args.scale_to_screen})"
        )
        for split in args.splits:
            preprocess_split(
                data_dir=args.data_dir,
                out_dir=args.out_dir,
                split=split,
                pool=pool,
                num_channels=args.num_channels,
                dtype_str=args.dtype,
                l_min=args.l_min,
                l_max=args.l_max,
                view_dist_mm=args.view_dist_mm,
                width_px=args.width_px,
                height_px=args.height_px,
                diagonal_inch=args.diagonal_inch,
                scale_to_screen=args.scale_to_screen,
                batch_size=args.batch_size,
                max_samples=args.max_samples,
            )
    finally:
        if pool is not None:
            pool.close()
            pool.join()


if __name__ == "__main__":
    main()
