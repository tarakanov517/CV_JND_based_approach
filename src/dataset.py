import io
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, IterableDataset, get_worker_info


class Imagenet100(Dataset):
    def __init__(self, data_dir, split, transform=None):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform

        self.samples = []
        self._handles = {}
        self._pid = None

        shards_dir = self.data_dir / "data"
        existing_shards = {p.resolve() for p in shards_dir.glob("*.tar")} if shards_dir.exists() else None

        with open(self.data_dir / "samples.jsonl", encoding="utf-8") as f:
            for line in f:
                image_d = json.loads(line)
                if image_d["split"] != self.split:
                    continue
                tar_path = self.data_dir / image_d["shard"]
                if existing_shards is not None and tar_path.resolve() not in existing_shards:
                    continue
                self.samples.append((
                    tar_path,
                    int(image_d["offset"]),
                    int(image_d["size"]),
                    int(image_d["label"]),
                ))

    def __len__(self):
        return len(self.samples)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_handles"] = {}
        state["_pid"] = None
        return state

    def close(self):
        for f in self._handles.values():
            try:
                f.close()
            except Exception:
                pass
        self._handles.clear()

    def __del__(self):
        self.close()

    def __getitem__(self, idx):
        tar_path, offset, size, label = self.samples[idx]

        if os.getpid() != self._pid:
            self._handles = {}
            self._pid = os.getpid()

        if tar_path not in self._handles:
            self._handles[tar_path] = open(tar_path, "rb")

        f = self._handles[tar_path]
        f.seek(offset)
        img_bytes = f.read(size)
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)

        return img, label


class Imagenet100XZK(Dataset):
    def __init__(self, h5_path, mode="xzk", transform=None):
        super().__init__()
        if mode not in ("xzk", "kkk"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.h5_path = Path(h5_path)
        self.mode = mode
        self.transform = transform

        with h5py.File(self.h5_path, "r") as f:
            self._len = int(len(f["labels"]))

        self._h5 = None
        self._pid = None

    def __len__(self):
        return self._len

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_h5"] = None
        state["_pid"] = None
        return state

    def close(self):
        if self._h5 is not None:
            try:
                self._h5.close()
            except Exception:
                pass
            self._h5 = None

    def __del__(self):
        self.close()

    def __getitem__(self, idx):
        if self._h5 is None or os.getpid() != self._pid:
            self._h5 = h5py.File(self.h5_path, "r")
            self._pid = os.getpid()

        xzk = torch.from_numpy(np.asarray(self._h5["xzk"][idx], dtype=np.float32))
        if self.mode == "kkk":
            xzk = xzk[2:3].repeat(3, 1, 1)

        if self.transform is not None:
            xzk = self.transform(xzk)

        label = int(self._h5["labels"][idx])
        return xzk, label


def _open_h5_readonly(path: Path):
    try:
        return h5py.File(path, "r", locking=False)
    except TypeError:
        return h5py.File(path, "r")


class Imagenet100QuantileK(Dataset):
    """Fork-safe HDF5 reader for C-channel quantile-La JND K-maps [C, H, W]."""

    def __init__(self, h5_path, dataset_key: str | None = None, transform=None):
        super().__init__()
        self.h5_path = Path(h5_path)
        self.transform = transform

        with _open_h5_readonly(self.h5_path) as f:
            if dataset_key is not None:
                if dataset_key not in f:
                    raise KeyError(f"Dataset key '{dataset_key}' not found in {self.h5_path}")
                self._key = dataset_key
            elif "k5" in f:
                self._key = "k5"
            elif "k" in f:
                self._key = "k"
            else:
                raise KeyError(f"Neither 'k5' nor 'k' found in {self.h5_path}")
            self._len = int(len(f["labels"]))
            self.num_channels = int(f[self._key].shape[1])

        self._h5 = None
        self._pid = None

    def __len__(self):
        return self._len

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_h5"] = None
        state["_pid"] = None
        return state

    def close(self):
        if self._h5 is not None:
            try:
                self._h5.close()
            except Exception:
                pass
            self._h5 = None

    def __del__(self):
        self.close()

    def __getitem__(self, idx):
        if self._h5 is None or os.getpid() != self._pid:
            self._h5 = _open_h5_readonly(self.h5_path)
            self._pid = os.getpid()

        k_arr = torch.from_numpy(np.asarray(self._h5[self._key][idx], dtype=np.float32))
        if self.transform is not None:
            k_arr = self.transform(k_arr)

        label = int(self._h5["labels"][idx])
        return k_arr, label


class BlockShuffledQuantileK(IterableDataset):
    """Contiguous block-reading HDF5 dataset with an in-RAM reservoir shuffle for FUSE/network filesystems."""

    def __init__(
        self,
        h5_path,
        dataset_key: str | None = None,
        transform=None,
        block_size: int = 64,
        pool_blocks: int = 64,
        seed: int = 42,
        max_samples: int | None = None,
    ):
        super().__init__()
        self.h5_path = Path(h5_path)
        self.transform = transform
        self.block_size = int(block_size)
        self.pool_size = int(block_size) * int(pool_blocks)
        self.seed = int(seed)
        self._epoch = 0

        with _open_h5_readonly(self.h5_path) as f:
            if dataset_key is not None:
                if dataset_key not in f:
                    raise KeyError(f"Dataset key '{dataset_key}' not found in {self.h5_path}")
                self._key = dataset_key
            elif "k5" in f:
                self._key = "k5"
            elif "k" in f:
                self._key = "k"
            else:
                raise KeyError(f"Neither 'k5' nor 'k' found in {self.h5_path}")
            total = int(len(f["labels"]))
            self.num_channels = int(f[self._key].shape[1])

        self._len = total if max_samples is None else min(total, int(max_samples))

    def set_epoch(self, epoch: int):
        self._epoch = int(epoch)

    def __len__(self):
        return self._len

    def __iter__(self):
        import random

        worker = get_worker_info()
        num_workers = worker.num_workers if worker is not None else 1
        worker_id = worker.id if worker is not None else 0

        blocks = [
            (s, min(s + self.block_size, self._len))
            for s in range(0, self._len, self.block_size)
        ]
        block_rng = random.Random(self.seed + self._epoch * 1009)
        block_rng.shuffle(blocks)
        my_blocks = blocks[worker_id::num_workers]

        rng = random.Random(self.seed + self._epoch * 1009 + worker_id * 7919)
        pool: list[tuple[np.ndarray, int]] = []

        with _open_h5_readonly(self.h5_path) as f:
            ds_x = f[self._key]
            ds_y = f["labels"]
            for s, e in my_blocks:
                xs = np.asarray(ds_x[s:e])
                ys = np.asarray(ds_y[s:e])
                for i in range(e - s):
                    item = (xs[i], int(ys[i]))
                    if len(pool) < self.pool_size:
                        pool.append(item)
                    else:
                        j = rng.randrange(len(pool))
                        out_x, out_y = pool[j]
                        pool[j] = item
                        t_x = torch.from_numpy(out_x.astype(np.float32, copy=False))
                        if self.transform is not None:
                            t_x = self.transform(t_x)
                        yield t_x, out_y

        rng.shuffle(pool)
        for out_x, out_y in pool:
            t_x = torch.from_numpy(out_x.astype(np.float32, copy=False))
            if self.transform is not None:
                t_x = self.transform(t_x)
            yield t_x, out_y
