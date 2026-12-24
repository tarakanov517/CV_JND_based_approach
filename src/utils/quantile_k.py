from __future__ import annotations

import os
import cv2
import numpy as np
import torch
import torch.nn as nn

from src.geometry import ViewingGeometry
from src.utils.converter import ImageConverter
from src.utils.jnd import FoveatedJND


_QUANTILE_K_WORKER: dict = {}


def compute_quantile_bin_las(
    l_map: np.ndarray,
    num_channels: int = 5,
    l_min: float = 0.1,
    l_max: float = 300.0,
) -> np.ndarray:
    """Sort all luminance pixels, split into num_channels equal chunks, return mean La per chunk."""
    if num_channels < 1:
        raise ValueError(f"num_channels must be >= 1, got {num_channels}")
    l_sorted = np.sort(np.asarray(l_map, dtype=np.float64).ravel())
    chunks = np.array_split(l_sorted, num_channels)
    las = np.array([float(np.mean(ch)) for ch in chunks], dtype=np.float64)
    return np.clip(las, float(l_min), float(l_max))


def rgb_to_quantile_k(
    img_rgb: np.ndarray,
    geometry: ViewingGeometry,
    converter: ImageConverter,
    num_channels: int = 5,
    need_inv_d: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Convert uint8 RGB image [H, W, 3] to C-channel JND K-stack [C, H, W] using quantile-bin La."""
    xyzl = converter.RGB_to_xyzL(img_rgb)
    l_map = xyzl[..., 3]
    _, ww = img_rgb.shape[:2]
    rad_per_px = geometry.rad_per_px(ww)

    las = compute_quantile_bin_las(
        l_map=l_map,
        num_channels=num_channels,
        l_min=float(converter.L_MIN),
        l_max=float(converter.L_MAX),
    )

    k_channels = []
    inv_d_channels = [] if need_inv_d else None
    for la in las:
        la_f = float(la)
        jnd = FoveatedJND(geometry=geometry, angular_size_rad=rad_per_px)
        jnd.la = la_f
        jnd.build_level_boundaries(
            l_min=float(converter.L_MIN),
            l_max=float(converter.L_MAX),
            phi_d=rad_per_px,
        )
        k_map = jnd.l_to_k(l_map)
        k_channels.append(k_map.astype(np.float32))
        if need_inv_d:
            d_map = np.maximum(jnd.D(L=l_map, La=la_f, phi_d=rad_per_px), 1e-12)
            inv_d_channels.append((1.0 / d_map).astype(np.float32))

    k_stack = np.stack(k_channels, axis=0).astype(np.float32)
    inv_d_stack = np.stack(inv_d_channels, axis=0).astype(np.float32) if need_inv_d else None
    return k_stack, inv_d_stack, las


def init_quantile_k_worker(
    l_min: float,
    l_max: float,
    view_dist_mm: float,
    diagonal_inch: float,
    width_px: int = 1920,
    height_px: int = 1080,
    scale_to_screen: bool = False,
    num_channels: int = 5,
):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    cv2.setNumThreads(1)

    _QUANTILE_K_WORKER["geometry"] = ViewingGeometry(
        view_dist_mm=view_dist_mm,
        l_min=l_min,
        l_max=l_max,
        width_px=width_px,
        height_px=height_px,
        diagonal_inch=diagonal_inch,
        scale_to_screen=scale_to_screen,
    )
    _QUANTILE_K_WORKER["converter"] = ImageConverter(L_MIN=l_min, L_MAX=l_max)
    _QUANTILE_K_WORKER["num_channels"] = int(num_channels)


def quantile_k_worker(item: tuple[np.ndarray, bool]) -> tuple[np.ndarray, np.ndarray | None]:
    img_rgb, need_inv_d = item
    k_stack, inv_d_stack, _ = rgb_to_quantile_k(
        img_rgb=img_rgb,
        geometry=_QUANTILE_K_WORKER["geometry"],
        converter=_QUANTILE_K_WORKER["converter"],
        num_channels=_QUANTILE_K_WORKER["num_channels"],
        need_inv_d=need_inv_d,
    )
    return k_stack, inv_d_stack


class QuantileKBPDAModelWrapper(nn.Module):
    """Straight-through white-box BPDA wrapper for C-channel quantile-La JND K-maps."""

    def __init__(
        self,
        classifier: nn.Module,
        geometry: ViewingGeometry,
        converter: ImageConverter,
        num_channels: int = 5,
        pool=None,
    ):
        super().__init__()
        self.classifier = classifier
        self.geometry = geometry
        self.converter = converter
        self.num_channels = int(num_channels)
        self.pool = pool
        self.register_buffer(
            "rgb_to_xyz_m",
            torch.as_tensor(converter.M, dtype=torch.float32),
        )

    def _diff_approx(self, x_rgb: torch.Tensor, inv_d: torch.Tensor) -> torch.Tensor:
        x_c = x_rgb.clamp(0.0, 1.0)
        lin = torch.where(
            x_c <= 0.04045,
            x_c / 12.92,
            ((x_c + 0.055) / 1.055).clamp(min=1e-8) ** 2.4,
        )
        xyz = torch.einsum("bchw,dc->bdhw", lin, self.rgb_to_xyz_m)
        l_phys = self.converter.L_MIN + xyz[:, 1:2].clamp(0.0, 1.0) * (
            self.converter.L_MAX - self.converter.L_MIN
        )
        return l_phys * inv_d.detach()

    @torch.no_grad()
    def _hard_jnd(self, x_rgb: torch.Tensor, need_inv_d: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
        x_c = x_rgb.detach().clamp(0.0, 1.0)
        x_u8 = x_c.mul(255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()

        if self.pool is not None:
            tasks = [(x_u8[idx], need_inv_d) for idx in range(len(x_u8))]
            results = self.pool.map(quantile_k_worker, tasks)
        else:
            results = [
                rgb_to_quantile_k(
                    img_rgb=x_u8[idx],
                    geometry=self.geometry,
                    converter=self.converter,
                    num_channels=self.num_channels,
                    need_inv_d=need_inv_d,
                )[:2]
                for idx in range(len(x_u8))
            ]

        y_hard = torch.from_numpy(np.stack([r[0] for r in results], axis=0)).to(
            device=x_rgb.device, dtype=x_rgb.dtype
        )
        inv_d_t = None
        if need_inv_d:
            inv_d_t = torch.from_numpy(np.stack([r[1] for r in results], axis=0)).to(
                device=x_rgb.device, dtype=x_rgb.dtype
            )
        return y_hard, inv_d_t

    def forward(self, x_rgb: torch.Tensor) -> torch.Tensor:
        need_grad = x_rgb.requires_grad
        y_hard, inv_d = self._hard_jnd(x_rgb, need_inv_d=need_grad)
        if not need_grad:
            return self.classifier(y_hard)
        y_soft = self._diff_approx(x_rgb, inv_d)
        y_bpda = y_soft + (y_hard - y_soft).detach()
        return self.classifier(y_bpda)
