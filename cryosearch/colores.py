"""Minimal PyTorch primitives used by the MCTS docking CLI."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch

__all__ = [
    "Map3D",
    "BestFit",
    "build_freq_filter_torch",
    "euler_grid",
    "euler_zyz_matrix_torch",
    "prepare_target_torch",
    "project_atoms_to_grid_soft_torch",
    "read_mrc",
    "read_pdb_coords",
    "wrap_voxel_shift",
]


@dataclass
class Map3D:
    data: np.ndarray
    voxel: Tuple[float, float, float]
    origin: Tuple[float, float, float]


@dataclass
class BestFit:
    corr: float
    euler_rad: Tuple[float, float, float]
    shift_vox: Tuple[int, int, int]
    shift_ang: Tuple[float, float, float]


def read_mrc(path: str) -> Map3D:
    """Minimal MRC reader (mode 0/1/2/6). Returns a Map3D with float32 data."""
    with open(path, "rb") as f:
        header = f.read(1024)
        if len(header) < 1024:
            raise IOError(f"{path}: header too short")

        nx, ny, nz, mode = struct.unpack("<4i", header[:16])
        mx, my, mz = struct.unpack("<3i", header[28:40])
        xlen, ylen, zlen = struct.unpack("<3f", header[40:52])
        xorg, yorg, zorg = struct.unpack("<3f", header[196:208])

        dtype_map = {0: np.int8, 1: np.int16, 2: np.float32, 6: np.uint16}
        if mode not in dtype_map:
            raise ValueError(f"{path}: unsupported MRC mode {mode}")
        dtype = dtype_map[mode]
        data = np.fromfile(f, dtype=dtype, count=nx * ny * nz)

    if data.size != nx * ny * nz:
        raise IOError(f"{path}: expected {nx * ny * nz} voxels, found {data.size}")

    volume = data.reshape((nz, ny, nx)).astype(np.float32)
    dx = xlen / (mx if mx != 0 else nx)
    dy = ylen / (my if my != 0 else ny)
    dz = zlen / (mz if mz != 0 else nz)

    return Map3D(volume, (dx, dy, dz), (xorg, yorg, zorg))


def read_pdb_coords(path: str, ca_only: bool = False) -> np.ndarray:
    """Parse PDB ATOM/HETATM coordinates as (N,3) float32; optionally CA-only."""
    coords: List[Tuple[float, float, float]] = []
    with open(path, "r") as fh:
        for line in fh:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            if ca_only and line[12:16].strip() != "CA":
                continue
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            coords.append((x, y, z))

    if not coords:
        raise ValueError(f"{path}: no atoms found (ca_only={ca_only})")
    return np.asarray(coords, dtype=np.float32)


def euler_grid(step_deg: float) -> np.ndarray:
    """Euler grid (psi, theta, phi) in radians. psi, phi in [0,360); theta in [0,180]."""
    step = float(step_deg)
    if step <= 0.0:
        raise ValueError("Euler step must be > 0")
    psi_vals = np.arange(0.0, 360.0, step, dtype=np.float64)
    theta_vals = np.arange(0.0, 180.0 + 1e-6, step, dtype=np.float64)
    phi_vals = np.arange(0.0, 360.0, step, dtype=np.float64)

    PSI, THETA, PHI = np.meshgrid(psi_vals, theta_vals, phi_vals, indexing="ij")
    eulers_deg = np.stack([PSI, THETA, PHI], axis=-1).reshape(-1, 3)
    return np.deg2rad(eulers_deg).astype(np.float32)


def wrap_voxel_shift(idx: Tuple[int, int, int], shape: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """Convert FFT index (0..N-1) to signed shift in voxels (-N/2..N/2)."""
    nz, ny, nx = shape
    z, y, x = idx

    def wrap(i: int, n: int) -> int:
        return i if i <= n // 2 else i - n

    return wrap(z, nz), wrap(y, ny), wrap(x, nx)


def build_freq_filter_torch(shape: Tuple[int, int, int],
                            sigma_vox: float,
                            corr_mode: int,
                            device: torch.device) -> torch.Tensor:
    """
    Fourier-space filter:
      corr_mode 0: Gaussian exp(-σ² k² / 2)
      corr_mode 1: LoG      -k² exp(-σ² k² / 2), with DC set to 0.
    """
    nz, ny, nx = shape
    kz = 2.0 * math.pi * torch.fft.fftfreq(nz, d=1.0, device=device, dtype=torch.float32)
    ky = 2.0 * math.pi * torch.fft.fftfreq(ny, d=1.0, device=device, dtype=torch.float32)
    kx = 2.0 * math.pi * torch.fft.fftfreq(nx, d=1.0, device=device, dtype=torch.float32)

    KZ, KY, KX = torch.meshgrid(kz, ky, kx, indexing="ij")
    k2 = KX ** 2 + KY ** 2 + KZ ** 2
    sigma2 = float(sigma_vox) * float(sigma_vox)
    base = torch.exp(-0.5 * sigma2 * k2)

    if corr_mode == 0:
        F = base
    else:
        F = -k2 * base
        F[0, 0, 0] = 0.0

    return F.to(torch.complex64)


def prepare_target_torch(em_map: Map3D,
                         res: float,
                         cutoff: float,
                         corr_mode: int,
                         device: torch.device):
    """Precompute filtered FFTs and masks for the target map."""
    lo = torch.as_tensor(em_map.data, dtype=torch.float32, device=device)
    dx, dy, dz = em_map.voxel

    if cutoff > 0.0:
        lo_thr = torch.where(lo < cutoff, torch.zeros_like(lo), lo)
    else:
        lo_thr = lo

    nz, ny, nx = lo_thr.shape
    sigma_vox = res / (2.0 * dx * math.sqrt(3.0))

    F_filter = build_freq_filter_torch((nz, ny, nx), sigma_vox, corr_mode, device)

    F_lo = torch.fft.fftn(lo_thr, dim=(0, 1, 2))
    lo_filt = torch.fft.ifftn(F_lo * F_filter, dim=(0, 1, 2)).real

    mask = (lo_thr > 0.0).to(torch.float32)

    normA = torch.sqrt(torch.sum(lo_filt * lo_filt)) + 1e-8
    A_normed = lo_filt / normA

    A_masked = A_normed * mask
    FA = torch.fft.fftn(A_masked, dim=(0, 1, 2))

    return FA.to(torch.complex64), F_filter, mask, A_normed


def euler_zyz_matrix_torch(angles: torch.Tensor) -> torch.Tensor:
    """
    Batched Z-Y-Z Euler rotation matrices.
    angles: (B,3) with columns (psi, theta, phi)
    returns: (B,3,3)
    """
    psi = angles[:, 0]
    theta = angles[:, 1]
    phi = angles[:, 2]

    c1, s1 = torch.cos(psi), torch.sin(psi)
    c2, s2 = torch.cos(theta), torch.sin(theta)
    c3, s3 = torch.cos(phi), torch.sin(phi)

    # Rz(psi)
    Rz1 = torch.zeros((angles.shape[0], 3, 3), dtype=torch.float32, device=angles.device)
    Rz1[:, 0, 0] = c1
    Rz1[:, 0, 1] = -s1
    Rz1[:, 1, 0] = s1
    Rz1[:, 1, 1] = c1
    Rz1[:, 2, 2] = 1.0

    # Ry(theta)
    Ry = torch.zeros_like(Rz1)
    Ry[:, 0, 0] = c2
    Ry[:, 0, 2] = s2
    Ry[:, 1, 1] = 1.0
    Ry[:, 2, 0] = -s2
    Ry[:, 2, 2] = c2

    # Rz(phi)
    Rz2 = torch.zeros_like(Rz1)
    Rz2[:, 0, 0] = c3
    Rz2[:, 0, 1] = -s3
    Rz2[:, 1, 0] = s3
    Rz2[:, 1, 1] = c3
    Rz2[:, 2, 2] = 1.0

    return torch.bmm(torch.bmm(Rz1, Ry), Rz2)


def project_atoms_to_grid_soft_torch(
    coords_centered: torch.Tensor,
    shape: Tuple[int, int, int],
    voxel: Tuple[float, float, float],
) -> torch.Tensor:
    """
    Differentiable trilinear splatting into a voxel grid.
    Returns occ: (B,nz,ny,nx) float32.
    """
    B, N, _ = coords_centered.shape
    nz, ny, nx = shape
    dx, dy, dz = voxel
    device = coords_centered.device

    cx = (nx - 1) * dx / 2.0
    cy = (ny - 1) * dy / 2.0
    cz = (nz - 1) * dz / 2.0
    center = torch.tensor([cx, cy, cz], dtype=torch.float32, device=device)

    xyz = coords_centered + center[None, None, :]

    ix_f = xyz[..., 0] / dx
    iy_f = xyz[..., 1] / dy
    iz_f = xyz[..., 2] / dz

    ix0 = torch.floor(ix_f).to(torch.int64)
    iy0 = torch.floor(iy_f).to(torch.int64)
    iz0 = torch.floor(iz_f).to(torch.int64)

    tx = ix_f - ix0.to(torch.float32)
    ty = iy_f - iy0.to(torch.float32)
    tz = iz_f - iz0.to(torch.float32)

    ix1 = ix0 + 1
    iy1 = iy0 + 1
    iz1 = iz0 + 1

    wx0 = 1.0 - tx
    wy0 = 1.0 - ty
    wz0 = 1.0 - tz
    wx1 = tx
    wy1 = ty
    wz1 = tz

    nvox = nz * ny * nx
    occ_flat = torch.zeros((B, nvox), dtype=torch.float32, device=device)

    def scatter_corner(ix, iy, iz, w):
        valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
        w = w * valid.to(torch.float32)

        ix_s = ix.clamp(0, nx - 1)
        iy_s = iy.clamp(0, ny - 1)
        iz_s = iz.clamp(0, nz - 1)

        flat = iz_s * (ny * nx) + iy_s * nx + ix_s
        occ_flat.scatter_add_(dim=1, index=flat, src=w)

    scatter_corner(ix0, iy0, iz0, wx0 * wy0 * wz0)
    scatter_corner(ix1, iy0, iz0, wx1 * wy0 * wz0)
    scatter_corner(ix0, iy1, iz0, wx0 * wy1 * wz0)
    scatter_corner(ix1, iy1, iz0, wx1 * wy1 * wz0)
    scatter_corner(ix0, iy0, iz1, wx0 * wy0 * wz1)
    scatter_corner(ix1, iy0, iz1, wx1 * wy0 * wz1)
    scatter_corner(ix0, iy1, iz1, wx0 * wy1 * wz1)
    scatter_corner(ix1, iy1, iz1, wx1 * wy1 * wz1)

    return occ_flat.view(B, nz, ny, nx)
