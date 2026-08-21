"""Outflow + radial-velocity utilities (consumed by F07 and F08).

Stubs to be filled in from `Cutouts/`/`Velocity_Dispersion/` once stages
01–03 are wired and tested. The signatures here are deliberately frozen
so downstream stages can import them without churn.
"""

from typing import Tuple

import numpy as np


def radial_velocity(
    coords_kpc: np.ndarray, vels_kms: np.ndarray, group_pos_kpc: np.ndarray
) -> np.ndarray:
    """Halo-centric radial velocity (km/s, positive = outflow)."""
    r = coords_kpc - group_pos_kpc[None, :]
    r_norm = np.linalg.norm(r, axis=1)
    r_norm = np.where(r_norm == 0, 1.0, r_norm)
    return np.einsum("ij,ij->i", vels_kms, r) / r_norm


def outflow_mask(
    v_radial_kms: np.ndarray, threshold_kms: float = 0.0
) -> np.ndarray:
    """Boolean mask for outflowing cells (``v_r > threshold``)."""
    return v_radial_kms > threshold_kms


def shell_histogram(
    coords_kpc: np.ndarray,
    vels_kms: np.ndarray,
    group_pos_kpc: np.ndarray,
    weights: np.ndarray,
    *,
    r_edges_kpc: np.ndarray,
    v_edges_kms: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2-D histogram of (r, v_radial) weighted by ``weights``.

    Returns ``(hist, r_edges, v_edges)``. Used by F08 for the radial-
    velocity histogram plot.
    """
    vr = radial_velocity(coords_kpc, vels_kms, group_pos_kpc)
    r = np.linalg.norm(coords_kpc - group_pos_kpc[None, :], axis=1)
    h, re, ve = np.histogram2d(
        r, vr, bins=[r_edges_kpc, v_edges_kms], weights=weights
    )
    return h, re, ve
