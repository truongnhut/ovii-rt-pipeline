"""2-D histogram + radial-profile helpers (line-of-sight = configurable axis).

Replaces the per-script `make_prof`, `make_prof_eh`, `d2_hist`, and
`make_prof` (sample-table variant) functions with one set of helpers.
The line-of-sight axis is configurable; default = ``x`` (paper fiducial).
"""

from typing import Tuple

import numpy as np


def project(
    coords_kpc: np.ndarray, axis: str = "x"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split a (N, 3) array into (line-of-sight, sky_h, sky_v).

    Returns ``(los, sky1, sky2)`` so callers can do
    ``r_proj = sqrt(sky1**2 + sky2**2)`` regardless of axis choice.
    """
    if axis == "x":
        return coords_kpc[:, 0], coords_kpc[:, 1], coords_kpc[:, 2]
    if axis == "y":
        return coords_kpc[:, 1], coords_kpc[:, 0], coords_kpc[:, 2]
    if axis == "z":
        return coords_kpc[:, 2], coords_kpc[:, 0], coords_kpc[:, 1]
    raise ValueError(f"axis must be one of x/y/z, got {axis!r}")


def hist2d(
    sky1_kpc: np.ndarray,
    sky2_kpc: np.ndarray,
    weights: np.ndarray,
    side_kpc: float,
    numcell: int,
) -> np.ndarray:
    """Weighted 2-D histogram on a ``side_kpc`` x ``side_kpc`` grid.

    Output is **per kpc^2** (i.e. divided by cell area). Returns the
    2-D map only — the caller already knows the grid geometry.
    """
    range0 = [-side_kpc / 2.0, side_kpc / 2.0]
    h, _, _ = np.histogram2d(
        sky1_kpc, sky2_kpc,
        bins=numcell,
        range=[range0, range0],
        weights=weights,
    )
    cell_area = (side_kpc / numcell) ** 2  # kpc^2
    return h / cell_area


def radial_profile(
    sky1_kpc: np.ndarray,
    sky2_kpc: np.ndarray,
    weights: np.ndarray,
    *,
    nbins: int,
    rmax_kpc: float,
    cumulative: bool = False,
    rnorm: float = 1.0,
) -> dict:
    """Sky-plane radial profile of ``sum(weights)``.

    - ``cumulative=False`` → surface density per annulus.
    - ``cumulative=True``  → enclosed sum within radius (used to derive
      ``R90``).
    - ``rnorm`` divides the input radius (e.g. pass ``r500`` to get
      profiles in units of R500).

    Returns ``{"rr": bin_centres, "dens": values}``.
    """
    rr_s = np.sqrt(sky1_kpc ** 2 + sky2_kpc ** 2) / rnorm
    edges = np.linspace(0.0, rmax_kpc / rnorm, nbins + 1)
    rmin = edges[0]
    out = np.empty(nbins)
    centres = np.empty(nbins)
    for i in range(nbins):
        rri = edges[i + 1]
        if cumulative:
            mask = rr_s <= rri
            out[i] = weights[mask].sum()
        else:
            mask = (rr_s > rmin) & (rr_s <= rri)
            area = np.pi * (rri ** 2 - rmin ** 2)  # in (rnorm)^2
            out[i] = weights[mask].sum() / area
        centres[i] = 0.5 * (rri + rmin)
        rmin = rri
    return {"rr": centres, "dens": out}


def r90_from_cumulative(rr: np.ndarray, cum_norm: np.ndarray) -> float:
    """Return the radius enclosing 90% of a normalised cumulative profile."""
    return float(np.interp(0.9, cum_norm, rr))
