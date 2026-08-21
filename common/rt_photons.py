"""Readers for OVII_RT photon lists + aperture luminosity helpers.

A photon list HDF5 contains ``lspx/lspy/lspz`` in box-fraction units and
either ``weight`` (intrinsic) or ``weight_peeling`` (scattered) in units
of 1e42 erg/s. This module centralises the unit conversion + sky-aperture
selection that was open-coded in ``General/read_tng50.py`` and
``Gas_Properties/gas_func.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union

import h5py
import numpy as np

from . import constants
from .projections import project


@dataclass
class PhotonList:
    """Photon coordinates relative to the halo centre, in physical kpc."""
    los: np.ndarray   # along line-of-sight axis
    sky1: np.ndarray  # plane-of-sky horizontal
    sky2: np.ndarray  # plane-of-sky vertical
    lum: np.ndarray   # erg / s per photon

    def sky_radius(self) -> np.ndarray:
        return np.sqrt(self.sky1 ** 2 + self.sky2 ** 2)


def load_photons(
    path: Union[str, Path],
    group_pos_ckpch: np.ndarray,
    weight_key: str,
    *,
    axis: str = "x",
    box_kpch: Optional[float] = None,
    hubble_h: Optional[float] = None,
) -> PhotonList:
    """Read one ``input.hdf5`` or ``peeling.hdf5_0`` and return centred kpc coords.

    ``weight_key`` is ``"weight"`` for intrinsic, ``"weight_peeling"`` for
    scattered. The returned coordinates are halo-centric, in physical kpc.
    """
    box_kpch = constants.SIM_BOX_KPCH if box_kpch is None else box_kpch
    hh = constants.HUBBLE_H if hubble_h is None else hubble_h
    with h5py.File(path, "r") as f:
        # photon coords in box-fraction; multiply by box size, subtract halo
        # centre (ckpc/h), then divide by h to get physical kpc.
        coords = np.column_stack((
            np.asarray(f["lspx"]),
            np.asarray(f["lspy"]),
            np.asarray(f["lspz"]),
        )) * box_kpch
        coords -= np.asarray(group_pos_ckpch)[None, :]
        coords /= hh
        lum = np.asarray(f[weight_key]) * 1.0e42  # erg/s
    los, s1, s2 = project(coords, axis=axis)
    return PhotonList(los=los, sky1=s1, sky2=s2, lum=lum)


def aperture_luminosity(
    photons: PhotonList, r_min_kpc: float, r_max_kpc: float
) -> float:
    """Sum photon luminosities in an annulus on the sky."""
    r = photons.sky_radius()
    mask = (r >= r_min_kpc) & (r < r_max_kpc)
    return float(photons.lum[mask].sum())


def photon_energies_eV(path: Union[str, Path]) -> np.ndarray:
    """Per-photon energy in eV, derived from the ``lambda`` offset dataset::

        E [eV] = ATOEV / (OVIIR_LAMBDA0_A + photon["lambda"])

    where ``photon["lambda"]`` is the wavelength offset from line centre in Å.
    """
    with h5py.File(path, "r") as f:
        lam = np.asarray(f["lambda"])
    return constants.ATOEV / (constants.OVIIR_LAMBDA0_A + lam)


def aperture_spectrum(
    path: Union[str, Path],
    group_pos_ckpch: np.ndarray,
    r_min_kpc: float,
    r_max_kpc: float,
    *,
    weight_key: str = "weight_peeling",
    axis: str = "x",
    nbins: int = 50,
    energy_range_eV: tuple[float, float] | None = None,
) -> dict:
    """Binned energy spectrum + Gaussian moments inside an annulus.

    Rather than dumping raw photon lists per aperture, only what every
    plot needs is kept:
        * the 50-bin spectrum F(E) in erg/s/eV (divided by ``dE`` per bin)
        * the flux-weighted mean and rms (mu_E, sigma_E) in eV
    Returns ``{"E": bin_centres, "F": flux_per_eV, "mu_E", "sigma_E", "dE"}``.

    When ``energy_range_eV`` is None the histogram uses numpy's auto-range
    over the photons inside the aperture; pass an explicit (Emin, Emax)
    for cross-halo comparisons.
    """
    photons = load_photons(path, group_pos_ckpch, weight_key, axis=axis)
    energies = photon_energies_eV(path)
    r = photons.sky_radius()
    mask = (r >= r_min_kpc) & (r < r_max_kpc)
    E = energies[mask]
    w = photons.lum[mask]
    if w.sum() == 0 or E.size == 0:
        return {
            "E": np.zeros(nbins), "F": np.zeros(nbins),
            "mu_E": 0.0, "sigma_E": 0.0, "dE": 0.0,
        }
    mu = float((E * w).sum() / w.sum())
    sigma = float(np.sqrt(((E - mu) ** 2 * w).sum() / w.sum()))
    rng = energy_range_eV if energy_range_eV is not None else (E.min(), E.max())
    F, edges = np.histogram(E, bins=nbins, range=rng, weights=w)
    dE = float(edges[1] - edges[0])
    centres = 0.5 * (edges[:-1] + edges[1:])
    return {
        "E": centres,
        "F": F / dE,           # erg/s -> erg/s/eV
        "mu_E": mu,
        "sigma_E": sigma,
        "dE": dE,
    }
