"""CLOUDY ionisation-fraction interpolator (single canonical copy).

The HDF5 table is opened once per process and the interpolator cached.
"""

from __future__ import annotations

from typing import Optional

import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from . import config

# (element, ion) -> RegularGridInterpolator over (log nH, log Z/Zsun, log T)
_INTERP_CACHE: dict[tuple[str, int], RegularGridInterpolator] = {}


def _load_interpolator(element: str, ion: int) -> RegularGridInterpolator:
    key = (element, ion)
    if key in _INTERP_CACHE:
        return _INTERP_CACHE[key]
    table = config.load()["cloudy"]["table"]
    with h5py.File(table, "r") as f:
        temptab = np.asarray(f.attrs["temp"])    # log K
        mettab = np.asarray(f.attrs["metal"])    # log solar
        denstab = np.asarray(f.attrs["dens"])    # log cm^-3
        lumall = np.asarray(f[element])          # log(ion fraction)
    lumtab = lumall[ion, 0, :, :, :]             # z = 0 slice
    interp = RegularGridInterpolator(
        (denstab, mettab, temptab),
        lumtab,
        method="linear",
        bounds_error=False,
        fill_value=0.0,
    )
    _INTERP_CACHE[key] = interp
    return interp


def ion_fraction(
    nH_cm3: np.ndarray,
    T_K: np.ndarray,
    Z_solar: np.ndarray,
    element: Optional[str] = None,
    ion: Optional[int] = None,
) -> np.ndarray:
    """Return the LOG ionisation fraction for the requested ion.

    Inputs are LINEAR (cm^-3, K, solar units); the function takes their
    log internally.
    Defaults to the configured (element, ion); pass overrides explicitly
    for non-OVII work.
    """
    if element is None or ion is None:
        cfg = config.load()["cloudy"]
        element = element or cfg["element"]
        ion = cfg["ion"] if ion is None else ion
    interp = _load_interpolator(element, ion)
    pts = np.column_stack(
        (np.log10(nH_cm3), np.log10(Z_solar), np.log10(T_K))
    )
    return interp(pts)
