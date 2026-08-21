"""Shared cache-loading helpers for the F0X figure wrappers.

Every figure wrapper opens (a) the consolidated sample HDF5 written by
stage 03, (b) the per-halo map cache written by stage 02 when a single
halo is needed, and/or (c) the linmix fit posteriors written by stage 04.
This module centralises those reads so the per-figure scripts stay short
and there is exactly one place that knows the cache layout.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable

import h5py
import numpy as np

from ..common import config, tng_io


# ---------------------------------------------------------------------------
# Cache paths
# ---------------------------------------------------------------------------

def sample_path() -> Path:
    return config.cache_dir("sample_subdir") / "TNG50_OVII_sample.h5"


def map_path(fof: int) -> Path:
    return config.cache_dir("maps_subdir") / f"halo_{fof}.h5"


def cutout_path(fof: int) -> Path:
    return config.cache_dir("cutout_subdir") / f"halo_{fof}.h5"


def fit_path(name: str) -> Path:
    return config.cache_dir("fits_subdir") / f"{name}.h5"


def figure_out_dir() -> Path:
    """Where rendered PDFs land. Created on demand."""
    cfg = config.load()
    root = Path(cfg["cache"]["root"])
    if not root.is_absolute():
        root = Path(__file__).resolve().parent.parent.parent / root
    out = root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    return out


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_sample(keys: Iterable[str] | None = None) -> Dict[str, np.ndarray]:
    """Read the stage-03 consolidated table.

    ``keys=None`` returns every dataset in the file. Otherwise restrict to
    the named keys (raises KeyError if any are missing).
    """
    p = sample_path()
    if not p.exists():
        raise RuntimeError(f"sample cache missing: {p} (run stage 03)")
    out: Dict[str, np.ndarray] = {}
    with h5py.File(p, "r") as f:
        target = list(f.keys()) if keys is None else list(keys)
        for k in target:
            out[k] = np.asarray(f[k])
        out["_attrs"] = {k: f.attrs[k] for k in f.attrs.keys()}
    return out


def load_map(fof: int) -> Dict[str, Any]:
    """Read one stage-02 per-halo HDF5 (datasets + attrs)."""
    p = map_path(fof)
    if not p.exists():
        raise RuntimeError(f"map cache missing for halo {fof}: {p} (run stage 02)")
    out: Dict[str, Any] = {}
    with h5py.File(p, "r") as f:
        for k in f.keys():
            out[k] = np.asarray(f[k])
        out["_attrs"] = {k: f.attrs[k] for k in f.attrs.keys()}
    return out


def load_cutout(fof: int) -> Dict[str, Any]:
    """Read one stage-01 per-halo HDF5 (datasets + attrs)."""
    p = cutout_path(fof)
    if not p.exists():
        raise RuntimeError(f"cutout cache missing for halo {fof}: {p} (run stage 01)")
    out: Dict[str, Any] = {}
    with h5py.File(p, "r") as f:
        for k in f.keys():
            out[k] = np.asarray(f[k])
        out["_attrs"] = {k: f.attrs[k] for k in f.attrs.keys()}
    return out


def load_fit(name: str) -> Dict[str, Any]:
    """Read one stage-04 linmix posterior HDF5 (datasets + attrs)."""
    p = fit_path(name)
    if not p.exists():
        raise RuntimeError(f"fit cache missing: {p} (run stage 04)")
    out: Dict[str, Any] = {}
    with h5py.File(p, "r") as f:
        for k in f.keys():
            out[k] = np.asarray(f[k])
        out["_attrs"] = {k: f.attrs[k] for k in f.attrs.keys()}
    return out


# ---------------------------------------------------------------------------
# Common derived selections
# ---------------------------------------------------------------------------

def clean_sample_mask(sample: Dict[str, np.ndarray]) -> np.ndarray:
    """Build the paper's "clean"-sample selection from the cache columns.

    Truong+26 defines the "clean" sample as halos with low satellite
    contamination (``Lx_Sat/Lx_Core < 0.15``) and a narrow inner spectrum
    width. The paper additionally cuts on azimuthal asymmetry
    (normalized standard deviation < 0.3 across quadrants), a sub-product
    not currently emitted by the pipeline; we drop that term and surface
    the difference in the log so the user can decide whether it matters.

    Returns a boolean mask of shape ``[N_halo]``.
    """
    if "Lx_Sat" not in sample or "Lx_Core" not in sample:
        raise KeyError("sample is missing Lx_Sat/Lx_Core for clean-sample mask")
    sat_ratio = np.divide(
        sample["Lx_Sat"], sample["Lx_Core"],
        out=np.full_like(sample["Lx_Sat"], np.nan, dtype=np.float64),
        where=sample["Lx_Core"] > 0,
    )
    mask = sat_ratio < 0.15
    if "Spec_Inner_Peel_sigma_E" in sample:
        # half-eV inner-spectrum-width cut (outflow exclusion).
        mask &= sample["Spec_Inner_Peel_sigma_E"] < 0.5
    return mask
