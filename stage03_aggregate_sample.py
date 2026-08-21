"""Stage 03 — aggregate per-halo maps into one sample table.

Reads only ``cache/maps/halo_<FoF>.h5`` files (no re-glob over
``OVII_RT/`` and no snapshot I/O), and writes::

    cache/sample/TNG50_OVII_sample.h5
        FoF_ID, IDs, M200, R200, R500, R_e, Mstel_2Re, Mtot, Ms30pkpc,
        SFR, sSFR, Mbh, R90,
        Enhancing_Ratio, Lx_Inner_*, Lx_Outer_*, Lx_Sat, Lx_Core,
        MO7_R200, MO7_R500_R200, MO7_0.5_1R500,
        Profile_Radius (1-D), OVIIr_Profile (2-D, [N_halo, 50]),
        OVIIr_Profile_Intrinsic, OVIIr_Profile_RT, Mgas_Profile, MO7_Profile,
        Prof_Radius_R500, OVIIr_Profile_Cum,
        Spec_*_E / Spec_*_F  (2-D per aperture × variant),
        Spec_*_mu / Spec_*_sigma / Spec_*_dE  (1-D per aperture × variant)

Every figure script consumes only this file plus, when a single-halo
example is needed, the matching ``cache/maps/halo_<FoF>.h5``.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np

from .common import config, tng_io  # noqa: F401

SCHEMA_VERSION = 1

# Scalar bookkeeping fields stored per-halo as a 1-D array.
# Order is deterministic (matters for reproducibility / diff-ing the cache).
_SCALAR_FIELDS: tuple[str, ...] = (
    "Num_fof", "IDs", "Mtot", "M200", "Ms30pkpc", "Mstel_2Re",
    "R200", "R500", "R_e", "Mbh", "SFR", "sSFR",
    "Lx_Inner_NoScatter", "Lx_Outer_NoScatter",
    "Lx_Inner_Scatter", "Lx_Outer_Scatter",
    "Enhancing_Ratio", "Lx_Sat", "Lx_Core", "R90",
    "MO7_R200", "MO7_0.5_1R500", "MO7_R500_R200",
)

# 1-D-per-halo profile fields (each halo contributes a length-50 array).
# Stored as 2-D arrays with shape [N_halo, n_bins].
_PROFILE_FIELDS: tuple[str, ...] = (
    "OVIIr_Profile_Intrinsic", "OVIIr_Profile_RT",
    "Mgas_Profile", "MO7_Profile",
    "OVIIr_Profile_Cum",
)

# Aperture-spectrum tags (same naming as stage 02). Each tag has E and F
# datasets (1-D per halo → 2-D after aggregation) and three 0-D attrs
# (mu_E, sigma_E, dE → 1-D per halo after aggregation).
_SPEC_TAGS: tuple[str, ...] = (
    "Spec_Inner_Peel", "Spec_Outer_Peel",
    "Spec_Inner_Intr", "Spec_Outer_Intr",
)


def _list_halo_files(maps_dir: Path) -> list[Path]:
    """Return ``halo_<FoF>.h5`` files under ``maps_dir`` sorted by FoF id."""
    files = list(maps_dir.glob("halo_*.h5"))

    def fof_of(p: Path) -> int:
        return int(p.stem.split("_")[1])

    files.sort(key=fof_of)
    return files


def _read_one(path: Path) -> Dict[str, Any]:
    """Load every scalar / profile / spectrum we need from one halo file."""
    out: Dict[str, Any] = {}
    with h5py.File(path, "r") as f:
        # FoF id is on the file's attrs as ground truth (Num_fof dataset matches).
        out["FoF_ID"] = int(f.attrs["FoF_ID"])

        for k in _SCALAR_FIELDS:
            out[k] = float(np.asarray(f[k]).item()) if k != "Num_fof" else int(np.asarray(f[k]).item())

        # 1-D radius axes (assumed identical across halos — verified by caller).
        out["Prof_Radius"] = np.asarray(f["Prof_Radius"], dtype=np.float64)
        out["Prof_Radius_R500"] = np.asarray(f["Prof_Radius_R500"], dtype=np.float64)

        for k in _PROFILE_FIELDS:
            out[k] = np.asarray(f[k], dtype=np.float64)

        for tag in _SPEC_TAGS:
            out[f"{tag}_E"] = np.asarray(f[f"{tag}_E"], dtype=np.float64)
            out[f"{tag}_F"] = np.asarray(f[f"{tag}_F"], dtype=np.float64)
            out[f"{tag}_mu_E"] = float(f.attrs[f"{tag}_mu_E"])
            out[f"{tag}_sigma_E"] = float(f.attrs[f"{tag}_sigma_E"])
            out[f"{tag}_dE"] = float(f.attrs[f"{tag}_dE"])
    return out


def _stack(rows: List[Dict[str, Any]], key: str) -> np.ndarray:
    """Vertically stack a per-halo 1-D array key → 2-D ``[N_halo, n_bins]``."""
    return np.vstack([r[key] for r in rows])


def _aggregate(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pack the per-halo dictionaries into the wide arrays the cache stores."""
    n = len(rows)
    if n == 0:
        raise RuntimeError("stage 03: no halo files found in cache/maps/")

    out: Dict[str, Any] = {}
    out["FoF_ID"] = np.asarray([r["FoF_ID"] for r in rows], dtype=np.int64)

    for k in _SCALAR_FIELDS:
        dtype = np.int64 if k == "Num_fof" else np.float64
        out[k] = np.asarray([r[k] for r in rows], dtype=dtype)

    # Radius axes — must be identical across halos (same nbins / rmax_kpc /
    # R500-normalisation policy). Take row 0 and check the rest match.
    rad = rows[0]["Prof_Radius"]
    rad_r500 = rows[0]["Prof_Radius_R500"]
    for i, r in enumerate(rows[1:], 1):
        if r["Prof_Radius"].shape != rad.shape or not np.allclose(r["Prof_Radius"], rad):
            raise RuntimeError(
                f"stage 03: Prof_Radius mismatch at halo {r['FoF_ID']} "
                f"(row {i}); regenerate maps with consistent profile.nbins/rmax_kpc."
            )
        if (r["Prof_Radius_R500"].shape != rad_r500.shape
                or not np.allclose(r["Prof_Radius_R500"], rad_r500)):
            raise RuntimeError(
                f"stage 03: Prof_Radius_R500 mismatch at halo {r['FoF_ID']} (row {i})."
            )
    out["Profile_Radius"] = rad
    out["Prof_Radius_R500"] = rad_r500

    for k in _PROFILE_FIELDS:
        out[k] = _stack(rows, k)

    # Alias: figure scripts read "OVIIr_Profile" expecting the
    # cumulative-normalised-intrinsic profile.
    out["OVIIr_Profile"] = out["OVIIr_Profile_Cum"]

    # Spectra: stack E and F into 2-D, mu/sigma/dE into 1-D.
    for tag in _SPEC_TAGS:
        out[f"{tag}_E"] = _stack(rows, f"{tag}_E")
        out[f"{tag}_F"] = _stack(rows, f"{tag}_F")
        for s in ("mu_E", "sigma_E", "dE"):
            out[f"{tag}_{s}"] = np.asarray(
                [r[f"{tag}_{s}"] for r in rows], dtype=np.float64
            )
    return out


def _write(out_path: Path, packed: Dict[str, Any], n_halo: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()
    with h5py.File(out_path, "w") as fw:
        fw.attrs["SCHEMA_VERSION"] = SCHEMA_VERSION
        fw.attrs["N_halo"] = n_halo
        fw.attrs["source"] = "pipeline.stage03_aggregate_sample"
        for key, val in packed.items():
            fw.create_dataset(key, data=np.asarray(val))


def main() -> None:
    sample = tng_io.discover_halo_sample()
    maps_dir = config.cache_dir("maps_subdir")
    out_path = config.cache_dir("sample_subdir") / "TNG50_OVII_sample.h5"

    files = _list_halo_files(maps_dir)
    if not files:
        raise RuntimeError(
            f"stage 03: no halo_*.h5 found in {maps_dir}; run stage 02 first."
        )
    on_disk_fofs = {int(p.stem.split("_")[1]) for p in files}
    expected_fofs = set(int(x) for x in sample.tolist())
    missing = sorted(expected_fofs - on_disk_fofs)
    if missing:
        # Don't fail — stage 02 may have skipped halos with missing inputs.
        # Just surface it so the user can decide whether to rerun.
        print(
            f"[stage 03] warning: {len(missing)} halos in OVII_RT cutout glob "
            f"have no map cache (e.g. FoF {missing[:5]}); aggregating "
            f"{len(files)} available halos.",
            flush=True,
        )

    print(
        f"[stage 03] aggregating {len(files)} halos from {maps_dir} -> {out_path}",
        flush=True,
    )

    t0 = time.time()
    rows: List[Dict[str, Any]] = []
    for i, p in enumerate(files, 1):
        try:
            rows.append(_read_one(p))
        except (OSError, KeyError) as e:
            print(f"[stage 03] {p.name}: skipping ({e})", flush=True)
            continue
        if i % 25 == 0 or i == len(files):
            print(f"[stage 03] read {i}/{len(files)}", flush=True)

    packed = _aggregate(rows)
    _write(out_path, packed, n_halo=len(rows))
    print(
        f"[stage 03] wrote {out_path} "
        f"(N_halo={len(rows)}, schema_version={SCHEMA_VERSION}) "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
