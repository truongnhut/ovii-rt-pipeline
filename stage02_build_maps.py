"""Stage 02 — per-halo maps, profiles, aperture luminosities, and spectra.

Consolidates the per-halo work of ``Gas_Properties/{read_main,gas_func}.py``,
``General/read_tng50.py`` (per-halo loop), ``Spectrum/All_Spectra/...``,
and ``Velocity_Dispersion/All_Halos/...`` into ONE driver that writes::

    cache/maps/halo_<FoF>.h5
        # ----- maps (x-axis projection only; (sky1, sky2) = (y, z)) -----
        Map_OVIIr_RT          # scattered    (peeling.hdf5_0; weight_peeling)
        Map_OVIIr_Intrinsic   # intrinsic    (input.hdf5;     weight)
        Map_OVIIr_Novel       # no-vbulk RT  (v4novel_cutout/peeling.hdf5_0)
                              # — written only if the novel cutout exists
        Map_Mgas, Map_MO, Map_MO7   # CLOUDY-based gas/oxygen/OVII column maps
                                    # weighted by particle mass (Msol/kpc^2)
        Map_MO7_Sat, Map_MO7_Core   # MO7 split by satellite flag (used by F05)
        # ----- radial profiles (1-D, 50 bins out to 500 kpc unless noted) -----
        Prof_Radius (kpc),
        OVIIr_Profile_Intrinsic, OVIIr_Profile_RT  # surface density (erg/s/kpc^2)
        Mgas_Profile, MO7_Profile                  # surface density (Msol/kpc^2)
        # ----- cumulative-then-normalised intrinsic L profile (used for R90) -----
        Prof_Radius_R500    # in units of R500
        OVIIr_Profile_Cum   # cumulative L(<r) / L(<R500), 50 bins to R500
        # ----- halo bookkeeping (passed through as scalars / attrs) -----
        Num_fof, IDs (subID), M200, R200, R500, Mtot (=M_FoF), Ms30pkpc,
        Mstel_2Re, R_e, Mbh, SFR, sSFR
        # ----- aperture luminosities -----
        Lx_Inner_NoScatter, Lx_Outer_NoScatter,
        Lx_Inner_Scatter,   Lx_Outer_Scatter,
        Enhancing_Ratio = Lx_Outer_Scatter / Lx_Inner_Scatter,
        Lx_Sat, Lx_Core, R90 (in R500)
        # ----- aperture-integrated MO7 (3-D) -----
        MO7_R200, MO7_0.5_1R500, MO7_R500_R200
        # ----- aperture spectra (50 bins each) -----
        Spec_Inner_Peel_E,  Spec_Inner_Peel_F, +mu/sigma/dE attrs
        Spec_Outer_Peel_E,  Spec_Outer_Peel_F, +mu/sigma/dE attrs
        Spec_Inner_Intr_E,  Spec_Inner_Intr_F, +mu/sigma/dE attrs
        Spec_Outer_Intr_E,  Spec_Outer_Intr_F, +mu/sigma/dE attrs

Aperture conventions:
    * inner sky aperture = sky_r < 0.2 R500     (Lx_Inner / inner spectra)
    * outer sky aperture = R500 < sky_r < R200  (Lx_Outer / outer spectra)
    * 3-D MO7 apertures use SF-cell exclusion (sfr == 0)

Maps + sky apertures use the **plane-of-sky** distance ``sqrt(sky1^2+sky2^2)``
where (sky1, sky2) = (y, z) for the default axis = "x".
The 3-D MO7 apertures use the 3-D distance (matching ``General/gas_func.py``).
"""

from __future__ import annotations

import time
from pathlib import Path

import h5py
import numpy as np

from .common import config, projections, rt_photons, tng_io

SCHEMA_VERSION = 1


# ----------------------------------------------------------------------
# Helper to read the cached cutout produced by stage 01
# ----------------------------------------------------------------------

def _load_cutout(fof: int) -> dict:
    """Open ``cache/cutout/halo_<FoF>.h5`` and return all datasets + attrs."""
    path = config.cache_dir("cutout_subdir") / f"halo_{fof}.h5"
    with h5py.File(path, "r") as f:
        out = {k: np.asarray(f[k]) for k in f.keys()}
        out["_attrs"] = {k: f.attrs[k] for k in f.attrs.keys()}
    return out


# ----------------------------------------------------------------------
# Map builders
# ----------------------------------------------------------------------

def _photon_map(
    photons: rt_photons.PhotonList, side_kpc: float, numcell: int
) -> np.ndarray:
    return projections.hist2d(
        photons.sky1, photons.sky2, photons.lum, side_kpc, numcell
    )


def _mass_map(
    coords_kpc_centred: np.ndarray, weights: np.ndarray, axis: str,
    side_kpc: float, numcell: int,
) -> np.ndarray:
    if coords_kpc_centred.shape[0] == 0:
        return np.zeros((numcell, numcell))
    _, s1, s2 = projections.project(coords_kpc_centred, axis=axis)
    return projections.hist2d(s1, s2, weights, side_kpc, numcell)


# ----------------------------------------------------------------------
# Per-halo driver
# ----------------------------------------------------------------------

def _process_halo(fof: int, cfg: dict) -> str:
    out_path = config.cache_dir("maps_subdir") / f"halo_{fof}.h5"
    if out_path.exists():
        return f"cached: {out_path}"

    cutout = _load_cutout(fof)
    a = cutout["_attrs"]
    group_pos = np.asarray(a["GroupPos"])    # ckpc/h
    r200_ckpch = float(a["Group_R_Crit200"])
    r500_ckpch = float(a["Group_R_Crit500"])
    sub_central = int(a["SubID_Central"])
    hh = float(a["hubble_h"])
    r200_kpc = r200_ckpch / hh
    r500_kpc = r500_ckpch / hh

    side_kpc = float(cfg["map"]["side_kpc"])
    numcell = int(cfg["map"]["numcell"])
    axis = str(cfg["map"]["axis"])
    nprof = int(cfg["profile"]["nbins"])
    rprof = float(cfg["profile"]["rmax_kpc"])
    inner_frac = float(cfg["apertures"]["inner_r500_frac"])

    # ------------------------------------------------------------------
    # Particle (gas-cell) coordinates → physical kpc, halo-centred
    # ------------------------------------------------------------------
    coords_centred_kpc = (cutout["Coordinates"] - group_pos[None, :]) / hh
    _, s1_p, s2_p = projections.project(coords_centred_kpc, axis=axis)
    radial_3d_p = np.linalg.norm(coords_centred_kpc, axis=1)
    sfr = cutout["SFR"]
    mO7 = cutout["MO7"]

    # ------------------------------------------------------------------
    # Mass / oxygen / OVII column maps  (sky projection of cell mass)
    # ------------------------------------------------------------------
    map_mgas = _mass_map(coords_centred_kpc, cutout["Mgas"], axis, side_kpc, numcell)
    map_mO = _mass_map(coords_centred_kpc, cutout["MO"], axis, side_kpc, numcell)
    map_mO7 = _mass_map(coords_centred_kpc, mO7, axis, side_kpc, numcell)

    prof_mgas = projections.radial_profile(
        s1_p, s2_p, cutout["Mgas"], nbins=nprof, rmax_kpc=rprof,
    )["dens"]
    prof_mO7 = projections.radial_profile(
        s1_p, s2_p, mO7, nbins=nprof, rmax_kpc=rprof,
    )["dens"]
    prof_radius = projections.radial_profile(
        s1_p, s2_p, cutout["Mgas"], nbins=nprof, rmax_kpc=rprof,
    )["rr"]

    # 3-D MO7 apertures (SF cells excluded)
    sf0 = sfr == 0
    mask_r200 = sf0 & (radial_3d_p < r200_kpc)
    mask_05_r500 = sf0 & (radial_3d_p > 0.5 * r500_kpc) & (radial_3d_p < r500_kpc)
    mask_r500_r200 = sf0 & (radial_3d_p > r500_kpc) & (radial_3d_p < r200_kpc)
    MO7_R200 = float(mO7[mask_r200].sum())
    MO7_05_1R500 = float(mO7[mask_05_r500].sum())
    MO7_R500_R200 = float(mO7[mask_r500_r200].sum())

    # ------------------------------------------------------------------
    # OVII_RT photon products (intrinsic + scattered)
    # ------------------------------------------------------------------
    cutout_dir = tng_io.cutout_dir(fof)
    intr_path = cutout_dir / cfg["ovii_rt"]["intrinsic_file"]
    peel_path = cutout_dir / cfg["ovii_rt"]["scattered_file"]

    photons_intr = rt_photons.load_photons(intr_path, group_pos, "weight", axis=axis)
    photons_peel = rt_photons.load_photons(peel_path, group_pos, "weight_peeling", axis=axis)

    map_intr = _photon_map(photons_intr, side_kpc, numcell)
    map_rt = _photon_map(photons_peel, side_kpc, numcell)

    # surface-density profile (per annulus)
    prof_intr = projections.radial_profile(
        photons_intr.sky1, photons_intr.sky2, photons_intr.lum,
        nbins=nprof, rmax_kpc=rprof,
    )["dens"]
    prof_rt = projections.radial_profile(
        photons_peel.sky1, photons_peel.sky2, photons_peel.lum,
        nbins=nprof, rmax_kpc=rprof,
    )["dens"]

    # cumulative-then-normalised intrinsic profile (used for R90, in R500 units)
    cum_intr = projections.radial_profile(
        photons_intr.sky1, photons_intr.sky2, photons_intr.lum,
        nbins=nprof, rmax_kpc=r500_kpc, cumulative=True, rnorm=r500_kpc,
    )
    L_at_R500 = cum_intr["dens"][-1] if cum_intr["dens"].size else 0.0
    if L_at_R500 > 0:
        cum_norm = cum_intr["dens"] / L_at_R500
        R90 = projections.r90_from_cumulative(cum_intr["rr"], cum_norm)
    else:
        cum_norm = np.zeros_like(cum_intr["dens"])
        R90 = float("nan")

    # Optional: novel (no-vbulk) cutout — only some halos have one.
    map_novel = None
    novel_dir = tng_io.cutout_dir(fof, novel=True)
    novel_path = novel_dir / cfg["ovii_rt"]["scattered_file"]
    if novel_path.exists():
        try:
            photons_novel = rt_photons.load_photons(
                novel_path, group_pos, "weight_peeling", axis=axis
            )
            map_novel = _photon_map(photons_novel, side_kpc, numcell)
        except (OSError, KeyError) as e:  # pragma: no cover — defensive
            print(f"[stage 02] halo {fof}: skipping novel ({e})")

    # ------------------------------------------------------------------
    # Aperture luminosities (sky apertures, in physical kpc)
    # ------------------------------------------------------------------
    inner_max = inner_frac * r500_kpc
    Lx_Inner_NoScatter = rt_photons.aperture_luminosity(photons_intr, 0.0, inner_max)
    Lx_Outer_NoScatter = rt_photons.aperture_luminosity(photons_intr, r500_kpc, r200_kpc)
    Lx_Inner_Scatter = rt_photons.aperture_luminosity(photons_peel, 0.0, inner_max)
    Lx_Outer_Scatter = rt_photons.aperture_luminosity(photons_peel, r500_kpc, r200_kpc)
    Enhancing_Ratio = (
        Lx_Outer_Scatter / Lx_Inner_Scatter if Lx_Inner_Scatter > 0 else float("nan")
    )

    # Lx_Core / Lx_Sat are derived from the gas-cell OVII mass split by the
    # Sat_Cells flag — the photon list does not preserve a per-photon
    # "is-this-a-satellite" flag. F05 reads these as the satellite-vs-core
    # contribution histograms, matching ``Maps/Satellites_Removal_New``.
    sat_cells = cutout["Sat_Cells"]
    sat_mask = sat_cells == -1
    if np.any(sat_mask):
        map_mO7_sat = _mass_map(
            coords_centred_kpc[sat_mask], mO7[sat_mask], axis, side_kpc, numcell
        )
    else:
        map_mO7_sat = np.zeros_like(map_mO7)
    map_mO7_core = map_mO7 - map_mO7_sat
    Lx_Sat = float(mO7[sat_mask].sum())
    Lx_Core = float(mO7[~sat_mask].sum())

    # ------------------------------------------------------------------
    # Aperture spectra (50 energy bins each)
    # ------------------------------------------------------------------
    spec_in_peel = rt_photons.aperture_spectrum(
        peel_path, group_pos, 0.0, inner_max, weight_key="weight_peeling", axis=axis,
    )
    spec_out_peel = rt_photons.aperture_spectrum(
        peel_path, group_pos, r500_kpc, r200_kpc, weight_key="weight_peeling", axis=axis,
    )
    spec_in_intr = rt_photons.aperture_spectrum(
        intr_path, group_pos, 0.0, inner_max, weight_key="weight", axis=axis,
    )
    spec_out_intr = rt_photons.aperture_spectrum(
        intr_path, group_pos, r500_kpc, r200_kpc, weight_key="weight", axis=axis,
    )

    # ------------------------------------------------------------------
    # Halo bookkeeping (group catalogue + Subfind, single fetch per halo)
    # ------------------------------------------------------------------
    Mtot = float(tng_io.load_halo(fof, "GroupMass") * 1.0e10 / hh)        # Msol
    M200 = float(tng_io.load_halo(fof, "Group_M_Crit200") * 1.0e10 / hh)
    Mstel_2Re = float(tng_io.load_subhalo(sub_central, "SubhaloMassInRadType")[4]
                      * 1.0e10 / hh)
    Ms30pkpc = Mstel_2Re   # alias kept for plot-script compatibility
    Mbh = float(tng_io.load_subhalo(sub_central, "SubhaloBHMass") * 1.0e10 / hh)
    sub_sfr = float(tng_io.load_subhalo(sub_central, "SubhaloSFRinRad"))
    R_e = float(tng_io.load_subhalo(sub_central, "SubhaloHalfmassRadType")[4])
    sSFR = sub_sfr / Mstel_2Re if Mstel_2Re > 0 else float("nan")

    # ------------------------------------------------------------------
    # Write the cache file
    # ------------------------------------------------------------------
    with h5py.File(out_path, "w") as fw:
        fw.attrs["FoF_ID"] = fof
        fw.attrs["sub_central"] = sub_central
        fw.attrs["axis"] = axis
        fw.attrs["side_kpc"] = side_kpc
        fw.attrs["numcell"] = numcell
        fw.attrs["schema_version"] = SCHEMA_VERSION

        # maps
        fw.create_dataset("Map_OVIIr_RT", data=map_rt)
        fw.create_dataset("Map_OVIIr_Intrinsic", data=map_intr)
        if map_novel is not None:
            fw.create_dataset("Map_OVIIr_Novel", data=map_novel)
        fw.create_dataset("Map_Mgas", data=map_mgas)
        fw.create_dataset("Map_MO", data=map_mO)
        fw.create_dataset("Map_MO7", data=map_mO7)
        fw.create_dataset("Map_MO7_Sat", data=map_mO7_sat)
        fw.create_dataset("Map_MO7_Core", data=map_mO7_core)

        # profiles
        fw.create_dataset("Prof_Radius", data=prof_radius)
        fw.create_dataset("OVIIr_Profile_Intrinsic", data=prof_intr)
        fw.create_dataset("OVIIr_Profile_RT", data=prof_rt)
        fw.create_dataset("Mgas_Profile", data=prof_mgas)
        fw.create_dataset("MO7_Profile", data=prof_mO7)
        fw.create_dataset("Prof_Radius_R500", data=cum_intr["rr"])
        fw.create_dataset("OVIIr_Profile_Cum", data=cum_norm)

        # halo bookkeeping
        fw.create_dataset("Num_fof", data=fof)
        fw.create_dataset("IDs", data=sub_central)
        fw.create_dataset("Mtot", data=Mtot)
        fw.create_dataset("M200", data=M200)
        fw.create_dataset("Ms30pkpc", data=Ms30pkpc)
        fw.create_dataset("Mstel_2Re", data=Mstel_2Re)
        fw.create_dataset("R200", data=r200_ckpch)
        fw.create_dataset("R500", data=r500_ckpch)
        fw.create_dataset("R_e", data=R_e)
        fw.create_dataset("Mbh", data=Mbh)
        fw.create_dataset("SFR", data=sub_sfr)
        fw.create_dataset("sSFR", data=sSFR)

        # aperture luminosities
        fw.create_dataset("Lx_Inner_NoScatter", data=Lx_Inner_NoScatter)
        fw.create_dataset("Lx_Outer_NoScatter", data=Lx_Outer_NoScatter)
        fw.create_dataset("Lx_Inner_Scatter", data=Lx_Inner_Scatter)
        fw.create_dataset("Lx_Outer_Scatter", data=Lx_Outer_Scatter)
        fw.create_dataset("Enhancing_Ratio", data=Enhancing_Ratio)
        fw.create_dataset("Lx_Sat", data=Lx_Sat)
        fw.create_dataset("Lx_Core", data=Lx_Core)
        fw.create_dataset("R90", data=R90)

        # aperture-integrated MO7
        fw.create_dataset("MO7_R200", data=MO7_R200)
        fw.create_dataset("MO7_0.5_1R500", data=MO7_05_1R500)
        fw.create_dataset("MO7_R500_R200", data=MO7_R500_R200)

        # aperture spectra (peeling + intrinsic, inner + outer)
        for tag, blob in (
            ("Spec_Inner_Peel", spec_in_peel),
            ("Spec_Outer_Peel", spec_out_peel),
            ("Spec_Inner_Intr", spec_in_intr),
            ("Spec_Outer_Intr", spec_out_intr),
        ):
            fw.create_dataset(f"{tag}_E", data=blob["E"])
            fw.create_dataset(f"{tag}_F", data=blob["F"])
            fw.attrs[f"{tag}_mu_E"] = blob["mu_E"]
            fw.attrs[f"{tag}_sigma_E"] = blob["sigma_E"]
            fw.attrs[f"{tag}_dE"] = blob["dE"]

    return f"wrote {out_path}"


# ----------------------------------------------------------------------
# CLI entry-point
# ----------------------------------------------------------------------

def main() -> None:
    cfg = config.load()
    sample = tng_io.discover_halo_sample()
    out_dir = config.cache_dir("maps_subdir")
    print(
        f"[stage 02] {sample.size} halos -> {out_dir} "
        f"(axis={cfg['map']['axis']}, numcell={cfg['map']['numcell']})",
        flush=True,
    )

    t0 = time.time()
    for i, fof in enumerate(sample, 1):
        try:
            msg = _process_halo(int(fof), cfg)
        except FileNotFoundError as e:
            print(f"[stage 02] halo {int(fof)}: missing input ({e}); skip", flush=True)
            continue
        print(f"[stage 02] halo {int(fof)} ({i}/{sample.size}): {msg}", flush=True)
    print(f"[stage 02] done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
