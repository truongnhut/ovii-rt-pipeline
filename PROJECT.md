# Project Description — OVII Resonant-Scattering CGM Mass Pipeline

This document describes what the project is and how it is built.
For run commands see [`README.md`](README.md).

## Scientific goal

The pipeline implements the analysis behind
[Truong, Markevitch, Nelson, & Byrohl (2026), ApJ, 1004, 195](https://ui.adsabs.harvard.edu/abs/2026ApJ..1004..195T/abstract)
("Truong+26"; [arXiv:2603.25600](https://arxiv.org/abs/2603.25600)):
*"Inferring the mass of the circumgalactic medium using X-ray resonant
scattering"*.

The bulk of the hot circumgalactic medium (CGM) lies beyond
r ~ 0.2 R_500c, where its thermal X-ray emission is far too faint for
current instruments, so the gas content of galaxy halos remains largely
unmeasured. The paper proposes a **novel, geometry-based method to count
OVII ions — and hence infer the CGM mass — in the halo outskirts** using
**resonant scattering** of the helium-like oxygen (OVII) resonant line
(OVII-r, E = 574 eV, λ = 21.6020 Å):

- Most OVII-r photons are emitted in the bright central region
  (r < 0.2 R_500c), which acts as an **illumination source**.
- OVII ions in the outer CGM (the R_500c – R_200c shell) **scatter**
  these photons toward the observer; out there the scattered flux
  dominates the (negligible) intrinsic thermal emission, enhancing the
  OVII-r surface brightness by up to orders of magnitude.
- For a spherically symmetric, optically thin CGM, simple geometric
  arguments predict that the **number of OVII ions in the outer shell is
  directly proportional to the ratio of two directly observable
  fluxes** — the scattered OVII-r flux from the outer annulus over the
  OVII-r flux from the bright inner region — with the proportionality
  set by the scattering cross-section and shell geometry.

The paper evaluates the accuracy of this idealized estimator for
*realistic* galaxies — with satellites, asymmetries, and gas motions —
using a sample of 249 central galaxies (M_* = 10^10 – 10^11 M_sun,
z = 0) from the **TNG50-1** cosmological magnetohydrodynamical
simulation (snapshot 99), and devises selection criteria, based purely
on X-ray observables, that a future X-ray observer could apply:

- **Satellite contamination** — galaxies whose satellite-to-core OVII-r
  emission ratio exceeds 15% are excluded (satellites both project onto
  the outer annulus and provide extra illumination that is scattered
  there).
- **CGM asymmetry** — galaxies whose OVII-r surface brightness varies
  strongly across azimuthal quadrants (normalized standard deviation
  ≥ 0.3) are excluded.
- **SMBH-driven outflows** — galaxies with broad inner-region line
  profiles (inner Doppler width > 0.7 eV) are excluded, since directional
  outflows break the assumptions behind the velocity correction.
- **Gas motions** — Doppler broadening and line-center shifts between
  source and scatterer suppress the scattering cross-section; the method
  corrects for this using the *observed* line centroids and widths of
  the inner and outer regions, plus simulation-informed correction
  factors for shell thickness (C_τ ≈ 0.92) and projection
  (C_proj ≈ 0.73).

For the resulting "clean" sample (124 galaxies, ~50% of the parent
sample), the OVII mass inferred from the flux ratio reproduces the true
outer-CGM OVII mass of the simulated galaxies with **only a ~10% bias
and an rms scatter of ~0.2 dex**. The residual bias traces fast-moving
gas in the outskirts whose Doppler mismatch hides it from the scattered
signal. Because the OVII mass correlates tightly with the total oxygen
and total CGM gas mass in the outer shell (intrinsic scatter
~0.15 dex), this direct OVII-counting method enables indirect estimates
of those quantities with future X-ray microcalorimeter missions such as
*NewAthena* and *HUBS*.

## Radiative-transfer input

The OVII-r emission and resonant scattering are modeled in
post-processing with Monte-Carlo radiative transfer performed by the
**[THOR](https://thor-rt.org/)** code
([Byrohl & Nelson 2025](https://ui.adsabs.harvard.edu/abs/2025arXiv250711603B)),
following the treatment of
[Nelson et al. (2023)](https://ui.adsabs.harvard.edu/abs/2023MNRAS.522.3665N/abstract).
The RT is *not* re-run by this pipeline: the photon lists are a
read-only input, stored per halo under `OVII_RT/v4_cutout_*`
(intrinsic = `input.hdf5`, scattered with peeling = `peeling.hdf5_0`)
and `OVII_RT/v4novel_cutout_*`. Three photon fields are compared, halo
by halo:

- the **intrinsic** photon field (emission without scattering),
- the **scattered** photon field (Monte-Carlo RT with peeling), and
- a **"novel" / no-vbulk** RT variant that switches off bulk-velocity
  Doppler shifts, isolating the kinematic contribution to the
  scattering suppression.

## Inputs (read-only; paths set in `config.yaml`)

| Input | Config key | Role |
|---|---|---|
| TNG50-1 snapshot 99 | `simulation.base_path` | gas cells (680 HDF5 chunks, ~10^10 cells) + FoF/Subfind catalogues |
| THOR OVII_RT photon lists | `ovii_rt.base_path` | intrinsic / scattered / no-vbulk photons per halo (`v4*_cutout_*`) |
| CLOUDY table `grid_lg_c17.hdf5` | `cloudy.table` | OVII ion fraction f(n_H, Z, T) from CLOUDY c17.00 (collisional + photoionization by the UV/X-ray background) |

The simulation and photon-list defaults in `config.yaml` are the mount
points on the Vera cluster (MPCDF), and the CLOUDY table path is a
placeholder; override them (or point `OVII_PIPELINE_CONFIG` at your own
config file) to run elsewhere. TNG50-1 snapshot and group-catalogue data
are publicly available from the
[IllustrisTNG data release](https://www.tng-project.org/data/).

The **halo sample** is defined operationally: every FoF halo that has an
`OVII_RT/v4_cutout_..._halo<FoF>_.../input.hdf5` on disk, discovered at
runtime by glob (`common/tng_io.discover_halo_sample`).

## Architecture

Four sequential stages plus figure scripts, communicating *only* through
cached HDF5 files under `cache/`. Each stage is idempotent (skips halos
whose output already exists), and every downstream consumer reads the
cache, never the raw snapshot.

```
snapshot (680 chunks) ──► stage01 ──► cache/cutout/halo_<FoF>.h5   (gas-cell cutouts)
OVII_RT photon lists ──►  stage02 ──► cache/maps/halo_<FoF>.h5     (maps, profiles,
                                                                    apertures, spectra)
                          stage03 ──► cache/sample/TNG50_OVII_sample.h5  (one table)
fits.yaml ─────────────►  stage04 ──► cache/fits/*.h5              (linmix posteriors)
                          figures/F01..F11 ──► paper figures
```

1. **stage01_build_cutouts** (MPI) — streams the snapshot chunks and
   extracts, per halo, every gas cell inside a cube of half-side
   2 × R_200c around the halo centre. Stores positions, velocities, gas /
   oxygen / OVII masses (CLOUDY ion fractions; star-forming cells zeroed),
   temperature, SFR, and satellite-membership flags (cells within
   5 × gas half-mass radius of any non-central subhalo).
2. **stage02_build_maps** — per halo: projected surface-brightness and
   column-density maps (500 kpc box, 200² cells, x-axis projection),
   radial profiles, aperture luminosities (inner r < 0.2 R_500c, outer
   R_500c < r < R_200c — the source and scattering regions of the mass
   method), the scattering enhancement ratio, and aperture spectra for
   intrinsic vs scattered photons (whose centroids and widths feed the
   velocity correction).
3. **stage03_aggregate_sample** — concatenates the per-halo map files
   into one sample table; figures consume only this file.
4. **stage04_fit_scaling** — linmix (Bayesian linear regression with
   intrinsic scatter) fits of the mass–flux-ratio and mass–mass scaling
   relations, driven by `fits.yaml` (one block per relation; adding a
   relation is a config edit, not a code edit).

`common/` holds the single canonical copies of shared helpers (snapshot
I/O, CLOUDY interpolation, projections, photon-list reading,
kinematics) used by every stage and figure script.

## Parallelization of stage01

Stage01 is the only stage that touches the snapshot and dominates the
total cost. It is **I/O-bound**: the compute (masking, temperature,
CLOUDY interpolation) is vectorized numpy/scipy and negligible against
streaming terabytes from GPFS.

The decisive optimization is the **parallel decomposition**. A naive
driver would distribute *halos* over MPI ranks, so every halo triggers
its own scan of all 680 chunks (~240 GB of coordinates per halo, tens of
TB over the sample). This driver instead distributes *chunks* over
ranks:

- **Scan phase** — each rank owns ~680/N chunks, reads each one once,
  masks its cells against the cubes of *all* requested halos (with a
  bounding-box prefilter), and writes matched cells to a per-rank
  partial file.
- **Merge phase** — halos are dealt round-robin to ranks; each rank
  concatenates its halos' pieces across the partial files in chunk
  order (giving a deterministic cell ordering and `global_inds`),
  runs satellite flagging, and writes the final cutout.

The snapshot is therefore streamed **exactly once per job** regardless
of sample size, and a single-halo test (`--halo <FoF>`) still uses every
rank. The practical scaling limit is filesystem contention on the shared
GPFS volume, not CPU count: past the storage system's aggregate
bandwidth, extra ranks add nothing. Per-rank logs report time spent
inside h5py reads so this ceiling can be measured directly by comparing
runs at different `-n`.

## Runtime environment

- Developed and run on the **Vera** cluster (MPCDF), where the inputs
  are mounted; dependencies (`mpi4py`, `illustris_python`, `linmix`,
  ...) are listed in `requirements.txt`.
- Configuration is centralised in `config.yaml` (paths, snapshot, map /
  profile / aperture parameters, satellite-flagging radius factor);
  override the file via the `OVII_PIPELINE_CONFIG` environment variable.
- `make all` chains stages 01 → 04 and all figures; `NPROC` controls the
  MPI width of stage01.

## Outputs

The end products are the eleven paper figures (`figures/F01..F11`),
following the arc of the paper: definition of the inner (source) and
outer (scattering) CGM regions and the scattering surface-brightness
enhancement; the OVII mass vs flux-ratio relation with and without
scattering; the observable-based systematics cuts (satellite
contamination, CGM asymmetry, outflow-broadened line profiles); the
effect of gas velocities on the scattered signal; the gas phase diagram
of OVII abundance; shell-thickness and projection corrections; the
inferred-vs-true OVII mass comparison for the clean sample; and the
OVII → total-oxygen / total-CGM mass scaling relations. All intermediate
products are reproducible from the read-only inputs by re-running the
pipeline with an empty `cache/`.

## Explicit non-goals

- Re-running the OVII radiative transfer (the THOR photon lists are
  inputs).
