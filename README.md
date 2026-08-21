# OVII Radiative-Transfer Analysis Pipeline

Analysis companion pipeline for
[Truong et al. (2026), ApJ, 1004, 195](https://ui.adsabs.harvard.edu/abs/2026ApJ..1004..195T/abstract)
([arXiv:2603.25600](https://arxiv.org/abs/2603.25600)):
*"Inferring the mass of the circumgalactic medium using X-ray resonant
scattering"*. It rebuilds the public analysis cache and produces figure
wrappers from the TNG50-1 simulation and pre-computed OVII resonant-scattering
photon lists.

This repository is not a byte-for-byte reproduction package for every paper
panel. Several figure wrappers intentionally use the quantities emitted by the
current cache schema and omit or proxy paper-only intermediate products. See
[Figure-scope notes](#figure-scope-notes).

See [`PROJECT.md`](PROJECT.md) for the project description (science goal,
architecture, parallel design).

## Layout

```
pipeline/
├── config.yaml                # paths, halo selection, projection axes
├── requirements.txt           # pip deps (illustris_python, linmix, mpi4py, ...)
├── common/                    # shared helpers (sim I/O, CLOUDY, profiles, ...)
├── stage01_build_cutouts.py   # MPI: cache/cutout/halo_<FoF>.h5
├── stage02_build_maps.py      # cache/maps/halo_<FoF>.h5
├── stage03_aggregate_sample.py# cache/sample/TNG50_OVII_sample.h5
├── stage04_fit_scaling.py     # linmix → cache/fits/*.h5
├── figures/                   # F01..F11 — read cache only
└── Makefile
```

## Inputs (read-only)

The pipeline expects three external inputs, with paths set in
`config.yaml` (or point `OVII_PIPELINE_CONFIG` at your own copy):

- **TNG50-1 snapshot 99** (z = 0) plus its FoF/Subfind group catalogues,
  in the standard [IllustrisTNG](https://www.tng-project.org/data/)
  layout readable by `illustris_python`.
- **OVII_RT photon lists** — per-halo Monte-Carlo radiative-transfer
  outputs (`v4_cutout_*` / `v4novel_cutout_*` directories with
  `input.hdf5` and `peeling.hdf5_0`), produced with the
  [THOR](https://thor-rt.org/) radiative-transfer code as described in
  the paper and in
  [Byrohl & Nelson 2025](https://ui.adsabs.harvard.edu/abs/2025arXiv250711603B).
- **CLOUDY table** `grid_lg_c17.hdf5` — OVII ion fractions
  f(n_H, Z, T) on a photoionization grid.

The simulation and photon-list paths shipped in `config.yaml` are the
defaults on the Vera cluster (MPCDF), where these inputs are mounted;
the CLOUDY table path is a placeholder — point it at your local copy.

The halo sample is whatever has an
`OVII_RT/v4_cutout_TNG50-1_99_halo<FoF>_size2_b0.0001_O--7-21.6020A/input.hdf5`
file on disk — discovered at runtime via `glob` (see
`common/tng_io.discover_halo_sample`).

## Running

```bash
# Run from the parent directory that contains the `pipeline/` package.

# Stage 01: per-halo cutouts (MPI; chunk-parallel — ranks own snapshot
# chunks, not halos, so the snapshot is streamed exactly once per job)
mpirun -n 32 python -m pipeline.stage01_build_cutouts

# Stage 01, single halo (e.g. as a scaling test; still uses every rank)
mpirun -n 120 python -m pipeline.stage01_build_cutouts --halo 42

# Stage 02: per-halo maps + profiles + aperture spectra (x-axis only)
python -m pipeline.stage02_build_maps

# Stage 03: aggregate sample table
python -m pipeline.stage03_aggregate_sample

# Stage 04: scaling-relation linmix fits
python -m pipeline.stage04_fit_scaling

# Figures
python -m pipeline.figures.F01_cgm_boundaries
# ... F02 ... F11
```

Or `make all` to chain stages 01 → 04 + figures.

If `pipeline/` itself is the checkout root, add its parent directory to
`PYTHONPATH` or move the checkout under a parent directory so that
`python -m pipeline.<module>` can import the package.

## Projection-axis policy

Every cached map / aperture / spectrum is computed for the **x-axis
projection only** — i.e. plane-of-sky coordinates `(y, z)` and
line-of-sight along `x`. This is the canonical projection used in the
paper.

If you need a `y` or `z` projection, change `map.axis` in `config.yaml`
(or in the file pointed to by `OVII_PIPELINE_CONFIG`) before running stage 02.
The current code does not provide a `--axis` command-line flag, and the
configured cache directory should be changed if you want to keep outputs from
multiple axes side by side.

## Figure-scope notes

The stage code emits a compact cache used by the figure wrappers. Some paper
intermediate products are not currently written, so the following scripts do
not reproduce the corresponding paper panels exactly:

- `figures/F02_cgm_asymmetry.py` renders example scattered maps and a clean-vs-all
  enhancement-ratio distribution, but does not compute the paper's quadrant
  asymmetry statistic.
- `figures/F03_mass_scaling.py` omits the paper panels requiring `Mg_R200` and
  `MO_R200`, because those columns are not emitted by stage 02/03.
- `figures/F04_scattered_relation.py` renders the scatter plot. A best-fit
  overlay is drawn only if `cache/fits/mo7_outer_vs_fluxratio_clean.h5` already
  exists; that fit is not defined in the shipped `fits.yaml`.
- `figures/F07_outflow_effect.py` uses the outer-aperture spectrum width as a
  sample-level proxy for the paper's radial-velocity-shell histogram.
- `figures/F10_thickness_projection.py` uses projected luminosity and spectral
  width proxies; the true optical-depth-ratio products are not in the current
  cache.

The shared `clean_sample_mask` used by the figure wrappers applies
`Lx_Sat/Lx_Core < 0.15` and, when available,
`Spec_Inner_Peel_sigma_E < 0.5 eV`. It does not apply the paper's azimuthal
asymmetry cut because that statistic is not emitted by the current pipeline.

## What this pipeline does NOT do

- Re-run the OVII radiative transfer: the photon lists under
  `OVII_RT/v4_cutout_*` are treated as a read-only input.
- Generate every paper-only intermediate diagnostic needed for exact
  reproduction of all published figure panels.

## Citation

If you use this code, please cite:

> Truong, N., Markevitch, M., Nelson, D., & Byrohl, C. 2026, ApJ, 1004, 195
> ([ADS](https://ui.adsabs.harvard.edu/abs/2026ApJ..1004..195T/abstract),
> [arXiv:2603.25600](https://arxiv.org/abs/2603.25600))

## License

MIT — see [`LICENSE`](LICENSE).
