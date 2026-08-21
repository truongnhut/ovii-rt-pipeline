"""Stage 01 — per-halo gas-cell cutout (chunk-parallel MPI driver).

A single MPI driver that extracts gas-cell cutouts, computes cell
masses and temperatures, and flags satellite cells, writing ONE file
per halo:

    cache/cutout/halo_<FoF>.h5
        Gas_IDs           uint64   (N,)        ParticleID per cell
        global_inds       int64    (N,)        flat index into the concatenated
                                               snapshot chunks
        Coordinates       float64  (N, 3)      ckpc/h
        Velocities        float64  (N, 3)      km/s
        Mgas              float64  (N,)        Msol
        MO                float64  (N,)        oxygen mass, Msol
        MO7               float64  (N,)        OVII mass, Msol — CLOUDY-corrected,
                                               SF cells zeroed
        Temperature       float64  (N,)        K
        SFR               float64  (N,)        Msol / yr
        Sat_Index         int64    (M,)        flat indices of cells inside
                                               5 x SubhaloHalfmassRad of any
                                               non-central subhalo of this FoF
        Sat_Cells         int8     (N,)        -1 if cell in Sat_Index, else 0

    Root attrs:
        FoF_ID, GroupPos (ckpc/h), Group_R_Crit200, Group_R_Crit500 (ckpc/h),
        SubID_Central, snapshot, sim_name, hubble_h, schema_version

A cell is included in the cutout iff its halo-centric coordinate satisfies
``|dx|, |dy|, |dz| < 2 R_Crit200`` (a cube of side 4 x R_Crit200).

Parallel design (chunk-parallel, NOT halo-parallel)
---------------------------------------------------
Work is distributed over the snapshot's ~680 chunk files, not over halos,
so the snapshot is streamed exactly ONCE per job regardless of sample size
(a halo-parallel decomposition would re-read every chunk once per halo):

  1. *Scan*  — each rank owns a contiguous slice of chunk indices; for each
     of its chunks it reads ``Coordinates`` once, masks against the cube of
     EVERY requested halo, then reads the remaining fields once for the
     union of matched cells. Matched cells are written to a per-rank
     partial file ``cache/cutout/_partials/rank<R>.h5`` (one group per halo).
  2. *Merge* — after a barrier, halos are dealt round-robin to ranks; each
     rank concatenates its halos' pieces across the partial files in rank
     order (= global chunk order, so ``global_inds`` come out sorted and
     the cell ordering is deterministic), runs the
     satellite flagging on the assembled cutout, and writes the final file.

Because parallelism is over chunks, a single-halo test run still uses
every rank. Per-rank scan logs report time spent inside h5py reads so
filesystem contention is visible when varying ``-n``.

Run with::

    mpirun -n 120 python -m pipeline.stage01_build_cutouts             # full sample
    mpirun -n 120 python -m pipeline.stage01_build_cutouts --halo 42   # one halo

This stage is the only one that streams the snapshot chunks. Everything
downstream consumes the cached HDF5 only.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import h5py
import illustris_python as il
import numpy as np
from mpi4py import MPI

from .common import cloudy, config, constants, tng_io

SCHEMA_VERSION = 1

# per-cell datasets carried from the scan phase into the final file
# (Sat_Index / Sat_Cells are derived at merge time)
_CELL_KEYS = (
    "Gas_IDs", "global_inds", "Coordinates", "Velocities",
    "Mgas", "MO", "MO7", "Temperature", "SFR",
)


def _temperature_K(internal_energy_kms2: np.ndarray, electron_abundance: np.ndarray) -> np.ndarray:
    """Gas temperature from TNG ``InternalEnergy`` + ``ElectronAbundance``.

    Standard TNG convention:
        mu = 4 / (1 + 3 X_H + 4 X_H x_e) * m_p   [grams]
        T  = (gamma - 1) * mu * U / k_B * 1e10   [K]
    The 1e10 converts (km/s)^2 to (cm/s)^2.
    """
    mu = 4.0 / (1.0 + 3.0 * constants.XH + 4.0 * constants.XH * electron_abundance) * constants.MP_G
    return (constants.GAMMA - 1.0) * mu * internal_energy_kms2 / constants.K_B * 1.0e10


def _hydrogen_density_cm3(density_code: np.ndarray, hubble_h: float) -> np.ndarray:
    """Hydrogen number density in cm^-3 from TNG ``Density``."""
    rho_cgs = density_code * 1.0e10 * constants.MSOL_G * hubble_h ** 2 / constants.KPC_CM ** 3
    return constants.XH * rho_cgs / (1.00794 * constants.MP_G)


def _flag_satellite_cells(
    coords_ckpch: np.ndarray,
    fof_id: int,
    sub_grnr: np.ndarray,
    sub_pos: np.ndarray,
    sub_halfrad: np.ndarray,
    rad_factor: float,
) -> np.ndarray:
    """Return the flat indices of cells inside ``rad_factor * R_half_gas`` of any
    non-central subhalo of ``fof_id`` (gas half-mass radius only).
    """
    sub_idx = np.where(sub_grnr == fof_id)[0]
    if sub_idx.size <= 1:
        return np.empty(0, dtype=np.int64)
    sub_idx = sub_idx[1:]                          # drop the central
    rad_gas = sub_halfrad[sub_idx, 0]              # type 0 = gas
    keep = rad_gas > 0.0
    if not np.any(keep):
        return np.empty(0, dtype=np.int64)
    sub_idx = sub_idx[keep]
    rad_gas = rad_gas[keep]

    flagged: list[np.ndarray] = []
    for s_id, r_half in zip(sub_idx, rad_gas):
        d = np.linalg.norm(coords_ckpch - sub_pos[s_id][None, :], axis=1)
        flagged.append(np.where(d < rad_factor * r_half)[0])
    return np.unique(np.concatenate(flagged)) if flagged else np.empty(0, dtype=np.int64)


def _empty_cell_arrays() -> dict[str, np.ndarray]:
    """Per-cell arrays for a halo with no gas in the cube (schema dtypes)."""
    return {
        "Gas_IDs": np.empty(0, dtype=np.uint64),
        "global_inds": np.empty(0, dtype=np.int64),
        "Coordinates": np.empty((0, 3)),
        "Velocities": np.empty((0, 3)),
        "Mgas": np.empty(0),
        "MO": np.empty(0),
        "MO7": np.empty(0),
        "Temperature": np.empty(0),
        "SFR": np.empty(0),
    }


def _scan_chunk(
    chunk_id: int,
    *,
    offset: int,
    halo_ids: np.ndarray,
    group_pos_all: np.ndarray,
    r200_all: np.ndarray,
    hubble_h: float,
    timers: dict,
) -> dict[int, dict[str, np.ndarray]]:
    """Scan ONE snapshot chunk against the cubes of ALL requested halos.

    Returns ``{fof_id: {dataset: array}}`` for every halo with at least one
    cell in this chunk. ``Coordinates`` is read once; the remaining fields
    are read once for the union of matched cells (a cell sitting in two
    overlapping cubes is read and processed once, then sliced per halo).
    """
    path = tng_io.gas_chunk_path(chunk_id)
    with h5py.File(path, "r") as ff:
        t0 = time.time()
        coords = np.asarray(ff["PartType0/Coordinates"])
        timers["read"] += time.time() - t0
        if coords.shape[0] == 0:
            return {}

        # bounding-box prefilter: a halo whose cube misses this chunk's
        # coordinate extent cannot match (conservative — never drops cells)
        lo = coords.min(axis=0)
        hi = coords.max(axis=0)
        centres = group_pos_all[halo_ids]
        half = 2.0 * r200_all[halo_ids]
        overlaps = np.all(
            (centres + half[:, None] > lo) & (centres - half[:, None] < hi), axis=1
        )

        per_halo_idx: dict[int, np.ndarray] = {}
        for fof in halo_ids[overlaps]:
            cm = group_pos_all[fof]
            s = 2.0 * r200_all[fof]
            mask = (
                (np.abs(coords[:, 0] - cm[0]) < s)
                & (np.abs(coords[:, 1] - cm[1]) < s)
                & (np.abs(coords[:, 2] - cm[2]) < s)
            )
            idx = np.flatnonzero(mask)
            if idx.size:
                per_halo_idx[int(fof)] = idx
        if not per_halo_idx:
            return {}

        union = np.unique(np.concatenate(list(per_halo_idx.values())))
        t0 = time.time()
        ids = np.asarray(ff["PartType0/ParticleIDs"])[union]
        vels = np.asarray(ff["PartType0/Velocities"])[union]
        mg = np.asarray(ff["PartType0/Masses"], dtype="float64")[union] * 1.0e10 / hubble_h  # Msol
        rho_code = np.asarray(ff["PartType0/Density"], dtype="float64")[union]
        u_kms2 = np.asarray(ff["PartType0/InternalEnergy"], dtype="float64")[union]
        xe = np.asarray(ff["PartType0/ElectronAbundance"])[union]
        sfr = np.asarray(ff["PartType0/StarFormationRate"])[union]
        Z_solar = np.asarray(ff["PartType0/GFM_Metallicity"])[union] / constants.SOLAR_METALLICITY
        metals = np.asarray(ff["PartType0/GFM_Metals"])[union]   # cols: H,He,C,N,O,Ne,Mg,Si,Fe
        timers["read"] += time.time() - t0

    mO = metals[:, 4] * mg                                       # Msol
    T = _temperature_K(u_kms2, xe)
    n_H = _hydrogen_density_cm3(rho_code, hubble_h)

    # CLOUDY OVII fraction — only on non-SF cells; SF cells stay 0.
    log_fO7 = np.zeros(T.size)
    non_sf = sfr == 0
    if np.any(non_sf):
        log_fO7[non_sf] = cloudy.ion_fraction(n_H[non_sf], T[non_sf], Z_solar[non_sf])
    mO7 = (10.0 ** log_fO7) * mO
    mO7[sfr > 0] = 0.0                                           # belt + braces

    out: dict[int, dict[str, np.ndarray]] = {}
    for fof, idx in per_halo_idx.items():
        pos = np.searchsorted(union, idx)        # idx is a sorted subset of union
        out[fof] = {
            "Gas_IDs": ids[pos],
            "global_inds": idx.astype(np.int64) + offset,
            "Coordinates": coords[idx],
            "Velocities": vels[pos],
            "Mgas": mg[pos],
            "MO": mO[pos],
            "MO7": mO7[pos],
            "Temperature": T[pos],
            "SFR": sfr[pos],
        }
    return out


def _merge_one(
    fof_id: int,
    *,
    cfg: dict,
    partial_paths: list[Path],
    group_pos_all: np.ndarray,
    r200_all: np.ndarray,
    r500_all: np.ndarray,
    first_sub_all: np.ndarray,
    sub_grnr: np.ndarray,
    sub_pos: np.ndarray,
    sub_halfrad: np.ndarray,
    out_dir: Path,
) -> tuple[int, str]:
    """Assemble one halo from the per-rank partials and write the final file.

    ``partial_paths`` must be in rank order: ranks own contiguous ascending
    chunk slices and append within-rank in chunk order, so concatenation
    yields the global-chunk-order cell ordering deterministically.
    """
    hh = cfg["simulation"]["hubble_h"]
    rad_factor = float(cfg["satellite"]["half_radius_factor"])

    pieces: dict[str, list[np.ndarray]] = {k: [] for k in _CELL_KEYS}
    for p in partial_paths:
        with h5py.File(p, "r") as f:
            g = f.get(f"halo_{fof_id}")
            if g is not None:
                for k in _CELL_KEYS:
                    pieces[k].append(np.asarray(g[k]))

    if pieces["Coordinates"]:
        arrays = {k: np.concatenate(v) for k, v in pieces.items()}
        arrays["Gas_IDs"] = arrays["Gas_IDs"].astype(np.uint64)
        arrays["global_inds"] = arrays["global_inds"].astype(np.int64)
    else:
        # Halo with no gas in the cube — still emit a (consistent) empty file.
        arrays = _empty_cell_arrays()

    # satellite flagging — uses the in-cube coordinates only
    sat_idx = _flag_satellite_cells(
        arrays["Coordinates"], fof_id, sub_grnr, sub_pos, sub_halfrad, rad_factor
    )
    sat_cells = np.zeros(arrays["Coordinates"].shape[0], dtype=np.int8)
    if sat_idx.size:
        sat_cells[sat_idx] = -1

    out_path = out_dir / f"halo_{fof_id}.h5"
    with h5py.File(out_path, "w") as fw:
        fw.attrs["FoF_ID"] = fof_id
        fw.attrs["GroupPos"] = group_pos_all[fof_id]
        fw.attrs["Group_R_Crit200"] = float(r200_all[fof_id])
        fw.attrs["Group_R_Crit500"] = float(r500_all[fof_id])
        fw.attrs["SubID_Central"] = int(first_sub_all[fof_id])
        fw.attrs["snapshot"] = int(cfg["simulation"]["snapshot"])
        fw.attrs["sim_name"] = cfg["simulation"]["name"]
        fw.attrs["hubble_h"] = hh
        fw.attrs["schema_version"] = SCHEMA_VERSION
        fw.attrs["satellite_radius_factor"] = rad_factor

        for k in _CELL_KEYS:
            fw.create_dataset(k, data=arrays[k])
        fw.create_dataset("Sat_Index", data=sat_idx.astype(np.int64))
        fw.create_dataset("Sat_Cells", data=sat_cells)

    return arrays["Coordinates"].shape[0], str(out_path)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stage 01: build per-halo gas-cell cutouts (chunk-parallel MPI)."
    )
    p.add_argument(
        "--halo",
        type=int,
        default=None,
        metavar="FOF",
        help="build only this FoF halo (default: the full sample discovered "
             "from the OVII_RT cutout directories)",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    cfg = config.load()
    out_dir = config.cache_dir("cutout_subdir")
    hh = cfg["simulation"]["hubble_h"]

    if args.halo is not None:
        sample = np.asarray([args.halo], dtype=np.int64)
    else:
        sample = tng_io.discover_halo_sample()

    # idempotent: skip already-built halos so re-runs are cheap
    todo = np.asarray(
        [f for f in sample if not (out_dir / f"halo_{int(f)}.h5").exists()],
        dtype=np.int64,
    )
    if rank == 0 and todo.size < sample.size:
        print(f"[stage 01] {sample.size - todo.size}/{sample.size} halos cached, skip",
              flush=True)
    if todo.size == 0:
        if rank == 0:
            print("[stage 01] nothing to do", flush=True)
        return

    # Group-catalogue arrays loaded ONCE per rank (cheap relative to the
    # snapshot scan).
    base = tng_io.base_path()
    snap = tng_io.snapshot()
    group_pos_all = il.groupcat.loadHalos(base, snap, fields=["GroupPos"])
    r200_all = il.groupcat.loadHalos(base, snap, fields=["Group_R_Crit200"])
    r500_all = il.groupcat.loadHalos(base, snap, fields=["Group_R_Crit500"])
    first_sub_all = il.groupcat.loadHalos(base, snap, fields=["GroupFirstSub"])
    sub_grnr = il.groupcat.loadSubhalos(base, snap, fields=["SubhaloGrNr"])
    sub_pos = il.groupcat.loadSubhalos(base, snap, fields=["SubhaloPos"])
    sub_halfrad = il.groupcat.loadSubhalos(base, snap, fields=["SubhaloHalfmassRadType"])

    if args.halo is not None and not 0 <= args.halo < r200_all.shape[0]:
        if rank == 0:
            print(f"[stage 01] ERROR: --halo {args.halo} outside group catalogue "
                  f"(0..{r200_all.shape[0] - 1})", flush=True)
        sys.exit(1)

    num_chunks = int(cfg["simulation"]["num_chunks"])
    my_chunks = np.array_split(np.arange(num_chunks), size)[rank]

    t_start = time.time()
    if rank == 0:
        print(f"[stage 01] {todo.size} halo(s), {num_chunks} chunks over {size} ranks "
              f"(~{max(num_chunks // size, 1)} chunks/rank) -> {out_dir}", flush=True)

    # ---- global flat-index offset of each chunk (for global_inds) ----
    # Each rank reads only its own chunk headers; allgather assembles the
    # full per-chunk cell counts in chunk order.
    counts_local = []
    for c in my_chunks:
        with h5py.File(tng_io.gas_chunk_path(int(c)), "r") as f:
            counts_local.append(int(f["Header"].attrs["NumPart_ThisFile"][0]))
    counts = np.asarray(
        [n for part in comm.allgather(counts_local) for n in part], dtype=np.int64
    )
    offsets = np.concatenate(([0], np.cumsum(counts)[:-1]))

    # ---- scan phase: stream my chunks once, mask against every halo ----
    partial_dir = out_dir / "_partials"
    if rank == 0:
        if partial_dir.exists():
            shutil.rmtree(partial_dir)   # stale partials from a crashed run
        partial_dir.mkdir()
    comm.Barrier()

    timers = {"read": 0.0}
    t_scan = time.time()
    parts: dict[int, dict[str, list[np.ndarray]]] = {}
    n_hit_chunks = 0
    for c in my_chunks:
        found = _scan_chunk(
            int(c),
            offset=int(offsets[c]),
            halo_ids=todo,
            group_pos_all=group_pos_all,
            r200_all=r200_all,
            hubble_h=hh,
            timers=timers,
        )
        if found:
            n_hit_chunks += 1
        for fof, d in found.items():
            dest = parts.setdefault(fof, {k: [] for k in _CELL_KEYS})
            for k in _CELL_KEYS:
                dest[k].append(d[k])

    with h5py.File(partial_dir / f"rank{rank:05d}.h5", "w") as fw:
        for fof, d in parts.items():
            g = fw.create_group(f"halo_{fof}")
            for k in _CELL_KEYS:
                g.create_dataset(k, data=np.concatenate(d[k]))

    n_cells_rank = sum(
        sum(a.shape[0] for a in d["Mgas"]) for d in parts.values()
    )
    print(f"[rank {rank}] scan: {len(my_chunks)} chunks ({n_hit_chunks} with cells), "
          f"{n_cells_rank} cells, {time.time() - t_scan:.1f}s wall "
          f"({timers['read']:.1f}s in h5py reads)", flush=True)
    del parts
    comm.Barrier()

    # ---- merge phase: halos round-robin across ranks ----
    partial_paths = sorted(partial_dir.glob("rank*.h5"))   # rank order == chunk order
    my_merge = todo[rank::size]
    for fof in my_merge:
        t0 = time.time()
        n_cells, path = _merge_one(
            int(fof),
            cfg=cfg,
            partial_paths=partial_paths,
            group_pos_all=group_pos_all,
            r200_all=r200_all,
            r500_all=r500_all,
            first_sub_all=first_sub_all,
            sub_grnr=sub_grnr,
            sub_pos=sub_pos,
            sub_halfrad=sub_halfrad,
            out_dir=out_dir,
        )
        print(f"[rank {rank}] halo {int(fof)}: {n_cells} cells, "
              f"merged in {time.time() - t0:.1f}s -> {path}", flush=True)

    comm.Barrier()
    if rank == 0:
        shutil.rmtree(partial_dir)
        print(f"[stage 01] done in {time.time() - t_start:.1f}s "
              f"(global wallclock measured by rank 0)", flush=True)


if __name__ == "__main__":
    main()
