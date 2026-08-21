"""TNG snapshot + group-catalogue I/O + halo-sample discovery.

Consolidates the `sim_dir` / `load_halo` / `load_subhalo` / `sim_header`
helpers that were copy-pasted across `Cutouts/`, `Gas_Properties/`, and
`General/`. There is one canonical implementation here — everywhere else
imports it.
"""

import glob
import re
from pathlib import Path
from typing import Iterable, List

import illustris_python as il
import numpy as np

from . import config

_FOF_RE = re.compile(r"halo(\d+)_size2_b0\.0001_O--7-21\.6020A")


def base_path() -> str:
    """Filesystem path to the TNG simulation snapshot tree."""
    return config.load()["simulation"]["base_path"]


def snapshot() -> int:
    return int(config.load()["simulation"]["snapshot"])


def hubble_h() -> float:
    return float(config.load()["simulation"]["hubble_h"])


def sim_header(attrs: str):
    """Return one attribute from the snapshot header (e.g. ``BoxSize``)."""
    return il.groupcat.loadHeader(base_path(), snapshot())[attrs]


def load_halo(halo_id: int, field: str):
    """Return ``field`` for one FoF halo (1-D or 2-D depending on the field)."""
    arr = il.groupcat.loadHalos(base_path(), snapshot(), fields=[field])
    return arr[halo_id, :] if arr.ndim == 2 else arr[halo_id]


def load_subhalo(sub_id: int, field: str):
    """Return ``field`` for one Subfind subhalo."""
    arr = il.groupcat.loadSubhalos(base_path(), snapshot(), fields=[field])
    return arr[sub_id, :] if arr.ndim == 2 else arr[sub_id]


def discover_halo_sample() -> np.ndarray:
    """List every FoF halo that has an OVII_RT cutout on disk.

    Returns a sorted ``np.int64`` array of FoF IDs, derived from the
    glob ``ovii_rt.base_path / ovii_rt.cutout_glob / intrinsic_file``.
    This operational definition — every halo with an RT cutout on disk —
    is the canonical Truong+26 sample.
    """
    cfg = config.load()["ovii_rt"]
    pattern = str(Path(cfg["base_path"]) / cfg["cutout_glob"] / cfg["intrinsic_file"])
    fof_ids: List[int] = []
    for p in glob.glob(pattern):
        m = _FOF_RE.search(p)
        if m:
            fof_ids.append(int(m.group(1)))
    return np.sort(np.unique(np.asarray(fof_ids, dtype=np.int64)))


def cutout_dir(num_fof: int, *, novel: bool = False) -> Path:
    """Path to the OVII_RT cutout directory for one halo."""
    cfg = config.load()["ovii_rt"]
    pattern = cfg["novel_glob"] if novel else cfg["cutout_glob"]
    name = pattern.replace("halo*", f"halo{num_fof}")
    return Path(cfg["base_path"]) / name


def chunked_intervals(numtask: int, nump: int) -> np.ndarray:
    """Return MPI rank boundaries for splitting ``numtask`` items over ``nump`` ranks.

    The interval array has length ``nump + 1``; rank ``r`` processes
    ``items[interval[r]+1 : interval[r+1]+1]``.
    """
    step = numtask // nump
    interval = [-1]
    for ll in range(nump - 1):
        interval.append((ll + 1) * step - 1)
    interval.append(numtask - 1)
    return np.asarray(interval, dtype=np.int64)


def gas_chunk_path(chunk: int) -> str:
    """Path to one snapshot HDF5 chunk file."""
    return f"{base_path()}/snapdir_{snapshot():03d}/snap_{snapshot():03d}.{chunk}.hdf5"


def gas_chunk_indices() -> Iterable[int]:
    """Iterator over snapshot chunk indices (0..num_chunks-1)."""
    return range(int(config.load()["simulation"]["num_chunks"]))
