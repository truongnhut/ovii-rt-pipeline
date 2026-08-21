"""Stage 04 — linmix scaling-relation fits.

Driven by ``pipeline/fits.yaml``: one block per relation. Each fit reads
``cache/sample/TNG50_OVII_sample.h5``, pulls (x_col, y_col [, xsig, ysig]),
optionally log10-transforms them, applies an optional halo mask, then
runs ``linmix.LinMix(...).run_mcmc(...)``. Output is one HDF5 per fit
under ``cache/fits/<output_name>``::

    /alpha       (chain)        # intercept posterior
    /beta        (chain)        # slope posterior
    /sigsqr      (chain)        # intrinsic-scatter variance posterior
    /x, /y       (1-D)          # transformed inputs actually fit
    attrs: alpha_mean, alpha_std, alpha_median, beta_mean, beta_std,
           beta_median, sigma_mean (== sqrt(mean(sigsqr))),
           sigsqr_mean, n_used, log, x_col, y_col, mask, description

Adding a new relation = one yaml entry, not a code edit.
"""

from __future__ import annotations

import operator
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import h5py
import numpy as np
import yaml

from .common import config

_DEFAULT_MANIFEST = Path(__file__).resolve().parent / "fits.yaml"

# Mask clauses look like "Lx_Sat/Lx_Core<0.15", "M200>1e12", etc.
# Operators are sorted longest-first so ">=" matches before ">".
_OPS: Tuple[Tuple[str, Any], ...] = (
    (">=", operator.ge),
    ("<=", operator.le),
    ("==", operator.eq),
    ("!=", operator.ne),
    (">", operator.gt),
    ("<", operator.lt),
)
_TOKEN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_./]*)$")


# ---------------------------------------------------------------------------
# Sample-file column resolution (supports "A/B" ratios in mask clauses).
# ---------------------------------------------------------------------------

def _resolve_column(sample: Dict[str, np.ndarray], name: str) -> np.ndarray:
    """Return the column ``name`` from ``sample``, allowing ``A/B`` ratios."""
    if "/" in name:
        a, b = name.split("/", 1)
        return _resolve_column(sample, a) / _resolve_column(sample, b)
    if name not in sample:
        raise KeyError(f"column '{name}' not in sample HDF5 (have: {sorted(sample)[:8]}…)")
    return np.asarray(sample[name])


def _parse_mask(clause: str) -> Tuple[str, Any, float]:
    for sym, op in _OPS:
        if sym in clause:
            lhs, rhs = clause.split(sym, 1)
            return lhs.strip(), op, float(rhs.strip())
    raise ValueError(f"can't parse mask clause '{clause}' (expected one of {[s for s,_ in _OPS]})")


def _apply_masks(sample: Dict[str, np.ndarray], clauses: Iterable[str] | None) -> np.ndarray:
    n = next(iter(sample.values())).shape[0]
    keep = np.ones(n, dtype=bool)
    if not clauses:
        return keep
    for clause in clauses:
        col_name, op, rhs = _parse_mask(clause)
        col = _resolve_column(sample, col_name)
        keep &= op(col, rhs)
    return keep


# ---------------------------------------------------------------------------
# Loading inputs.
# ---------------------------------------------------------------------------

def _load_sample(path: Path) -> Dict[str, np.ndarray]:
    """Read the 1-D scalar columns of the sample HDF5 into a dict."""
    out: Dict[str, np.ndarray] = {}
    with h5py.File(path, "r") as f:
        for k in f.keys():
            arr = np.asarray(f[k])
            if arr.ndim == 1:
                out[k] = arr
    return out


def _load_manifest(path: Path) -> Dict[str, Any]:
    with path.open() as f:
        return yaml.safe_load(f) or {}


# ---------------------------------------------------------------------------
# linmix runner.
# ---------------------------------------------------------------------------

def _maybe_log10(values: np.ndarray, do_log: bool) -> np.ndarray:
    if not do_log:
        return values.astype(np.float64)
    if np.any(values <= 0):
        # linmix needs finite values — clip non-positive entries to NaN and
        # let the caller drop them.
        out = values.astype(np.float64).copy()
        out[out <= 0] = np.nan
        return np.log10(out)
    return np.log10(values).astype(np.float64)


def _summary(chain: np.ndarray) -> Dict[str, float]:
    return {
        "mean": float(np.mean(chain)),
        "std": float(np.std(chain)),
        "median": float(np.median(chain)),
    }


def _run_one(
    name: str,
    block: Dict[str, Any],
    defaults: Dict[str, Any],
    sample: Dict[str, np.ndarray],
    out_dir: Path,
) -> str:
    # Defer the linmix import so stages 01–03 don't require it installed.
    import linmix

    # Merge per-block over defaults.
    K = int(block.get("K", defaults.get("K", 2)))
    miniter = int(block.get("miniter", defaults.get("miniter", 5000)))
    maxiter = int(block.get("maxiter", defaults.get("maxiter", 20000)))
    log_mode = str(block.get("log", defaults.get("log", "xy"))).lower()
    log_x = "x" in log_mode if log_mode != "none" else False
    log_y = "y" in log_mode if log_mode != "none" else False

    x_col = block["x_col"]
    y_col = block["y_col"]
    xsig_col = block.get("xsig_col")
    ysig_col = block.get("ysig_col")
    desc = block.get("description", "")
    mask_clauses = block.get("mask")

    keep = _apply_masks(sample, mask_clauses)
    x_raw = _resolve_column(sample, x_col)[keep]
    y_raw = _resolve_column(sample, y_col)[keep]
    xsig = (
        _resolve_column(sample, xsig_col)[keep]
        if xsig_col else np.zeros_like(x_raw, dtype=np.float64)
    )
    ysig = (
        _resolve_column(sample, ysig_col)[keep]
        if ysig_col else np.zeros_like(y_raw, dtype=np.float64)
    )

    x = _maybe_log10(x_raw, log_x)
    y = _maybe_log10(y_raw, log_y)

    # Drop rows where any input went non-finite (NaN/inf from log10 of zero
    # or negative values, or NaNs already in the sample column).
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(xsig) & np.isfinite(ysig)
    n_drop = int((~finite).sum())
    if n_drop:
        print(f"[stage 04] {name}: dropping {n_drop} non-finite rows", flush=True)
    x, y, xsig, ysig = x[finite], y[finite], xsig[finite], ysig[finite]
    n_used = x.size
    if n_used < 5:
        return f"skipped {name}: only {n_used} usable rows"

    t0 = time.time()
    lm = linmix.LinMix(x, y, xsig=xsig, ysig=ysig, K=K)
    lm.run_mcmc(silent=True, miniter=miniter, maxiter=maxiter)
    dt = time.time() - t0

    alpha = np.asarray(lm.chain["alpha"])
    beta = np.asarray(lm.chain["beta"])
    sigsqr = np.asarray(lm.chain["sigsqr"])

    out_path = out_dir / f"{name}.h5"
    if out_path.exists():
        out_path.unlink()
    with h5py.File(out_path, "w") as fw:
        fw.create_dataset("alpha", data=alpha)
        fw.create_dataset("beta", data=beta)
        fw.create_dataset("sigsqr", data=sigsqr)
        fw.create_dataset("x", data=x)
        fw.create_dataset("y", data=y)

        fw.attrs["x_col"] = x_col
        fw.attrs["y_col"] = y_col
        fw.attrs["xsig_col"] = xsig_col or ""
        fw.attrs["ysig_col"] = ysig_col or ""
        fw.attrs["log"] = log_mode
        fw.attrs["K"] = K
        fw.attrs["miniter"] = miniter
        fw.attrs["maxiter"] = maxiter
        fw.attrs["description"] = desc
        fw.attrs["mask"] = ";".join(mask_clauses) if mask_clauses else ""
        fw.attrs["n_used"] = n_used
        fw.attrs["n_dropped_nonfinite"] = n_drop
        fw.attrs["runtime_seconds"] = float(dt)

        for tag, chain in (("alpha", alpha), ("beta", beta), ("sigsqr", sigsqr)):
            s = _summary(chain)
            fw.attrs[f"{tag}_mean"] = s["mean"]
            fw.attrs[f"{tag}_std"] = s["std"]
            fw.attrs[f"{tag}_median"] = s["median"]
        # Convenient sigma summary that callers usually want
        # (sqrt of mean variance).
        fw.attrs["sigma_mean"] = float(np.sqrt(np.mean(sigsqr)))

    return (
        f"{name}: alpha={np.mean(alpha):+.3f}  beta={np.mean(beta):+.3f}  "
        f"sigma={np.sqrt(np.mean(sigsqr)):.3f}  N={n_used}  ({dt:.1f}s)"
    )


# ---------------------------------------------------------------------------
# CLI entry-point.
# ---------------------------------------------------------------------------

def main(manifest_path: Path | str | None = None) -> None:
    sample_path = config.cache_dir("sample_subdir") / "TNG50_OVII_sample.h5"
    out_dir = config.cache_dir("fits_subdir")
    manifest = Path(manifest_path) if manifest_path else _DEFAULT_MANIFEST

    if not sample_path.exists():
        raise RuntimeError(
            f"stage 04: {sample_path} missing — run stage 03 first."
        )
    if not manifest.exists():
        raise RuntimeError(f"stage 04: fits manifest {manifest} not found.")

    sample = _load_sample(sample_path)
    spec = _load_manifest(manifest)
    defaults = spec.get("defaults") or {}
    fits = spec.get("fits") or []

    print(
        f"[stage 04] {len(fits)} fits from {manifest} -> {out_dir} "
        f"(sample: {sample_path.name}, N_halo={next(iter(sample.values())).shape[0]})",
        flush=True,
    )

    t0 = time.time()
    results: List[str] = []
    for block in fits:
        name = block.get("output_name")
        if not name:
            print(f"[stage 04] skipping block without output_name: {block}", flush=True)
            continue
        if not _TOKEN_RE.match(name):
            raise ValueError(
                f"output_name '{name}' must be a bare slug (letters/digits/_/-/.)"
            )
        try:
            msg = _run_one(name, block, defaults, sample, out_dir)
        except (KeyError, ValueError) as e:
            msg = f"{name}: ERROR ({e})"
        print(f"[stage 04] {msg}", flush=True)
        results.append(msg)

    print(f"[stage 04] done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
