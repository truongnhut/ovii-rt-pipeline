"""F05 — `Figure_Satellite_Contamination`.

* Per-halo satellite-vs-core OVII column maps for FoF 125, 180, 198
  (uses ``Map_MO7_Sat`` / ``Map_MO7_Core`` from stage 02).
* Sample-level histogram of the ``Lx_Sat / Lx_Core`` ratio.
"""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from . import _io

HALOS = (125, 180, 198)


def _map_panel(ax, m_2d, side, title):
    finite = m_2d[m_2d > 0]
    if finite.size == 0:
        ax.set_visible(False)
        return
    vmin = np.percentile(finite, 1.0)
    vmax = np.percentile(finite, 99.5)
    extent = [-side / 2, side / 2] * 2
    im = ax.imshow(np.maximum(m_2d, vmin), extent=extent, origin="lower",
                   cmap="viridis", norm=LogNorm(vmin=vmin, vmax=vmax))
    ax.set_title(title, fontsize=14)
    return im


def main() -> None:
    out = _io.figure_out_dir()
    with PdfPages(out / "F05_satellite_contam_maps.pdf") as pdf:
        for fof in HALOS:
            m = _io.load_map(fof)
            side = float(m["_attrs"]["side_kpc"])
            fig, axes = plt.subplots(1, 3, figsize=(20, 7))
            _map_panel(axes[0], np.asarray(m["Map_MO7"]), side,
                       f"FoF {fof}: total")
            _map_panel(axes[1], np.asarray(m["Map_MO7_Core"]), side,
                       f"FoF {fof}: central halo")
            _map_panel(axes[2], np.asarray(m["Map_MO7_Sat"]), side,
                       f"FoF {fof}: satellites")
            for ax in axes:
                ax.set_xlabel("y [kpc]")
                ax.set_ylabel("z [kpc]")
            pdf.savefig(bbox_inches="tight")
            plt.close(fig)

    sample = _io.load_sample()
    sat = sample["Lx_Sat"]
    core = sample["Lx_Core"]
    finite = (core > 0) & np.isfinite(sat)
    ratio = np.where(finite, sat / core, np.nan)

    with PdfPages(out / "F05_satellite_contam_histogram.pdf") as pdf:
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.set_xlabel(r"$L_{\rm X,sat}/L_{\rm X,core}$", fontsize=20)
        ax.set_ylabel("N halos", fontsize=20)
        ax.set_xscale("log")
        ax.tick_params(direction="in", top=True, right=True, labelsize=18)
        ax.hist(ratio[np.isfinite(ratio) & (ratio > 0)],
                bins=np.logspace(-3, 1, 30), color="steelblue",
                ec="black", alpha=0.7)
        ax.axvline(0.15, ls="dashed", color="red",
                   label="Clean threshold (0.15)")
        ax.legend(fontsize=16)
        pdf.savefig(bbox_inches="tight")
        plt.close(fig)
    print(f"[F05] wrote {out}/F05_satellite_contam_*.pdf")


if __name__ == "__main__":
    main()
