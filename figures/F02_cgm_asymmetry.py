"""F02 — CGM asymmetry.

OVIIr scattered surface-brightness maps for three example halos
(FoF 297, 309, 406; 500 kpc, x-projection) plus a sample-level
azimuthal-scatter plot. Uses only the stage-02 per-halo cache
(``Map_OVIIr_RT``) and the sample HDF5.

Note: the paper additionally overlays a per-azimuthal-bin scatter
metric (normalized standard deviation across four quadrants). That
sub-product is not currently emitted by the pipeline; this script omits
the overlay and renders only the maps + clean-sample mask. Add an
azimuthal-scatter stage to restore the metric.
"""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from . import _io

HALOS = (297, 309, 406)


def _plot_one_map(map_2d: np.ndarray, side_kpc: float, title: str, out_path):
    extent = [-side_kpc / 2, side_kpc / 2] * 2
    finite = map_2d[map_2d > 0]
    if finite.size == 0:
        return
    vmin = np.percentile(finite, 1.0)
    vmax = np.percentile(finite, 99.5)
    with PdfPages(out_path) as pdf:
        fig, ax = plt.subplots(figsize=(8, 8))
        im = ax.imshow(
            np.log10(np.maximum(map_2d, vmin)),
            extent=extent, origin="lower", cmap="inferno",
            norm=LogNorm(vmin=vmin, vmax=vmax),
        )
        ax.set_title(title, fontsize=18)
        ax.set_xlabel("y [kpc]", fontsize=16)
        ax.set_ylabel("z [kpc]", fontsize=16)
        plt.colorbar(im, ax=ax, label=r"$L_{\rm OVIIr}$  [erg s$^{-1}$ kpc$^{-2}$]")
        pdf.savefig(bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    out = _io.figure_out_dir()
    for fof in HALOS:
        m = _io.load_map(fof)
        side = float(m["_attrs"]["side_kpc"])
        _plot_one_map(
            np.asarray(m["Map_OVIIr_RT"]), side,
            f"OVIIr scattered (FoF {fof}, x-projection)",
            out / f"F02_cgm_asymmetry_halo{fof}.pdf",
        )

    # Sample-level: clean vs full distribution of enhancing ratio
    sample = _io.load_sample()
    clean = _io.clean_sample_mask(sample)
    ratio = sample["Enhancing_Ratio"]
    finite = np.isfinite(ratio) & (ratio > 0)
    with PdfPages(out / "F02_cgm_asymmetry_distribution.pdf") as pdf:
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.hist(np.log10(ratio[finite]), bins=30, color="grey",
                alpha=0.6, label="All")
        ax.hist(np.log10(ratio[finite & clean]), bins=30, color="firebrick",
                alpha=0.6, label=f"Clean ({int((finite & clean).sum())})")
        ax.set_xlabel(r"$\log_{10}\,L_{\rm out}^{\rm scat}/L_{\rm in}^{\rm scat}$",
                      fontsize=18)
        ax.set_ylabel("N halos", fontsize=18)
        ax.legend(fontsize=16)
        pdf.savefig(bbox_inches="tight")
        plt.close(fig)
    print(f"[F02] wrote {out}/F02_cgm_asymmetry_*.pdf")


if __name__ == "__main__":
    main()
