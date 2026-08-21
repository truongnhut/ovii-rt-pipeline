"""F01 — CGM boundaries (inner & outer CGM radii).

Two panels defining the inner (source) and outer (scattering) CGM
regions: the cumulative intrinsic OVIIr emission profile (whose median
r90 motivates the 0.2 R500c inner-region radius) and the
scattering-driven surface-brightness enhancement profile. Uses only
``cache/sample/TNG50_OVII_sample.h5``.
"""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt

from . import _io


def _plot_inner(sample, clean, out_path):
    rad = sample["Prof_Radius_R500"]                 # 50 bins, in R500 units
    oviir = sample["OVIIr_Profile_Cum"]              # cumulative-norm intrinsic
    r90 = sample["R90"]

    with PdfPages(out_path) as pdf:
        fig, ax = plt.subplots(figsize=(10, 9))
        ax.tick_params(direction="in", top=True, right=True, labelsize=22, length=9)
        ax.set_xlabel(r"Projected Radius $[R_{\rm 500c}]$", fontsize=22)
        ax.set_ylabel(r"$L_{\rm X,OVIIr}(<r)/L_{\rm X,OVIIr}(<R_{\rm 500c})$",
                      fontsize=22)
        for ii in range(oviir.shape[0]):
            ax.plot(rad, oviir[ii, :], "-", lw=1.0, color="orange", alpha=0.3)
        first = True
        for ii in np.where(clean)[0]:
            label = f"Clean sample ({int(clean.sum())})" if first else None
            ax.plot(rad, oviir[ii, :], "-", lw=1.0, color="firebrick",
                    alpha=0.3, label=label)
            first = False
        ax.plot(rad, np.median(oviir, axis=0), lw=1.5, color="black")
        ax.axvline(np.percentile(r90[np.isfinite(r90)], 50),
                   ls="dotted", lw=1, color="black")
        ax.text(0.17, 0.05, r"$r_{90}$", fontsize=22, color="black")
        ax.axhline(1.0, ls="dotted", color="black", alpha=0.7)
        leg = ax.legend(loc="best", fontsize=17)
        for ll in leg.legend_handles:
            ll.set_alpha(1.0)
        pdf.savefig(bbox_inches="tight")
        plt.close(fig)


def _plot_outer(sample, clean, out_path):
    ratio = sample["Enhancing_Ratio"]
    mstel = sample["Mstel_2Re"]
    finite = np.isfinite(ratio) & (ratio > 0) & (mstel > 0)
    with PdfPages(out_path) as pdf:
        fig, ax = plt.subplots(figsize=(11, 9))
        ax.tick_params(direction="in", top=True, right=True, labelsize=22, length=9)
        ax.set_xlabel(r"$M_\star\,[M_\odot]$", fontsize=22)
        ax.set_ylabel(r"Enhancing factor $L_{\rm out}^{\rm scat}/L_{\rm in}^{\rm scat}$",
                      fontsize=22)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.scatter(mstel[finite], ratio[finite], s=40, ec="black", fc="grey",
                   alpha=0.85, label="All halos")
        sel = finite & clean
        ax.scatter(mstel[sel], ratio[sel], s=60, ec="none", fc="firebrick",
                   alpha=0.6, label=f"Clean sample ({int(sel.sum())})")
        ax.legend(loc="best", fontsize=18)
        pdf.savefig(bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    sample = _io.load_sample()
    clean = _io.clean_sample_mask(sample)
    out = _io.figure_out_dir()
    _plot_inner(sample, clean, out / "F01_cgm_boundaries_inner.pdf")
    _plot_outer(sample, clean, out / "F01_cgm_boundaries_outer.pdf")
    print(f"[F01] wrote {out / 'F01_cgm_boundaries_*.pdf'}")


if __name__ == "__main__":
    main()
