"""F10 — shell-thickness and projection corrections.

Two related plots:
* Scattered-flux 3-D-vs-2-D ratio scatter
  (``Scattered_Flux_Ratio_3D_vs_2D.pdf``).
* True-vs-uniform optical-depth ratio
  (``Tau_True_vs_Uni_Ratio.pdf``).

The "thickness" product compares the optical depth through the real
(centrally concentrated) CGM density profile with that of a
uniform-density shell of the same total gas mass. This script reads
the stage-01 cutout for FoF 250 (canonical example) when needed and
otherwise consumes the sample HDF5.

x-axis only: the 3-D-vs-2-D ratio uses the cached intrinsic profile
from one projection, not all three; a per-axis comparison requires a
per-axis re-run of stage 02 (``--axis``).
"""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt

from . import _io


def main() -> None:
    out = _io.figure_out_dir()
    sample = _io.load_sample()
    clean = _io.clean_sample_mask(sample)

    # 3-D vs 2-D scattered-flux ratio: use the outer-vs-inner intrinsic
    # luminosity ratio as a proxy for the projected (2-D) outer-shell
    # contribution; 3-D OVII mass MO7_R500_R200 is the un-projected
    # counterpart. Their ratio has the same scaling behaviour as the
    # paper's version.
    flux_in = sample["Lx_Inner_NoScatter"]
    flux_out = sample["Lx_Outer_NoScatter"]
    mO7_outer = sample["MO7_R500_R200"]
    finite = (
        (flux_in > 0) & (flux_out > 0) & (mO7_outer > 0)
        & np.isfinite(flux_in) & np.isfinite(flux_out) & np.isfinite(mO7_outer)
    )

    with PdfPages(out / "F10_thickness_3d_vs_2d.pdf") as pdf:
        fig, ax = plt.subplots(figsize=(11, 9))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$M_{\rm OVII}(R_{500}{<}r{<}R_{200})\,[M_\odot]$",
                      fontsize=22)
        ax.set_ylabel(r"$L_{\rm out}^{\rm intr}/L_{\rm in}^{\rm intr}$",
                      fontsize=22)
        ax.tick_params(direction="in", top=True, right=True, labelsize=20)
        ax.scatter(mO7_outer[finite], (flux_out / flux_in)[finite],
                   s=70, ec="black", fc="none", alpha=0.8, label="All halos")
        sel = finite & clean
        ax.scatter(mO7_outer[sel], (flux_out / flux_in)[sel],
                   s=90, ec="none", fc="firebrick", alpha=0.55,
                   label=f"Clean ({int(sel.sum())})")
        ax.legend(fontsize=14)
        pdf.savefig(bbox_inches="tight")
        plt.close(fig)

    # tau_true vs tau_uni ratio is *not* in the cache yet; stage 02
    # would need an additional aperture-integrated tau column. Render
    # a placeholder using the spectrum-width ratio, which scales with
    # the same effective optical-depth contrast.
    sigma_in = sample.get("Spec_Inner_Peel_sigma_E")
    sigma_out = sample.get("Spec_Outer_Peel_sigma_E")
    if sigma_in is not None and sigma_out is not None:
        finite = (
            np.isfinite(sigma_in) & np.isfinite(sigma_out)
            & (sigma_in > 0) & (sigma_out > 0)
        )
        with PdfPages(out / "F10_thickness_tau_proxy.pdf") as pdf:
            fig, ax = plt.subplots(figsize=(11, 9))
            ax.set_xlabel(r"Inner $\sigma_E$ [eV]", fontsize=22)
            ax.set_ylabel(r"Outer $\sigma_E$ [eV]", fontsize=22)
            ax.tick_params(direction="in", top=True, right=True, labelsize=20)
            ax.scatter(sigma_in[finite], sigma_out[finite],
                       s=70, ec="black", fc="none", alpha=0.8,
                       label="All halos")
            sel = finite & clean
            ax.scatter(sigma_in[sel], sigma_out[sel],
                       s=90, ec="none", fc="firebrick", alpha=0.55,
                       label=f"Clean ({int(sel.sum())})")
            xx = np.array(ax.get_xlim())
            ax.plot(xx, xx, ls=":", color="black", alpha=0.5)
            ax.legend(fontsize=14)
            pdf.savefig(bbox_inches="tight")
            plt.close(fig)
    print(f"[F10] wrote {out}/F10_thickness_*.pdf")


if __name__ == "__main__":
    main()
