"""F09 — `Figure_Phase_Diagram`.

Reproduces ``Temp_Rho_Diagram_OVII_CLOUDY_New_FoF452.pdf``: a 2-D T–ρ
histogram of FoF 452, weighted by OVII mass. Reads only the stage-01
cutout.
"""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from . import _io

HALO = 452


def main() -> None:
    cutout = _io.load_cutout(HALO)
    T = np.asarray(cutout["Temperature"])  # K
    mgas = np.asarray(cutout["Mgas"])
    mO7 = np.asarray(cutout["MO7"])
    # Density: Mgas / volume.  Stage 01 caches Mgas (Msol) and
    # cell volume via the snapshot. If the cutout doesn't carry an
    # explicit volume column we approximate via the mass-density
    # field (`Density`) when present; otherwise fall back to a
    # mass-weighted distribution over T alone.
    rho = cutout.get("Density")  # Msol / kpc^3 (physical) if cached

    out = _io.figure_out_dir()
    with PdfPages(out / f"F09_phase_diagram_halo{HALO}.pdf") as pdf:
        fig, axes = plt.subplots(1, 2, figsize=(18, 8))

        # Panel 1: T-rho if density is available, else T histogram.
        ax = axes[0]
        if rho is not None:
            finite = (T > 0) & (np.asarray(rho) > 0) & (mO7 > 0)
            h, xe, ye = np.histogram2d(
                np.log10(np.asarray(rho)[finite]),
                np.log10(T[finite]),
                bins=[60, 60], weights=mO7[finite],
            )
            im = ax.imshow(
                h.T, origin="lower", aspect="auto",
                extent=[xe[0], xe[-1], ye[0], ye[-1]],
                cmap="magma",
                norm=LogNorm(vmin=h[h > 0].min(), vmax=h.max())
                     if (h > 0).any() else None,
            )
            ax.set_xlabel(r"$\log_{10}\,\rho_{\rm gas}$ [M$_\odot$ kpc$^{-3}$]",
                          fontsize=18)
            ax.set_ylabel(r"$\log_{10}\,T$ [K]", fontsize=18)
            ax.set_title(f"FoF {HALO}: OVII-weighted phase diagram",
                         fontsize=16)
            plt.colorbar(im, ax=ax, label=r"$M_{\rm OVII}$ [M$_\odot$]")
        else:
            finite = (T > 0) & (mO7 > 0)
            ax.hist(np.log10(T[finite]), bins=60, weights=mO7[finite],
                    color="firebrick", alpha=0.7)
            ax.set_xlabel(r"$\log_{10}\,T$ [K]", fontsize=18)
            ax.set_ylabel(r"$M_{\rm OVII}$ [M$_\odot$]", fontsize=18)
            ax.set_title(f"FoF {HALO}: OVII T distribution (no density)",
                         fontsize=16)

        # Panel 2: total-gas T distribution for context.
        ax = axes[1]
        finite = (T > 0) & (mgas > 0)
        ax.hist(np.log10(T[finite]), bins=60, weights=mgas[finite],
                color="steelblue", alpha=0.7,
                label=r"$M_{\rm gas}$-weighted")
        ax.hist(np.log10(T[finite]), bins=60, weights=mO7[finite],
                color="firebrick", alpha=0.7,
                label=r"$M_{\rm OVII}$-weighted")
        ax.set_xlabel(r"$\log_{10}\,T$ [K]", fontsize=18)
        ax.set_ylabel("Mass [M$_\\odot$]", fontsize=18)
        ax.legend(fontsize=14)
        pdf.savefig(bbox_inches="tight")
        plt.close(fig)
    print(f"[F09] wrote {out}/F09_phase_diagram_halo{HALO}.pdf")


if __name__ == "__main__":
    main()
