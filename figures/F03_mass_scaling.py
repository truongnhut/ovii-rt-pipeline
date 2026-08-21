"""F03 — `Figure_Mass_Scaling_Relations`.

Three panels overlaying log-log mass scaling relations + the linmix
posterior bands cached by stage 04:

    * MO7_R200            vs Mstel_2Re        (fit ``mo7_r200_vs_mstel``)
    * Lx_Inner_NoScatter  vs Mstel_2Re        (``lx_inner_intrinsic_vs_mstel``)
    * MO7_R500_R200       vs M200             (``mo7_outer_vs_m200``)

The paper's "Mgas vs MOVII" and "MO vs MOVII" panels need columns
(``Mg_R200``, ``MO_R200``) that the current cache does not emit; they
are intentionally omitted here (add the columns in stage 02/03 to
restore them).
"""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt

from . import _io


def _scatter_with_fit(ax, x, y, mask, fit, *, log=True):
    finite = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    ax.scatter(x[finite], y[finite], s=70, ec="black", fc="none",
               alpha=0.8, label="All halos")
    sel = finite & mask
    ax.scatter(x[sel], y[sel], s=90, ec="none", fc="firebrick",
               alpha=0.55, label=f"Clean ({int(sel.sum())})")
    if log:
        ax.set_xscale("log")
        ax.set_yscale("log")
    if fit is not None:
        a = float(fit["_attrs"]["alpha_mean"])
        b = float(fit["_attrs"]["beta_mean"])
        sig = float(fit["_attrs"]["sigma_mean"])
        xr = np.array(ax.get_xlim())
        yr = 10 ** a * xr ** b
        ax.fill_between(xr, yr / 10 ** sig, yr * 10 ** sig,
                        color="red", alpha=0.2)
        ax.plot(xr, yr, ls="-", lw=1.5, color="red", alpha=0.85,
                label=fr"$\alpha={a:.2f},\ \beta={b:.2f},\ \sigma={sig:.2f}$")
    ax.legend(fontsize=14, loc="best")


def main() -> None:
    out = _io.figure_out_dir()
    sample = _io.load_sample()
    clean = _io.clean_sample_mask(sample)

    panels = (
        ("mo7_r200_vs_mstel",
         "Mstel_2Re", r"$M_\star\,[M_\odot]$",
         "MO7_R200", r"$M_{\rm OVII}(<R_{200})\,[M_\odot]$"),
        ("lx_inner_intrinsic_vs_mstel",
         "Mstel_2Re", r"$M_\star\,[M_\odot]$",
         "Lx_Inner_NoScatter",
         r"$L_{\rm X,OVIIr}^{\rm intr}(<0.2R_{500})\,$[erg s$^{-1}$]"),
        ("mo7_outer_vs_m200",
         "M200", r"$M_{200}\,[M_\odot]$",
         "MO7_R500_R200",
         r"$M_{\rm OVII}(R_{500}{<}r{<}R_{200})\,[M_\odot]$"),
    )

    with PdfPages(out / "F03_mass_scaling.pdf") as pdf:
        for fit_name, x_col, x_label, y_col, y_label in panels:
            try:
                fit = _io.load_fit(fit_name)
            except RuntimeError:
                fit = None  # plot scatter only
            fig, ax = plt.subplots(figsize=(11, 9))
            ax.set_xlabel(x_label, fontsize=22)
            ax.set_ylabel(y_label, fontsize=22)
            ax.tick_params(direction="in", top=True, right=True, labelsize=20)
            _scatter_with_fit(ax, sample[x_col], sample[y_col], clean, fit)
            pdf.savefig(bbox_inches="tight")
            plt.close(fig)
    print(f"[F03] wrote {out / 'F03_mass_scaling.pdf'}")


if __name__ == "__main__":
    main()
