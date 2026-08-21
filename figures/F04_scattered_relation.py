"""F04 — `Figure_Scattered_Relation`.

The MOVII–flux-ratio relation (``MO7_Flux_Ratio_CLOUDY_TNG50_Halo.pdf``):
on the y-axis the outer-shell OVII mass ``MO7_R500_R200``, on the x-axis
the scattered outer-to-inner flux ratio ``Lx_Outer_Scatter/Lx_Inner_Scatter``.
A linmix fit on the clean sample is overlaid (re-using the
``mo7_outer_vs_m200`` posterior is *not* what we want here, so we run
the fit on the fly inside this wrapper if the user has already populated
``cache/fits/mo7_outer_vs_fluxratio_clean.h5`` via fits.yaml; otherwise
just the scatter plot is rendered).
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

    flux_in = sample["Lx_Inner_Scatter"]
    flux_out = sample["Lx_Outer_Scatter"]
    mo7_outer = sample["MO7_R500_R200"]
    finite = (
        np.isfinite(flux_in) & np.isfinite(flux_out) & np.isfinite(mo7_outer)
        & (flux_in > 0) & (flux_out > 0) & (mo7_outer > 0)
    )
    ratio = np.where(flux_in > 0, flux_out / flux_in, np.nan)

    with PdfPages(out / "F04_scattered_relation.pdf") as pdf:
        fig, ax = plt.subplots(figsize=(11, 9))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$L_{\rm out}^{\rm scat}/L_{\rm in}^{\rm scat}$",
                      fontsize=22)
        ax.set_ylabel(r"$M_{\rm OVII}(R_{500}{<}r{<}R_{200})\,[M_\odot]$",
                      fontsize=22)
        ax.tick_params(direction="in", top=True, right=True, labelsize=20)
        ax.scatter(ratio[finite], mo7_outer[finite],
                   s=70, ec="black", fc="none", alpha=0.8, label="All halos")
        sel = finite & clean
        ax.scatter(ratio[sel], mo7_outer[sel],
                   s=90, ec="none", fc="firebrick", alpha=0.55,
                   label=f"Clean ({int(sel.sum())})")

        # Best-fit overlay if a matching fit exists.
        try:
            fit = _io.load_fit("mo7_outer_vs_fluxratio_clean")
            a = float(fit["_attrs"]["alpha_mean"])
            b = float(fit["_attrs"]["beta_mean"])
            sig = float(fit["_attrs"]["sigma_mean"])
            xr = np.array(ax.get_xlim())
            yr = 10 ** a * xr ** b
            ax.fill_between(xr, yr / 10 ** sig, yr * 10 ** sig,
                            color="red", alpha=0.2)
            ax.plot(xr, yr, ls="-", lw=1.5, color="red", alpha=0.85,
                    label=fr"$\alpha={a:.2f},\ \beta={b:.2f},\ \sigma={sig:.2f}$")
        except RuntimeError:
            pass
        ax.legend(fontsize=14, loc="best")
        pdf.savefig(bbox_inches="tight")
        plt.close(fig)
    print(f"[F04] wrote {out / 'F04_scattered_relation.pdf'}")


if __name__ == "__main__":
    main()
