"""F11 — `Figure_Comparison`: true vs inferred OVII mass.

Reproduces ``MO7_MO7_Predicted_vs_True_TNG50_Vbulk_updated.pdf``:
y-axis = predicted OVII mass from the F03 (intrinsic Lx — Mstel)
relation, x-axis = the true ``MO7_R200`` from the cache. The "predicted"
mass uses the linmix posterior cached at ``cache/fits/mo7_r200_vs_mstel.h5``
to invert ``log10(MO7) = alpha + beta * log10(Mstel)``.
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
    fit = _io.load_fit("mo7_r200_vs_mstel")

    a = float(fit["_attrs"]["alpha_mean"])
    b = float(fit["_attrs"]["beta_mean"])
    mstel = sample["Mstel_2Re"]
    mO7_true = sample["MO7_R200"]
    finite = (
        (mstel > 0) & (mO7_true > 0)
        & np.isfinite(mstel) & np.isfinite(mO7_true)
    )
    pred = 10 ** (a + b * np.log10(mstel))

    with PdfPages(out / "F11_true_vs_inferred.pdf") as pdf:
        fig, ax = plt.subplots(figsize=(11, 9))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"True $M_{\rm OVII}(<R_{200})\,[M_\odot]$", fontsize=22)
        ax.set_ylabel(r"Predicted $M_{\rm OVII}(<R_{200})\,[M_\odot]$",
                      fontsize=22)
        ax.tick_params(direction="in", top=True, right=True, labelsize=20)
        ax.scatter(mO7_true[finite], pred[finite],
                   s=70, ec="black", fc="none", alpha=0.8, label="All halos")
        sel = finite & clean
        ax.scatter(mO7_true[sel], pred[sel],
                   s=90, ec="none", fc="firebrick", alpha=0.55,
                   label=f"Clean ({int(sel.sum())})")
        xx = np.array(ax.get_xlim())
        ax.plot(xx, xx, ls=":", color="black", alpha=0.6, label="1:1")
        ax.legend(fontsize=14)
        pdf.savefig(bbox_inches="tight")
        plt.close(fig)
    print(f"[F11] wrote {out}/F11_true_vs_inferred.pdf")


if __name__ == "__main__":
    main()
