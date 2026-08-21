"""F07 — outflow effect.

Three panels:

* OVIIr scattered map for FoF 274 (uses ``Map_OVIIr_RT`` from stage 02).
* Inner-aperture scattered spectrum for FoF 274 and FoF 204
  (``Spec_Inner_Peel_E/F``) — outflow signature shows up as red/blue
  asymmetry around 21.602 Å (574 eV).
* Sample-level histogram of outer-shell radial velocity contributions
  to OVIIr — *not* currently in the cache, so this wrapper renders a
  proxy histogram of the outer-aperture spectrum width
  (``Spec_Outer_Peel_sigma_E``) instead.

The full radial-velocity-shell histogram lives in F08 (per-halo
distribution) and would require a sample-level reduction stage to
render here verbatim.
"""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from . import _io


def _map_panel(ax, m_2d, side, title):
    finite = m_2d[m_2d > 0]
    if finite.size == 0:
        ax.set_visible(False)
        return
    vmin = np.percentile(finite, 1.0)
    vmax = np.percentile(finite, 99.5)
    extent = [-side / 2, side / 2] * 2
    ax.imshow(np.maximum(m_2d, vmin), extent=extent, origin="lower",
              cmap="inferno", norm=LogNorm(vmin=vmin, vmax=vmax))
    ax.set_title(title, fontsize=16)
    ax.set_xlabel("y [kpc]")
    ax.set_ylabel("z [kpc]")


def _spectrum_panel(ax, m, label):
    ax.plot(m["Spec_Inner_Peel_E"], m["Spec_Inner_Peel_F"],
            label=f"{label} inner (RT)", color="firebrick")
    ax.plot(m["Spec_Inner_Intr_E"], m["Spec_Inner_Intr_F"],
            label=f"{label} inner (intrinsic)", color="steelblue", ls="--")


def main() -> None:
    out = _io.figure_out_dir()

    m274 = _io.load_map(274)
    side = float(m274["_attrs"]["side_kpc"])
    with PdfPages(out / "F07_outflow_map_halo274.pdf") as pdf:
        fig, ax = plt.subplots(figsize=(9, 8))
        _map_panel(ax, np.asarray(m274["Map_OVIIr_RT"]), side,
                   "FoF 274: outflow-driven scattering")
        pdf.savefig(bbox_inches="tight")
        plt.close(fig)

    with PdfPages(out / "F07_outflow_spectra.pdf") as pdf:
        for fof in (204, 274):
            m = _io.load_map(fof)
            fig, ax = plt.subplots(figsize=(11, 8))
            _spectrum_panel(ax, m, f"FoF {fof}")
            ax.set_xlabel("Energy [eV]", fontsize=18)
            ax.set_ylabel(r"$dL/dE$ [erg s$^{-1}$ eV$^{-1}$]", fontsize=18)
            ax.legend(fontsize=14)
            pdf.savefig(bbox_inches="tight")
            plt.close(fig)

    sample = _io.load_sample()
    sigma_out = sample.get("Spec_Outer_Peel_sigma_E")
    if sigma_out is not None:
        finite = np.isfinite(sigma_out) & (sigma_out > 0)
        with PdfPages(out / "F07_outflow_sigma_distribution.pdf") as pdf:
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.set_xlabel(r"Outer-aperture spectrum width $\sigma_E$ [eV]",
                          fontsize=18)
            ax.set_ylabel("N halos", fontsize=18)
            ax.hist(sigma_out[finite], bins=30, color="grey",
                    ec="black", alpha=0.7)
            pdf.savefig(bbox_inches="tight")
            plt.close(fig)
    print(f"[F07] wrote {out}/F07_outflow_*.pdf")


if __name__ == "__main__":
    main()
