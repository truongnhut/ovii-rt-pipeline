"""F06 — `Figure_Velocity_Effect`.

For FoF 204 and 215:
    * Side-by-side fiducial-vs-novel scattered-OVIIr maps.
    * Inner-aperture scattered spectrum overlay (peeling vs novel).

The pipeline stores binned spectra (50 bins) + moments in the per-halo
cache; F06 uses those rather than re-reading ``peeling.hdf5_0`` at full
energy resolution. If the raw photon spectrum is needed, swap
``Spec_Inner_Peel_F`` for a re-read via
``rt_photons.photon_energies_eV(...)``.
"""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from . import _io

HALOS = (204, 215)


def _map_panel(ax, m_2d, side, title):
    finite = m_2d[m_2d > 0]
    if finite.size == 0:
        ax.set_visible(False)
        return
    vmin = np.percentile(finite, 1.0)
    vmax = np.percentile(finite, 99.5)
    extent = [-side / 2, side / 2] * 2
    im = ax.imshow(np.maximum(m_2d, vmin), extent=extent, origin="lower",
                   cmap="inferno", norm=LogNorm(vmin=vmin, vmax=vmax))
    ax.set_title(title, fontsize=15)
    ax.set_xlabel("y [kpc]")
    ax.set_ylabel("z [kpc]")


def main() -> None:
    out = _io.figure_out_dir()
    for fof in HALOS:
        m = _io.load_map(fof)
        side = float(m["_attrs"]["side_kpc"])
        with PdfPages(out / f"F06_velocity_maps_halo{fof}.pdf") as pdf:
            fig, axes = plt.subplots(1, 2, figsize=(15, 7))
            _map_panel(axes[0], np.asarray(m["Map_OVIIr_RT"]), side,
                       f"FoF {fof}: fiducial RT")
            if "Map_OVIIr_Novel" in m:
                _map_panel(axes[1], np.asarray(m["Map_OVIIr_Novel"]), side,
                           f"FoF {fof}: novel (no v_bulk)")
            else:
                axes[1].set_visible(False)
                axes[0].set_title(axes[0].get_title()
                                  + "\n(novel cutout missing)")
            pdf.savefig(bbox_inches="tight")
            plt.close(fig)

        # Inner-aperture spectrum: fiducial (peel) only — novel spectrum
        # is not currently emitted by stage 02. The peel/intrinsic
        # comparison is still informative for the velocity-shift story.
        E_peel = np.asarray(m["Spec_Inner_Peel_E"])
        F_peel = np.asarray(m["Spec_Inner_Peel_F"])
        E_intr = np.asarray(m["Spec_Inner_Intr_E"])
        F_intr = np.asarray(m["Spec_Inner_Intr_F"])
        with PdfPages(out / f"F06_velocity_spectrum_halo{fof}.pdf") as pdf:
            fig, ax = plt.subplots(figsize=(11, 8))
            ax.plot(E_peel, F_peel, color="firebrick",
                    label="Inner aperture (RT)")
            if E_intr.size and F_intr.size:
                ax.plot(E_intr, F_intr, color="steelblue", ls="--",
                        label="Inner aperture (intrinsic)")
            ax.set_xlabel("Energy [eV]", fontsize=18)
            ax.set_ylabel(r"$dL/dE$ [erg s$^{-1}$ eV$^{-1}$]", fontsize=18)
            ax.set_title(f"FoF {fof}: scattered vs intrinsic spectrum",
                         fontsize=16)
            ax.legend(fontsize=15)
            pdf.savefig(bbox_inches="tight")
            plt.close(fig)
    print(f"[F06] wrote {out}/F06_velocity_*.pdf")


if __name__ == "__main__":
    main()
