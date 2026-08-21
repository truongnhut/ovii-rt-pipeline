"""F08 — `Figure_Radial_Velocity`.

Reproduces ``Vrad_Distribution_HaloID250.pdf``: a 2-D histogram of
radial velocity (km/s) vs halo-centric radius (kpc) for FoF 250,
weighted by gas-cell mass and OVII mass.

Reads only the stage-01 cutout (``cache/cutout/halo_250.h5``); no
re-streaming of the snapshot.
"""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from . import _io
from ..common import kinematics

HALO = 250


def _hist_panel(ax, r, vr, weights, title):
    h, re, ve = np.histogram2d(
        r, vr, bins=[np.linspace(0, 500, 60), np.linspace(-700, 700, 60)],
        weights=weights,
    )
    extent = [re[0], re[-1], ve[0], ve[-1]]
    finite = h[h > 0]
    if finite.size == 0:
        return
    im = ax.imshow(
        h.T, origin="lower", aspect="auto", extent=extent,
        cmap="magma", norm=LogNorm(vmin=finite.min(), vmax=finite.max()),
    )
    ax.set_xlabel("Radius [kpc]", fontsize=18)
    ax.set_ylabel(r"$v_{\rm rad}$ [km s$^{-1}$]", fontsize=18)
    ax.set_title(title, fontsize=16)
    return im


def main() -> None:
    cutout = _io.load_cutout(HALO)
    a = cutout["_attrs"]
    hh = float(a["hubble_h"])
    group_pos_kpc = np.asarray(a["GroupPos"]) / hh
    coords_kpc = np.asarray(cutout["Coordinates"]) / hh
    vels_kms = np.asarray(cutout["Velocities"])
    mgas = np.asarray(cutout["Mgas"])
    mO7 = np.asarray(cutout["MO7"])

    vr = kinematics.radial_velocity(coords_kpc, vels_kms, group_pos_kpc)
    r = np.linalg.norm(coords_kpc - group_pos_kpc[None, :], axis=1)

    out = _io.figure_out_dir()
    with PdfPages(out / f"F08_radial_velocity_halo{HALO}.pdf") as pdf:
        fig, axes = plt.subplots(1, 2, figsize=(18, 7))
        im1 = _hist_panel(axes[0], r, vr, mgas, f"FoF {HALO}: mass-weighted")
        im2 = _hist_panel(axes[1], r, vr, mO7, f"FoF {HALO}: OVII-weighted")
        for im, ax in ((im1, axes[0]), (im2, axes[1])):
            if im is not None:
                plt.colorbar(im, ax=ax)
        pdf.savefig(bbox_inches="tight")
        plt.close(fig)
    print(f"[F08] wrote {out}/F08_radial_velocity_halo{HALO}.pdf")


if __name__ == "__main__":
    main()
