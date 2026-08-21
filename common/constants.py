"""CGS constants + cosmology + TNG defaults shared across stages.

Values are pinned so cached outputs are bit-for-bit reproducible
across pipeline versions.
"""

KPC_CM = 3.08567758e21        # kpc -> cm
MSOL_G = 1.9891e33            # solar mass in g
MP_G = 1.672621898e-24        # proton mass in g
C_KMS = 2.99792458e5          # speed of light in km/s
KEV_PER_K = 8.61732814974056e-08
K_B = 1.38064852e-16          # Boltzmann constant, erg/K
XH = 0.76                     # hydrogen mass fraction
GAMMA = 5.0 / 3.0             # adiabatic index
SOLAR_METALLICITY = 0.0127    # used to normalise GFM_Metallicity to Solar

# TNG50 fiducial cosmology
HUBBLE_H = 0.6774

# RT cube box size (kpc/h) — every photon-list `lspx/y/z` is in units of
# this box; multiply by SIM_BOX_KPCH and divide by HUBBLE_H to get physical kpc.
SIM_BOX_KPCH = 35.0e3

# OVII-r line centre (Å) and Å→eV conversion used by every spectrum script
# (`Spectrum/{ins,scatter,compare,new_compare}_spectrum.py`):
#     E [eV] = ATOEV / (OVIIR_LAMBDA0_A + photon["lambda"])
OVIIR_LAMBDA0_A = 21.6020
ATOEV = 12398.0

