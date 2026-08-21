# Driver for the Truong+26 analysis pipeline.
#
# `make all`        → cutouts → maps → sample → fits → figures
# `make cutouts`    → stage 01 (MPI; override NPROC=...)
# `make maps`       → stage 02
# `make sample`     → stage 03
# `make fits`       → stage 04
# `make figures`    → all F01..F11
# `make clean`      → remove cache/ entirely (DESTRUCTIVE)

PYTHON  ?= python
NPROC   ?= 32
MPIRUN  ?= mpirun
PKG     := pipeline

CACHE   ?= cache
SAMPLE  := $(CACHE)/sample/TNG50_OVII_sample.h5

FIGS := F01_cgm_boundaries F02_cgm_asymmetry F03_mass_scaling \
        F04_scattered_relation F05_satellite_contam F06_velocity_effect \
        F07_outflow_effect F08_radial_velocity F09_phase_diagram \
        F10_thickness_projection F11_true_vs_inferred

.PHONY: all cutouts maps sample fits figures $(FIGS) clean

all: figures

cutouts:
	$(MPIRUN) -n $(NPROC) $(PYTHON) -m $(PKG).stage01_build_cutouts

maps: cutouts
	$(PYTHON) -m $(PKG).stage02_build_maps

sample: maps
	$(PYTHON) -m $(PKG).stage03_aggregate_sample

fits: sample
	$(PYTHON) -m $(PKG).stage04_fit_scaling

figures: fits $(FIGS)

$(FIGS): fits
	$(PYTHON) -m $(PKG).figures.$@

clean:
	rm -rf $(CACHE)
