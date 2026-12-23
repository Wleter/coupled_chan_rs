# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: .venv
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Shielding of CaF collisions in a static electric field: levels, adiabats and rate constants
#
# The results reconstruct those of B. Mukherjee, M. D. Frye, C. R. Le Sueur, M. R. Tarbutt and J. M. Hutson,
# *Shielding collisions of ultracold CaF molecules with static electric fields*,
# [Phys. Rev. Research 5, 033097 (2023)](https://doi.org/10.1103/PhysRevResearch.5.033097). The colors and
# styles of the lines follow the paper.
#
# The data are calculated from the inputs in `example_inputs/2CaF`, see `README.md`.
#
# The molecules are rigid rotors without spins. In the field their rotational states are dressed to `(ñ, m)`,
# and both molecules collide in the state (1, 0). Above the field where the threshold of (1, 0) + (1, 0)
# crosses that of (0, 0) + (2, 0), the dipole–dipole coupling to the lower one makes the interaction of the
# molecules repulsive, which keeps them from the short range, where they are lost.

# %%
import numpy as np
from cc_analysis.dataset import read_dataset, read_scattering
from cc_analysis.rates import cross_sections
from cc_analysis.utility import Config, plot
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
from units.atomic_units import Kelvin, cm3_per_s, kV_per_cm

CFG = Config("outputs/caf_2")  # relative to the directory of this file, the working directory of a notebook

ADIABATS_FIELD = 24.5  # kV/cm, as in `adiabats.json5`

BLACK = "black"
BLUE = "blue"
ORANGE = "orange"
GREEN = "green"
RED = "red"

# %% [markdown]
# ## Levels
# Energies of the separated molecules, the thresholds of the channels. The dotted line is the field of the
# adiabats below.

# %%
levels = read_dataset(CFG.DATA_PATH / "levels")

fig, ax = plot(figsize=(8, 5), layout="constrained")

ax.plot(levels["electric_field"] * kV_per_cm, np.array(list(levels["energies"])) * Kelvin, color=BLACK)
ax.axvline(ADIABATS_FIELD, ls=":", color="gray")
ax.set_xlabel("Electric field [kV/cm]")
ax.set_ylabel("Energy [K]")
ax.set_xlim(0, 50)
ax.set_ylim(-2, 4.5);

# %% [markdown]
# ## Adiabats
# Eigenvalues of the Hamiltonian without the radial kinetic energy, relative to the threshold of
# (1, 0) + (1, 0), in three bases:
#
# - all dressed states `ñ ≤ 5` as channels, the reference;
# - all dressed states `ñ ≤ 3` as channels;
# - `ñ ≤ 2` as channels, with the other states `ñ ≤ 5` included by the Van Vleck transformation. This is the
#   basis of the scattering calculation.

# %%
ADIABATS = [
    ("adiabats_n_5", "ñ ≤ 5", BLACK, "-"),
    ("adiabats_n_3", "ñ ≤ 3", BLUE, "--"),
    ("adiabats_van_vleck", "ñ ≤ 2, Van Vleck", ORANGE, "--"),
]

fig, ax = plot(figsize=(8, 5), layout="constrained")

for name, label, color, style in ADIABATS:
    adiabats = read_dataset(CFG.DATA_PATH / name)
    lines = ax.plot(adiabats["distance"], np.array(list(adiabats["energies"])) * 1e3 * Kelvin, style, color=color)
    lines[0].set_label(label)  # one entry in the legend for all adiabats of a basis

ax.set_xlabel("Distance [bohr]")
ax.set_ylabel("Energy [mK]")
ax.set_xscale("log")
ax.xaxis.set_major_locator(FixedLocator([60, 100, 200, 400]))
ax.xaxis.set_major_formatter(ScalarFormatter())
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlim(50, 500)
ax.set_ylim(-200, 100)
ax.legend(loc="upper right", fontsize=14);

# %% [markdown]
# ## Rate constants
# Rate constants of collisions at the energy of 10 μK: elastic, inelastic (to other states of the molecules)
# and reactive (loss at short range). The total loss is the sum of the last two.
#
# Only the total projection 0 is calculated, so these are its contributions to the rate constants. The other
# projections have no s wave.

# %%
RATES = [
    ("rate_elastic", "elastic", RED),
    ("rate_inelastic", "inelastic", GREEN),
    ("rate_reactive", "reactive", BLUE),
    ("rate_loss", "total loss", BLACK),
]

rates = cross_sections(read_scattering(CFG.DATA_PATH / "reactive_scattering"), g=2)  # identical molecules in one state
rates["rate_loss"] = rates["rate_inelastic"] + rates["rate_reactive"]

field = rates["electric_field"] * kV_per_cm

fig, ax = plot(figsize=(8, 5), layout="constrained")

for name, label, color in RATES:
    ax.plot(field, rates[name] * cm3_per_s, color=color, label=label)

ax.set_xlabel("Electric field [kV/cm]")
ax.set_ylabel("Rate constant [cm$^3$/s]")
ax.set_yscale("log")
ax.set_xlim(20, 28)
ax.set_ylim(1e-19, 1e-8)
ax.legend(loc="lower right", fontsize=14);
