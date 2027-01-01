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
# # Double microwave shielding of NaCs collisions: loss and scattering length
#
# The calculations follow T. Karman et al., *Double microwave shielding*,
# [PRX Quantum 6, 020358 (2025)](https://arxiv.org/abs/2501.08095), Figs. 6 and 7, without the ellipticity of
# the fields. The loss is calculated at 100 nK, without the thermal average of the paper.
#
# The data are calculated from the inputs in `example_inputs/2NaCs`, see `README.md`.
#
# The molecules are rigid rotors without spins, dressed by a circular field σ+ and a linear field π, both with
# the Rabi frequency 10 MHz. The field π is detuned by 10 MHz and the detuning of σ+ is scanned. Each field
# alone gives the molecules an attractive dipole–dipole interaction at long range, of opposite angular
# dependence. Near the detuning of 6 MHz the two cancel, and the interaction is repulsive at all distances.

# %%
from cc_analysis.dataset import read
from cc_analysis.utility import Config, plot
from units.atomic_units import MHz, cm3_per_s

CFG = Config("outputs/nacs_2")  # relative to the directory of this file, the working directory of a notebook

DETUNING = "detuning[sigma_plus]"
COMPENSATION = 6  # MHz, where the dipole–dipole interactions nearly cancel

# %% [markdown]
# ## Loss
# Rate constants of the loss of both kinds: transitions to other dressed states, and the flux that reaches the
# short range (250 bohr). They are for identical molecules, with the factor `g = 2`.
#
# The fields can exchange photons: the pair absorbs a photon of one field and emits one into the other, while
# the molecules change their dressed state. Such states are only a few MHz away, and without them in the basis
# the loss is far too low. `w` is the largest number of exchanged photons.

# %%
LOSSES = [
    ("loss_single", "σ+ alone", "orange", "-"),
    ("loss_exchange_0", "σ+ and π, w = 0", "lightsteelblue", ":"),
    ("loss_exchange_1", "σ+ and π, w = 1", "cornflowerblue", "--"),
    ("loss_exchange_2", "σ+ and π, w = 2", "royalblue", "-."),
    ("loss_exchange_3", "σ+ and π, w = 3", "navy", "-"),
]

fig, ax = plot(figsize=(9, 6), layout="constrained")

for name, label, color, style in LOSSES:
    rates = read(CFG.DATA_PATH / name).cross_sections(g=2).data.sort_values(DETUNING)
    loss = (rates["rate_inelastic"] + rates["rate_reactive"]) * cm3_per_s
    ax.plot(rates[DETUNING] * MHz, loss, style, color=color, label=label)

ax.axvline(COMPENSATION, ls=":", color="gray")
ax.set_yscale("log")
ax.set_xlabel("Detuning of σ+ [MHz]")
ax.set_ylabel("Loss rate [cm$^3$/s]")
ax.legend(fontsize=14);

# %% [markdown]
# ## Scattering length
# Real part of the scattering length at 10 nK. At the compensation it is positive, as that of a repulsive
# potential. Away from it the potential becomes attractive at long range, the scattering length changes sign
# and diverges where the potential starts to hold a bound state.

# %%
scattering = read(CFG.DATA_PATH / "scattering_length")
lengths = scattering.data.sort_values(DETUNING)

fig, ax = plot(figsize=(9, 6), layout="constrained")

ax.plot(lengths[DETUNING] * MHz, [a.real for a in lengths["scattering_length"]], "o-", color="navy")
ax.axvline(COMPENSATION, ls=":", color="gray")
ax.axhline(0, color="gray", lw=1)
ax.set_xlabel("Detuning of σ+ [MHz]")
ax.set_ylabel("Scattering length [bohr]")
ax.set_ylim(-20000, 20000);
