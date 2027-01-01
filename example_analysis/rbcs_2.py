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
# # Microwave shielding of RbCs collisions: adiabats and loss
#
# The results reconstruct those of T. Karman and J. M. Hutson:
#
# - *Microwave shielding of ultracold polar molecules*,
#   [Phys. Rev. Lett. 121, 163401 (2018)](https://doi.org/10.1103/PhysRevLett.121.163401), Fig. 2: loss over
#   the Rabi frequency and the detuning;
# - *Microwave shielding of ultracold polar molecules with imperfectly circular polarization*,
#   [arXiv:1908.01759](https://arxiv.org/abs/1908.01759), Fig. 3: adiabats at a fixed
#   orientation.
#
# The data are calculated from the inputs in `example_inputs/2RbCs`, see `README.md`.
#
# The molecules are rigid rotors without spins. A microwave field near the transition `n = 0 → 1` dresses them,
# and both collide in the upper of the dressed states. The dipole–dipole interaction couples this state to a
# repulsive one, which keeps the molecules from the short range, where they are lost.
#
# Here the Rabi frequency `Ω` is the splitting of the dressed states in resonance. The papers write the coupling
# as `Ω`, which is half of it: `Ω(paper) = Ω / 2`. The figures use the values of the papers.

# %%
import numpy as np
from cc_analysis.dataset import read
from cc_analysis.utility import Config, plot_many
from matplotlib.colors import LogNorm
from scipy.special import sph_harm_y
from units.atomic_units import MHz, cm3_per_s

CFG = Config("outputs/rbcs_2")  # relative to the directory of this file, the working directory of a notebook

ROT_CONST = 490.17  # MHz, as in `RbCs_no_spins.json5`

# %% [markdown]
# ## Adiabats at a fixed orientation
# Eigenvalues of the Hamiltonian without the kinetic energy for a fixed angle `θ` between the intermolecular axis
# and the axis of the field (direction of propagation for the circular, of polarization for the linear field),
# relative to the energy of two molecules in the upper dressed state.
#
# The calculations use partial waves, in which the dipole–dipole interaction `Σ_q T_q C_q(θ, φ)` is a matrix between
# the states `|i⟩|l m⟩`. Its elements between `l = 0` and `l = 2` give the interaction at a fixed orientation,
# a matrix between the states `|i⟩` of the molecules and the photons:
#
# `V(θ)_ij = Σ_m ⟨i, 0 0|V|j, 2 m⟩ Y_2m(θ, 0) / Y_00`.

# %%
PHOTON_STATES = 3  # N = 0, -1, -2

dipole_dipole = read(CFG.DATA_PATH / "terms_dipole_dipole")
matrix = dipole_dipole["matrices"][0, 0]
size = len(matrix) // 6  # states |i⟩; the basis has each with |0 0⟩ and with the five |2 m⟩

# μ² in atomic units, from the factor μ² / r³ of the term
distance, _ = dipole_dipole.input["calculation_parameters"]["distance"]  # bohr
DIPOLE_SQUARED = dipole_dipole["couplings"][0, 0] * distance**3

# states with l = 2 are ordered by N, then by m, then by the state of the molecules
COUPLINGS = matrix[:size, size:].reshape(size, PHOTON_STATES, 5, -1)


def dipole_dipole_at(theta: float) -> np.ndarray:
    """Dipole–dipole interaction times r³ at the angle `theta` in radians."""
    harmonics = np.array([sph_harm_y(2, m, theta, 0).real for m in range(-2, 3)])
    harmonics /= sph_harm_y(0, 0, 0, 0).real

    return DIPOLE_SQUARED * np.einsum("m,inmj->inj", harmonics, COUPLINGS).reshape(size, size)


def molecules(name: str, rabi_frequency: float, detuning: float) -> np.ndarray:
    """Hamiltonian of separated molecules from the terms `name`, with the parameters of the field in MHz."""
    terms = read(CFG.DATA_PATH / name)
    hamiltonian = np.zeros((size, size))

    for term, factor, matrix in zip(terms["names"][0], terms["couplings"][0], terms["matrices"][0]):
        # the terms of the field are the only ones that depend on its parameters
        if term.startswith("photons"):
            factor = (2 * ROT_CONST + detuning) / MHz
        elif term.startswith("microwave"):
            factor = rabi_frequency / MHz

        hamiltonian += factor * matrix[:size, :size]

    return hamiltonian


# %% [markdown]
# Weakly dressed molecules (top, `Ω ≪ Δ`) start in the ground state, and the repulsive state crosses it near
# 800 bohr. In the circular field (left) the crossing is avoided for all orientations. In the linear one (right)
# the states are not coupled at `θ = 0`: this is a hole in the shield. In resonance (bottom) it is the same.
#
# The paper gives `Ω = 0.2 MHz` for all panels. The thresholds in its lower panels are those of `Ω = 0.5 MHz`,
# which is used here.

# %%
DISTANCES = np.linspace(300, 3000, 541)  # bohr
ANGLES = [(0, "blue", "-"), (45, "orange", "--"), (90, "green", ":")]
PANELS = [
    # terms, Ω of the paper and Δ in MHz
    ("terms_circular", 0.2, 1, "circular, Ω ≪ Δ"),
    ("terms_linear", 0.2, 1, "linear, Ω ≪ Δ"),
    ("terms_circular", 0.5, 0, "circular, Δ = 0"),
    ("terms_linear", 0.5, 0, "linear, Δ = 0"),
]

fig, axes = plot_many(2, 2, figsize=(13, 9), sharex=True, sharey=True, layout="constrained")

for ax, (name, rabi, detuning, title) in zip(axes, PANELS):
    hamiltonian = molecules(name, 2 * rabi, detuning)
    # energy of a molecule in the upper dressed state, in the rotating-wave approximation
    upper_state = (-detuning + np.hypot(2 * rabi, detuning)) / 2

    for angle, color, style in ANGLES:
        interaction = dipole_dipole_at(np.radians(angle))
        adiabats = np.linalg.eigvalsh(hamiltonian + interaction / DISTANCES[:, None, None] ** 3) * MHz
        lines = ax.plot(DISTANCES, adiabats - 2 * upper_state, style, color=color)
        lines[0].set_label(f"θ = {angle}°")  # one entry in the legend for all adiabats of an angle

    ax.set_title(title)

axes[0, 0].set_xlim(300, 3000)
axes[0, 0].set_ylim(-1.1, 0.6)
axes[0, 0].legend(loc="upper right", fontsize=14)
fig.supxlabel("Distance [bohr]")
fig.supylabel("Energy / h [MHz]");

# %% [markdown]
# ## Loss over the Rabi frequency and the detuning
# Collisions at the energy of 1 μK in the circular field. Left: the probability to reach the short range
# (100 bohr), where all molecules are lost. Right: the rate constant of transitions to lower dressed states,
# induced by the field.
#
# Shielding needs `Ω ≳ Δ`. The rates are for identical molecules, with the factor `g = 2`. Those of the first
# paper are smaller by this factor, as follows from its color scales: the rate at the probability 1 is that of
# `g = 1`. Only the total projection 0 is calculated, the one with the s wave.

# %%
LOSSES = [
    ("probability", "Short-range probability", (1e-5, 1)),
    ("rate_inelastic", "Induced loss [cm$^3$/s]", (1e-15, 1e-10)),
]


def heatmap(ax, data, name, limits):
    """Shows the column `name` over the Rabi frequency (of the paper) and the detuning."""
    x, y = "rabi_frequency[sigma_plus]", "detuning[sigma_plus]"
    table = data.pivot(index=y, columns=x, values=name)
    mesh = ax.pcolormesh(
        table.columns * MHz / 2, table.index * MHz, table, norm=LogNorm(*limits), cmap="viridis", shading="gouraud"
    )
    ax.grid(False)
    ax.set_xscale("log")
    ax.set_yscale("log")

    return mesh


scattering = read(CFG.DATA_PATH / "loss_detuning")
losses = scattering.cross_sections(g=2).data
losses["probability"] = [s.reactive() for s in scattering["s_matrix"]]
losses["rate_inelastic"] *= cm3_per_s

fig, axes = plot_many(1, 2, figsize=(14, 5.5), sharey=True, layout="constrained")

for ax, (name, label, limits) in zip(axes, LOSSES):
    fig.colorbar(heatmap(ax, losses, name, limits), ax=ax, label=label, extend="both")
    ax.set_xlabel("Ω of the paper [MHz]")

axes[0].set_ylabel("Detuning Δ [MHz]");
