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
# # ⁶Li₂ scattering length with and without a reaction, Feshbach resonances, bound states and levels
#
# The data are calculated from the inputs in `example_inputs/2li6`, see `README.md`.
#
# In the reactive case all flux that reaches `r_min` = 6 bohr on the singlet potential is lost; the
# triplet potential is closed there. The scattering length is then complex, `a = α - iβ` with `β > 0`.

# %%
import numpy as np
from cc_analysis.dataset import SMatrix, read_dataset, read_scattering
from cc_analysis.utility import Config, plot, plot_many
from numpy.typing import NDArray
from units.atomic_units import Gauss, GHz

CFG = Config("outputs/li2")  # relative to the directory of this file, the working directory of a notebook

NON_REACTIVE_COLOR = "#2a78d6"
REACTIVE_COLOR = "#eb6834"


# %%
def scattering_lengths(name: str) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    """Returns the magnetic fields in gauss and the scattering lengths in bohr of a dataset."""
    data = read_scattering(CFG.DATA_PATH / name).dropna(subset=["s_matrix"])
    field = np.asarray(data["magnetic_field"], dtype=np.float64) * (1.0 * Gauss)
    lengths = [s.scattering_length() for s in data["s_matrix"] if isinstance(s, SMatrix)]

    return field, np.array(lengths, dtype=np.complex128)


def with_poles(
    field: NDArray[np.float64], a: NDArray[np.float64], min_jump: float = 2000.0
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Returns `field` and `a` with NaN inserted at each jump between large values of opposite signs,
    so that no line is drawn across a pole."""
    poles = np.flatnonzero((a[:-1] * a[1:] < 0) & (np.abs(np.diff(a)) > min_jump)) + 1

    return np.insert(field, poles, np.nan), np.insert(a, poles, np.nan)


field, a = scattering_lengths("scattering")
field_reactive, a_reactive = scattering_lengths("reactive_scattering")

# %% [markdown]
# ## Real part
# Right: the narrow resonance near 621 G.

# %%
fig, axes = plot_many(1, 2, figsize=(13, 5), layout="constrained")

for ax in axes:
    ax.plot(*with_poles(field, a.real), lw=2, color=NON_REACTIVE_COLOR, label="no reaction")
    ax.plot(field_reactive, a_reactive.real, lw=2, color=REACTIVE_COLOR, label="reactive")
    ax.set_xlabel("Magnetic field [G]")

axes[0].set_ylabel("Re a [bohr]")
axes[0].set_xlim(0, 1200)
axes[0].set_ylim(-6000, 6000)
axes[0].legend(loc="upper left")

axes[1].set_xlim(620, 623)
axes[1].set_xticks([620, 621, 622, 623])
axes[1].set_ylim(-3000, 3000);

# %% [markdown]
# ## Imaginary part
# `β = -Im a` gives the loss at low energy. It vanishes without a reaction.

# %%
fig, ax = plot(figsize=(8, 5), layout="constrained")

ax.plot(field, -a.imag, lw=2, color=NON_REACTIVE_COLOR, label="no reaction")
ax.plot(field_reactive, -a_reactive.imag, lw=2, color=REACTIVE_COLOR, label="reactive")
ax.set_xlabel("Magnetic field [G]")
ax.set_ylabel("−Im a [bohr]")
ax.set_xlim(0, 1200)
ax.legend();

# %% [markdown]
# ## Resonances
# Positions `B_res`, widths `Δ` and background scattering lengths `a_bg` of `a(B) = a_bg (1 - Δ / (B - B_res))`,
# without a reaction. `Δ` and `a_bg` are missing for a resonance that is too narrow to be fitted.

# %%
resonances = read_dataset(CFG.DATA_PATH / "resonances").dropna(subset=["parameter_res"])
resonances = resonances.assign(
    b_res=resonances["parameter_res"] * (1.0 * Gauss),
    width=resonances["width"] * (1.0 * Gauss),
).sort_values("b_res")
resonances[["b_res", "width", "a_bg"]]

# %% [markdown]
# Every fit is compared with the scan around its resonance. The fits are local: `a_bg` of the narrow
# resonance is the value of the broad one at that field.

# %%
FIT_COLOR = "#0b0b0b"
MIN_HALF_RANGE = 1.0  # G

fig, axes = plot_many(1, len(resonances), figsize=(6.5 * len(resonances), 5), layout="constrained")

for ax, (b_res, width, a_bg) in zip(axes, resonances[["b_res", "width", "a_bg"]].to_numpy(dtype=np.float64)):
    fitted = np.isfinite(width)
    half_range = max(MIN_HALF_RANGE, 1.2 * abs(width)) if fitted else MIN_HALF_RANGE

    ax.plot(*with_poles(field, a.real), lw=2, color=NON_REACTIVE_COLOR, label="scan")
    if fitted:
        b = b_res + np.linspace(-half_range, half_range, 2000)  # an even number of points avoids the pole
        ax.plot(*with_poles(b, a_bg * (1 - width / (b - b_res))), "--", lw=2, color=FIT_COLOR, label="fit")
        ax.set_ylim(-8 * abs(a_bg), 8 * abs(a_bg))
    ax.axvline(b_res, ls=":", color="gray", label="$B_{res}$")

    ax.set_xlim(b_res - half_range, b_res + half_range)
    ax.ticklabel_format(useOffset=False)
    ax.set_xlabel("Magnetic field [G]")
    title = f"$B_{{res}}$ = {b_res:.3f} G"
    ax.set_title(f"{title}, Δ = {width:.3g} G" if fitted else title, fontsize=16)

axes[0].set_ylabel("Re a [bohr]")
axes[0].legend(loc="lower left");

# %% [markdown]
# ## Levels
# Energies of the separated atoms, the thresholds of the channels. The lowest one is the entrance channel.

# %%
levels = read_dataset(CFG.DATA_PATH / "levels")

fig, ax = plot(figsize=(8, 5), layout="constrained")

ax.plot(levels["magnetic_field"] * (1.0 * Gauss), np.stack(levels["energies"]) * (1.0 * GHz), lw=2, color=NON_REACTIVE_COLOR)
ax.set_xlabel("Magnetic field [G]")
ax.set_ylabel("Energy [GHz]")
ax.set_xlim(0, 1200);

# %% [markdown]
# ## Bound states
# Energies relative to the entrance channel. The states are told apart by their number of nodes and
# reach zero energy at a resonance (dotted lines).
#
# Right: the state of the narrow resonance. The lines are from the search over the energy at given
# fields (`bounds`), the points from the search over the field at given energies (`fields`).

# %%
STATE_COLORS = ["#1baf7a", "#4a3aa7"]

bounds = read_dataset(CFG.DATA_PATH / "bounds").dropna(subset=["parameter"])
bounds = bounds.assign(b=bounds["magnetic_field"] * (1.0 * Gauss), e=bounds["parameter"] * (1.0 * GHz))
fields = read_dataset(CFG.DATA_PATH / "fields").dropna(subset=["parameter"])
fields = fields.assign(b=fields["parameter"] * (1.0 * Gauss), e=fields["energy"] * (1.0 * GHz))

fig, axes = plot_many(1, 2, figsize=(13, 5), layout="constrained")

for ax in axes:
    for nodes, color in zip(sorted(bounds["nodes"].unique()), STATE_COLORS, strict=True):
        state = bounds[bounds["nodes"] == nodes]
        ax.plot(state["b"], state["e"], lw=2, color=color, label=f"{nodes:.0f} nodes")
        if ax is axes[1]:
            state = fields[fields["nodes"] == nodes]
            ax.plot(state["b"], state["e"], "o", ms=8, color=color, markeredgecolor="white")
    for b_res in resonances["b_res"]:
        ax.axvline(b_res, ls=":", color="gray")
    ax.set_xlabel("Magnetic field [G]")

axes[0].set_ylabel("Energy [GHz]")
axes[0].set_xlim(0, 1200)
axes[0].legend(loc="lower right")

axes[1].set_xlim(600, 630)
axes[1].set_ylim(-0.095, 0.005);
