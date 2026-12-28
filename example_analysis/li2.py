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
from cc_analysis.dataset import partially_absorbing, read
from cc_analysis.utility import Config, plot, plot_many
from numpy.typing import NDArray
from units.atomic_units import Gauss, GHz

CFG = Config("outputs/li2")  # relative to the directory of this file, the working directory of a notebook

NON_REACTIVE_COLOR = "#2a78d6"
REACTIVE_COLOR = "#eb6834"



# %%
def scattering_lengths(name: str) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    """Returns the magnetic fields in gauss and the scattering lengths in bohr of a dataset."""
    data = read(CFG.DATA_PATH / name).skip_failed()

    return data["magnetic_field"] * Gauss, data["scattering_length"]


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
axes[0].legend(loc="lower left")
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
resonances = read(CFG.DATA_PATH / "resonances").data.dropna(subset=["magnetic_field_res"])
resonances = resonances.assign(
    b_res=resonances["magnetic_field_res"] * Gauss,
    width=resonances["width"] * Gauss,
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
ax = read(CFG.DATA_PATH / "levels").plot("energies", unit=GHz)
ax.set_xlim(0, 1200);

# %% [markdown]
# ## Bound states
# Energies relative to the entrance channel. The states are told apart by their number of nodes and
# reach zero energy at a resonance (dotted lines).
#
# Right: the state of the narrow resonance. The lines are from the search over the energy at given
# fields (`bounds`), the points from the search over the field at given energies (`fields`).

# %%
bounds = read(CFG.DATA_PATH / "bounds")
fields = read(CFG.DATA_PATH / "fields")

fig, axes = plot_many(1, 2, figsize=(13, 5), layout="constrained")

for ax in axes:
    bounds.plot("energy", by="nodes", ax=ax, lw=2)
    for b_res in resonances["b_res"]:
        ax.axvline(b_res, ls=":", color="gray")
fields.plot("energy", x="magnetic_field", by="nodes", ax=axes[1], ls="none", marker="o", ms=8, markeredgecolor="white")
axes[1].get_legend().remove()  # the colors are the same on the left

axes[0].set_xlim(0, 1200)
axes[1].set_xlim(600, 630)
axes[1].set_ylim(-0.095, 0.005);

# %% [markdown]
# ## Partial absorption
# Scattering length for the loss probability 0.6 of a single encounter with short range, the rest of the
# flux is reflected at `r_min` with the given phase. It is obtained from the calculation with the full
# absorption, by its input `short_range_reflection`.

# %%
LOSS_PROBABILITY = 0.6

reactive = read(CFG.DATA_PATH / "reactive_scattering").skip_failed()

fig, axes = plot_many(1, 2, figsize=(13, 5), layout="constrained")

for phase, label in [(0, "0"), (0.5 * np.pi, "π/2"), (np.pi, "π"), (1.5 * np.pi, "3π/2")]:
    partial = partially_absorbing(reactive, LOSS_PROBABILITY, phase)
    for ax, part in zip(axes, ["real", "imag"]):
        partial.plot("scattering_length", part=part, ax=ax, lw=2, label=f"phase {label}")

for ax in axes:
    ax.set_xlim(0, 1200)
axes[0].legend(loc="lower left")
axes[1].get_legend().remove();  # the colors are the same on the left
