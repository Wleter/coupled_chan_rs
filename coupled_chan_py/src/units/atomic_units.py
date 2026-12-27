from __future__ import annotations

from math import pi, tau
from .quantity import *

def atomic_units_table(constants: FundamentalConstantsSI) -> UnitSystemTable:
    # defining constants
    hbar = constants.reduced_planck
    e = constants.elementary_charge
    m_e = constants.electron_mass
    permittivity = 4.0 * pi * constants.electric_vacuum_permittivity

    bohr = permittivity * hbar * hbar / (m_e * e * e)
    hartree_energy = hbar * hbar / (m_e * bohr * bohr)
    atomic_time = hbar / hartree_energy

    return UnitSystemTable(
        mass_kg=m_e,
        length_m=bohr,
        time_s=atomic_time,
        charge_c=e,
        temperature_k=1.0,
        amount_mol=1.0,
        luminous_intensity_cd=1.0,
    )


ATOMIC_UNITS_TABLE = atomic_units_table(CODATA_2022)

@dataclass(frozen=True)
class Unit:
    quantity: Quantity
    to_si: float
    #: Symbol in the labels of plots.
    symbol: str

    # numpy arrays leave `array * unit` to `__rmul__` as a whole, otherwise they apply it to each element
    # and return an array of objects
    __array_ufunc__ = None

    def __rmul__(self, other):
        return other * ATOMIC_UNITS_TABLE.as_si(self.quantity.dimension()) / self.to_si

    def __rtruediv__(self, other):
        return other * self.to_si / ATOMIC_UNITS_TABLE.as_si(self.quantity.dimension())



# Hartree and bohr are from the table, so that they convert atomic units to exactly the same numbers
Hartree = Unit(Energy, ATOMIC_UNITS_TABLE.as_si(Energy.dimension()), "Hartree")
Kelvin = Unit(Energy, CODATA_2022.boltzmann_constant, "K")
cm_inv = Unit(Energy, 100.0 * tau * CODATA_2022.reduced_planck * CODATA_2022.speed_of_light, "cm⁻¹")
eV = Unit(Energy, 1.602_176_634e-19, "eV")
Hz = Unit(Energy, tau * CODATA_2022.reduced_planck, "Hz")
kHz = Unit(Energy, 1e3 * tau * CODATA_2022.reduced_planck, "kHz")
MHz = Unit(Energy, 1e6 * tau * CODATA_2022.reduced_planck, "MHz")
GHz = Unit(Energy, 1e9 * tau * CODATA_2022.reduced_planck, "GHz")
THz = Unit(Energy, 1e12 * tau * CODATA_2022.reduced_planck, "THz")

m_e = Unit(Mass, 9.109_383_713_9e-31, "mₑ")
u = Unit(Mass, 1.660_539_068_92e-27, "u")

m = Unit(Length, 1, "m")
cm = Unit(Length, 1e-2, "cm")
nm = Unit(Length, 1e-9, "nm")
pm = Unit(Length, 1e-12, "pm")
bohr = Unit(Length, ATOMIC_UNITS_TABLE.length_m, "bohr")
Angstrom = Unit(Length, 1e-10, "Å")

s = Unit(Time, 1, "s")
ms = Unit(Time, 1e-3, "ms")
ns = Unit(Time, 1e-9, "ns")
ps = Unit(Time, 1e-12, "ps")

cm3_per_s = Unit(ReactionRate, 1e-6, "cm³/s")

Gauss = Unit(MagneticField, 1e-4, "G")
Tesla = Unit(MagneticField, 1.0, "T")

mu_bohr = Unit(MagneticDipole, 9.274_010_065_7e-24, "μ_B")
mu_nuclear = Unit(MagneticDipole, 5.050_783_739_3e-27, "μ_N")

V_per_m = Unit(ElectricField, 1., "V/m")
V_per_cm = Unit(ElectricField, 1e2, "V/cm")
kV_per_cm = Unit(ElectricField, 1e5, "kV/cm")

Debye = Unit(ElectricDipole, 1e-21 / 299_792_458.0, "D")

#: Units by their names in the input files.
INPUT_UNITS: dict[str, Unit] = {
    "au": Hartree,  # only energies have a unit of this name
    "Hartree": Hartree,
    "Kelvin": Kelvin,
    "eV": eV,
    "cm_inv": cm_inv,
    "Hz": Hz,
    "kHz": kHz,
    "MHz": MHz,
    "GHz": GHz,
    "THz": THz,
    "m_e": m_e,
    "u": u,
    "nm": nm,
    "pm": pm,
    "bohr": bohr,
    "Angstrom": Angstrom,
    "Gauss": Gauss,
    "Tesla": Tesla,
    "mu_bohr": mu_bohr,
    "mu_nuclear": mu_nuclear,
    "V/m": V_per_m,
    "V/cm": V_per_cm,
    "kV/cm": kV_per_cm,
    "D": Debye,
    "Debye": Debye,
}
