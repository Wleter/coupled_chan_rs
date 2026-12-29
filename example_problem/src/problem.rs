//! `atom with fine structure`: an atom with the electronic orbital angular momentum `L` and spin
//! `S`, e.g. boron in its `2P` ground state, colliding with an atom without internal structure,
//! e.g. helium, in a magnetic field `B`.
//!
//! The Hamiltonian is
//!
//! ```text
//! H = a_so L · S + B (g_l L_z + g_s S_z) + V(r) + kinetic energy,
//! ```
//!
//! in the states `|L m_L⟩|S m_S⟩` of the atom and one partial wave `l` of the relative motion.
//! `L · S` couples states of equal `m_L + m_S`. The potential `V(r)` is isotropic, the same in all
//! states, so collisions change neither the state of the atom nor `l`, `m_l`.
//!
//! The file follows the steps of defining a problem:
//!
//! 1. the inputs, which are read from an input file;
//! 2. the factors of the states and the operators on them;
//! 3. the Hamiltonian, as a list of terms: a factor or a curve times an operator;
//! 4. the modifiers: which inputs can be scanned, and in which calculations;
//! 5. the calculations: the standard ones and one of this project.

use anyhow::{
    Result,
    ensure,
};
use coupled_chan_rs::atomic_systems::{
    HalfI32Scheme,
    HalfU32Scheme,
};
use coupled_chan_rs::cc_calculations::{
    Calculations,
    DependenceCalc,
    standard_calculations,
};
use coupled_chan_rs::hilbert_space::factor_operator::FactorOperator;
use coupled_chan_rs::hilbert_space::factor_space::{
    FactorId,
    FactorSpace,
    ProductState,
};
use coupled_chan_rs::hilbert_space::{
    factor_diag_mel,
    factor_mel,
};
use coupled_chan_rs::prelude::*;
use coupled_chan_rs::spin_algebra::half_integer::{
    HalfI32,
    HalfU32,
};
use coupled_chan_rs::spin_algebra::ops::{
    dot,
    proj_z,
};
use coupled_chan_rs::spin_algebra::{
    Spin,
    get_spin_basis,
};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::excitation::{
    ExcitationCalc,
    excitation_mods,
};

// Step 1: the inputs.
//
// They are in two groups: what defines the basis, and the parameters of the Hamiltonian.
// `Deserialize` reads them from an input file, `JsonSchema` checks the file, with
// `deny_unknown_fields` also for misspelled names. `Parameters` makes each field an input that can
// be changed between the points of a scan; a type of its own needs `PartialEq`, to see a change.

/// The angular momenta of the atom.
#[derive(Clone, Debug, PartialEq, Deserialize, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct AtomRecipe {
    /// electronic orbital angular momentum `L`
    pub orbital: u32,
    /// electronic spin `S`
    #[schemars(with = "HalfU32Scheme")]
    pub spin: HalfU32,
}

/// The basis recipe: the atom, the partial wave and the selected states.
#[derive(Clone, Debug, Deserialize, Parameters, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct FineStructureBasis {
    pub atom: AtomRecipe,
    /// partial wave `l` of the relative motion
    pub l: u32,
    /// projection `m_L + m_S` of the selected states, which is conserved; all states if absent
    #[serde(default)]
    #[schemars(with = "Option<HalfI32Scheme>")]
    pub projection: Option<HalfI32>,
}

/// The parameters of the Hamiltonian, values with units, e.g. `[10.0, "cm_inv"]`.
#[derive(Clone, Debug, Deserialize, Parameters, JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct FineStructureParams {
    pub red_mass: Scalar<Mass>,
    pub magnetic_field: Scalar<MagneticField>,
    /// spin–orbit constant, the factor of `L · S`
    pub a_so: Scalar<Energy>,
    /// g-factor of `L`; the energy in a field is `+g_l B m_L`
    pub g_l: Scalar<MagneticDipole>,
    /// g-factor of `S`; the energy in a field is `+g_s B m_S`
    pub g_s: Scalar<MagneticDipole>,
    /// potential between the atoms
    pub potential: Interactions,
}

// Step 2: the factors and the operators.

/// The factors `|L m_L⟩` and `|S m_S⟩`, whose products are the states of the atom.
///
/// The operators are given by matrix elements on the factors they act on. In the other factors they
/// are diagonal.
struct FineStructureAtom {
    orbital: FactorId<Spin>,
    spin: FactorId<Spin>,
}

impl FineStructureAtom {
    /// Adds the factors of the atom to `space`, each with all projections.
    fn push(space: &mut FactorSpace, recipe: &AtomRecipe) -> Self {
        Self {
            orbital: space.push_factor(get_spin_basis(recipe.orbital)),
            spin: space.push_factor(get_spin_basis(recipe.spin)),
        }
    }

    /// Returns the projection `m_L + m_S` of `state`.
    fn projection(&self, state: ProductState) -> HalfI32 {
        state[self.orbital].m + state[self.spin].m
    }

    /// Returns the operator `L · S`, which couples `m_L, m_S` to `m_L ± 1, m_S ∓ 1`.
    fn spin_orbit(&self) -> FactorOperator {
        factor_mel!([self.orbital, self.spin], |[l, s]| dot(l, s))
    }

    /// Returns the operator `L_z`.
    fn orbital_z(&self) -> FactorOperator {
        factor_mel!([self.orbital], |[l]| proj_z(l))
    }

    /// Returns the operator `S_z`.
    fn spin_z(&self) -> FactorOperator {
        factor_mel!([self.spin], |[s]| proj_z(s))
    }

    /// Returns the identity, the operator of an isotropic potential.
    fn identity(&self) -> FactorOperator {
        factor_diag_mel!([self.orbital], |[_l]| 1.0)
    }
}

/// An atom with fine structure and an atom without internal structure in a magnetic field.
pub struct FineStructureProblem;

type FineStructureInputs = ProblemInputs<FineStructureProblem>;

impl Problem for FineStructureProblem {
    type BasisRecipe = FineStructureBasis;
    type Params = FineStructureParams;

    const NAME: &str = "atom with fine structure";
    const DESCRIPTION: &str = "Atom with fine structure + structureless atom in a magnetic field";

    /// Checks that the atom has states of the selected projection.
    fn validate(basis: &FineStructureBasis, _params: &FineStructureParams) -> Result<()> {
        if let Some(projection) = basis.projection {
            let max = 2 * basis.atom.orbital + basis.atom.spin.double_value();
            let doubled = projection.double_value().unsigned_abs();

            ensure!(
                doubled <= max && (max - doubled).is_multiple_of(2),
                "the atom has no states of projection {projection}"
            );
        }

        Ok(())
    }

    // Step 3: the Hamiltonian.
    //
    // `inputs` are not values but handles of values, which a scan changes. What is calculated from
    // them is a node of a graph, `derived!` creates one from the listed inputs and nodes. After a
    // change of an input only the nodes that depend on it are calculated again, e.g. no operators
    // after a change of the field. `no_eq` is for results that cannot be compared with the previous
    // ones, whose dependents are then always calculated again.
    fn build(mut graph: GraphBuilder, inputs: FineStructureInputs) -> System<FineStructureInputs> {
        let Inputs { basis, params } = inputs;

        // the factors, i.e. the space of all products |L m_L⟩|S m_S⟩
        let atom = structure_node(&mut graph, basis.atom, FineStructureAtom::push);

        // the channels: the products of the selected projection, all with the partial wave `l`,
        // which gives the centrifugal energy
        let FineStructureBasisInputs { l, projection, .. } = basis;
        let states = derived!(graph, no_eq, |atom, l, projection| {
            let (space, atom) = &*atom;

            space.select(|state| projection.is_none_or(|m| atom.projection(state) == m), |_| *l)
        });

        let potential = params.potential;
        let curve = derived!(graph, no_eq, |potential| potential.interactions());

        // the terms, a pair of factors is their product; units are converted by the builder
        let mut builder = HamiltonianBuilder::new(graph, inputs, atom, states, params.red_mass);
        let field = params.magnetic_field;
        builder.asymptotic_term("spin_orbit", params.a_so, FineStructureAtom::spin_orbit);
        builder.asymptotic_term("zeeman_l", (params.g_l, field), FineStructureAtom::orbital_z);
        builder.asymptotic_term("zeeman_s", (params.g_s, field), FineStructureAtom::spin_z);
        builder.radial_term("potential", curve, FineStructureAtom::identity);

        builder.build()
    }

    // Step 4: the modifiers.
    //
    // The name of a modifier is the name of the parameter in the `grid` of an input file. Each list
    // is for other calculations, so that only parameters that make sense can be scanned.

    /// Parameters of scans of the energy levels of the separated atoms.
    fn levels_mods<C: 'static>() -> ModifierRegistry<FineStructureInputs, C> {
        ModifierRegistry::new().with(
            "magnetic_field",
            ModifierRecipe::set_input(|i: &FineStructureInputs| i.params.magnetic_field),
        )
    }

    /// Parameters that a search of bound states may vary; it needs those that move the states
    /// monotonically. Scattering can be scanned over them too. The reduced mass does not change the
    /// levels, so it is only here.
    fn bound_search_mods<C: 'static>() -> ModifierRegistry<FineStructureInputs, C> {
        Self::levels_mods().with(
            "red_mass",
            ModifierRecipe::set_input(|i: &FineStructureInputs| i.params.red_mass),
        )
    }

    /// Parameters of the basis, for scans of scattering and of bound states.
    fn basis_mods<C: 'static>() -> ModifierRegistry<FineStructureInputs, C> {
        ModifierRegistry::new().with("l", ModifierRecipe::set_input(|i: &FineStructureInputs| i.basis.l))
    }

    // Step 5: the calculations.
    //
    // An input file selects one by its name. Without this function the problem has the standard
    // calculations. Those that make no sense for a problem can be removed, e.g. with
    // `calculations.remove("reactive scattering scan")`.

    /// Returns the standard calculations and the excitation energies, which are scanned over the
    /// same parameters as the levels.
    fn calculations() -> Calculations<Self> {
        let modifiers = Self::levels_mods().extend(excitation_mods());
        let excitation = DependenceCalc::new(ExcitationCalc, modifiers);

        let mut calculations = standard_calculations();
        calculations.insert("excitation scan".into(), Box::new(excitation));

        calculations
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use coupled_chan_rs::cc_system::au;

    use super::*;

    /// Returns the system of a `2P` atom in the field `tesla`, with the states of
    /// `m_L + m_S = projection` (all if `None`).
    pub(crate) fn system(projection: Option<HalfI32>, tesla: f64) -> System<FineStructureInputs> {
        let basis = FineStructureBasis {
            atom: AtomRecipe {
                orbital: 1,
                spin: HalfU32::from_doubled(1),
            },
            l: 0,
            projection,
        };
        let params = params(tesla);
        FineStructureProblem::validate(&basis, &params).unwrap();

        FineStructureProblem::system(basis, params)
    }

    /// Returns the energies of the states of [`system`] in units of `a_so`.
    fn levels(projection: Option<HalfI32>, tesla: f64) -> Vec<f64> {
        let a_so = au(&params(tesla).a_so);
        let states = system(projection, tesla).asymptotic_states();

        states.eigenstates.levels.asymptote.iter().map(|e| e / a_so).collect()
    }

    fn params(tesla: f64) -> FineStructureParams {
        FineStructureParams {
            red_mass: Scalar::new(3.0, Mass, "u"),
            magnetic_field: Scalar::new(tesla, MagneticField, "Tesla"),
            a_so: Scalar::new(10.0, Energy, "cm_inv"),
            g_l: Scalar::new(1.0, MagneticDipole, "mu_bohr"),
            g_s: Scalar::new(2.0, MagneticDipole, "mu_bohr"),
            potential: Interactions::Null,
        }
    }

    fn assert_levels(levels: &[f64], expected: &[f64]) {
        assert_eq!(levels.len(), expected.len());
        for (level, expected) in levels.iter().zip(expected) {
            assert!((level - expected).abs() < 1e-14, "{levels:?}, expected {expected}");
        }
    }

    /// `L · S = (J (J + 1) - L (L + 1) - S (S + 1)) / 2`: two states of `J = 1/2`, four of `3/2`.
    #[test]
    fn test_fine_structure() {
        assert_levels(&levels(None, 0.0), &[-1.0, -1.0, 0.5, 0.5, 0.5, 0.5]);
    }

    /// The states `m_L = ±1, m_S = ±1/2` are not coupled to others, their energy is linear in the
    /// field: `a_so / 2 ± B (g_l + g_s / 2)`.
    #[test]
    fn test_stretched_states() {
        for tesla in [0.1, 1.0, 10.0] {
            let params = params(tesla);
            let shift = au(&params.magnetic_field) * (au(&params.g_l) + au(&params.g_s) / 2.0) / au(&params.a_so);

            for (doubled, expected) in [(3, 0.5 + shift), (-3, 0.5 - shift)] {
                assert_levels(&levels(Some(HalfI32::from_doubled(doubled)), tesla), &[expected]);
            }
        }
    }
}
