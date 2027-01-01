//! `microwave shielding`: two identical polar molecules dressed by microwave fields near the
//! transition `n = 0 → 1`, optionally also in a static electric field (Karman, Hutson, Phys. Rev.
//! Lett. 121, 163401 (2018), <https://doi.org/10.1103/PhysRevLett.121.163401>; two fields: Karman et
//! al., PRX Quantum 6, 020358 (2025), <https://arxiv.org/abs/2501.08095>).
//!
//! The molecules are those of `molecule shielding` ([`MoleculeShieldingProblem`]), with the same
//! monomer, dipole–dipole and long-range terms. Each microwave field of the frequency `ω` adds the
//! energy `ω N` of its photons and its coupling to both molecules ([`MicrowaveField`]),
//! proportional to its Rabi frequency `Ω = μ F / √3`. All static and microwave fields refer to the
//! `z` axis.
//!
//! # Basis
//!
//! The basis states are `|ñ_a m_a⟩|ñ_b m_b⟩|l m_l⟩ Π_i |N_i⟩`, symmetrised under the exchange of
//! the molecules and blocked by `l`. The molecules are in the states dressed by the static field,
//! which are the free `|n m_n⟩` without it. `N_i` is the number of photons of the field `i`
//! relative to that in the undisturbed field. The states kept have
//!
//! - `−photons_max ≤ Σ_i N_i ≤ 0`, of which `Σ_i N_i = −(n_a + n_b)` are near-resonant;
//! - `−photons_max − photon_exchange ≤ N_i ≤ photon_exchange` for every field. States that differ
//!   by the exchange of photons between two fields are only the difference of the frequencies
//!   apart. With one field the sum is its `N`, so `photon_exchange` has no effect.
//!
//! In units of `B`, without the static field and the detunings, the energy of a state relative to
//! that of two molecules with `n = 0` and no photons absorbed is
//! `ñ_a (ñ_a + 1) + ñ_b (ñ_b + 1) + 2 Σ_i N_i`. It is 0 for the near-resonant states. The others
//! matter little if they are far away, and `kept_energies` restricts the basis to the given values.
//! With `n_max = 1`, `[0, 4]` are the states of arXiv:2501.08095. The ones at ±2 are not coupled to
//! them without a static field, which conserves the parity of `n_a + n_b + Σ_i N_i`. Those at −4
//! are open channels with a large kinetic energy, which needs short steps of the propagation.
//!
//! The fields conserve `ℳ = m_a + m_b + m_l + Σ_i q_i N_i`, with the change `q_i` of the projection
//! on absorption of a photon of the field. It is the total projection (`projection`) of the basis
//! recipe. An elliptical field, `σ±` with some `σ∓`, changes `ℳ` by 2 and conserves only its
//! parity, so it needs all projections of one parity (`projection_parity`).
//!
//! # Channels
//!
//! The channels have no names, except for the state that the fields shield: both molecules in the
//! upper of their dressed states, whatever the sign of the detunings, and no photons exchanged
//! between the fields. It is the prepared state `shielded`, with `l` and `m_l`, e.g. for the
//! entrance channel `{ "type": "prepared", "name": "shielded", "l": 0 }`. It is the product of the
//! upper states of each molecule, which are found in the near-resonant states alone, so it slightly
//! differs from the channel, by off-resonant states.
//!
//! Molecules with nonzero spins `s`, `i_a` or `i_b` have this state for every state of the spins.
//! It is then not given, and the entrance channel has to be given by its index, which depends on
//! the basis.
//!
//! [`MoleculeShieldingProblem`]: crate::MoleculeShieldingProblem

mod shielded;

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{
    Context,
    Result,
    ensure,
};
use coupled_chan_rs::atomic_systems::Parity;
use coupled_chan_rs::atomic_systems::microwave::{
    MicrowaveField,
    Polarization,
};
use coupled_chan_rs::atomic_systems::orbital::OrbitalRecipe;
use coupled_chan_rs::atomic_systems::rotor::RotorRecipe;
use coupled_chan_rs::atomic_systems::rotor_rotor::{
    DressedRotorRotor,
    RotorRotor,
    RotorRotorRecipe,
};
use coupled_chan_rs::atomic_systems::selection::StateSelection;
use coupled_chan_rs::cc_calculations::GridValue;
use coupled_chan_rs::cc_system::{
    AsymptoticTerm,
    Input,
    ScalarSource,
    au,
};
use coupled_chan_rs::hilbert_space::factor_space::{
    FactorSpace,
    ProductState,
};
use coupled_chan_rs::prelude::*;
use coupled_chan_rs::spin_algebra::half_integer::HalfI32;
use coupled_chan_rs::unit_systems::atomic_units;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::Number;
use shielded::{
    UpperState,
    near_resonant_states,
};

use crate::{
    long_range_term,
    monomer_hamiltonian,
    pair_terms,
};

/// Detunings that differ by less than this, relative to the larger one, are equal.
const DETUNING_TOLERANCE: f64 = 1e-12;

/// Largest angle of ellipticity in degrees, of linear polarization.
const MAX_ELLIPTICITY: f64 = 45.0;

/// The polarization of a microwave field relative to the `z` axis, for an elliptical field its
/// larger circular component.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FieldPolarization {
    /// circular, absorption of a photon raises the projection by 1
    SigmaPlus,
    /// circular, absorption of a photon lowers the projection by 1
    SigmaMinus,
    /// linear along the z axis
    Pi,
}

impl FieldPolarization {
    /// Returns the name of the polarization in the input.
    fn name(self) -> &'static str {
        match self {
            Self::SigmaPlus => "sigma_plus",
            Self::SigmaMinus => "sigma_minus",
            Self::Pi => "pi",
        }
    }

    /// Returns the change of the projection of a molecule on absorption of a photon.
    fn projection(self) -> i32 {
        match self {
            Self::SigmaPlus => 1,
            Self::SigmaMinus => -1,
            Self::Pi => 0,
        }
    }

    /// Returns the polarization with the angle of ellipticity `ellipticity` in degrees, which has
    /// no meaning for `π`.
    fn polarization(self, ellipticity: f64) -> Polarization {
        let (sin, cos) = ellipticity.to_radians().sin_cos();

        match self {
            Self::SigmaPlus => Polarization::new([-sin, 0.0, cos]),
            Self::SigmaMinus => Polarization::new([cos, 0.0, -sin]),
            Self::Pi => Polarization::PI,
        }
    }
}

/// A microwave field near the transition `n = 0 → 1`.
#[derive(Clone, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Microwave {
    /// Rabi frequency `Ω = μ F / √3` of the field of amplitude `F`; states dressed on resonance are
    /// split by it
    pub rabi_frequency: Scalar<Energy>,
    /// detuning of the field from the transition in the static field, positive above it (blue)
    pub detuning: Scalar<Energy>,
    /// angle `ξ` in degrees of the elliptical polarization `σ± cos ξ − σ∓ sin ξ` of a circular
    /// field, from 0 (circular) to ±45 (linear along x or y)
    #[serde(default)]
    pub ellipticity: f64,
}

/// The microwave fields by their polarizations.
pub type Microwaves = BTreeMap<FieldPolarization, Microwave>;

/// A new value of a parameter of one of the microwave fields.
#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FieldChange<V> {
    /// polarization of the field
    pub field: FieldPolarization,
    /// value of the parameter
    pub value: V,
}

/// The number is that of the value; setting it keeps the field.
impl<V: GridValue> GridValue for FieldChange<V> {
    fn quantity() -> Option<String> {
        V::quantity()
    }

    /// The polarization of the field.
    fn part(&self) -> Option<String> {
        Some(self.field.name().into())
    }

    fn to_number(&self) -> Result<Number> {
        self.value.to_number()
    }

    fn set_number(&mut self, number: Number) -> Result<()> {
        self.value.set_number(number)
    }
}

/// The basis recipe: the molecule, its rotational states, the photons, the partial waves and the
/// selected states.
#[derive(Clone, Debug, Deserialize, Parameters, Scan, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct MicrowaveShieldingBasis {
    /// the molecule, the same for both of the pair
    #[serde(flatten)]
    pub rotor: RotorRecipe,
    /// largest rotational quantum number `n` of the field-free states
    #[parameter(scan)]
    pub n_max: u32,
    /// largest `ñ` of the states of each molecule dressed by the static field, all `ñ ≤ n_max` if
    /// absent
    #[serde(default)]
    pub n_tilde_max: Option<u32>,
    /// largest number of photons absorbed by the pair from all fields together
    #[parameter(scan)]
    pub photons_max: u32,
    /// number of photons that can in addition be exchanged between the fields, no effect with one
    /// field
    #[parameter(scan)]
    #[serde(default)]
    pub photon_exchange: u32,
    /// energies of the kept states in units of `B`, without the static field and the detunings,
    /// relative to the near-resonant states, which are at 0; all states if absent
    #[serde(default)]
    pub kept_energies: Option<Vec<i32>>,
    /// partial waves of the relative motion
    #[parameter(scan)]
    pub l: OrbitalRecipe,
    /// the total projection includes that of the photons
    #[serde(flatten)]
    pub selection: StateSelection,
    /// parity of the total projection of the selected states, e.g. in elliptical fields, which
    /// conserve only it
    #[serde(default = "all_parities")]
    pub projection_parity: Parity,
}

fn all_parities() -> Parity {
    Parity::All
}

/// The parameters of the Hamiltonian.
#[derive(Clone, Debug, Deserialize, Parameters, Scan, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct MicrowaveShieldingParams {
    /// microwave fields by their polarizations, of different frequencies
    #[schemars(extend("propertyNames" = { "enum": ["sigma_plus", "sigma_minus", "pi"] }))]
    pub microwaves: Microwaves,
    /// static electric field
    #[parameter(scan(levels, bound_search))]
    #[serde(default)]
    pub electric_field: Scalar<ElectricField>,
    /// reduced mass of the molecules
    #[parameter(scan(bound_search))]
    pub red_mass: Scalar<Mass>,

    /// rotational constant `B` of the molecule
    pub rot_const: Scalar<Energy>,
    /// dipole moment `μ` of the molecule along its axis
    pub dipole: Scalar<ElectricDipole>,

    /// isotropic long-range interaction added to the dipole–dipole one, usually the dispersion
    /// `−C₆ / r⁶`
    #[serde(default)]
    pub long_range: Option<Interactions>,
}

type MicrowaveShieldingInputs = ProblemInputs<MicrowaveShieldingProblem>;

/// Two identical polar molecules in microwave fields and a static electric field.
///
/// Basis modifiers `l`, `n_max`, `photons_max` and `photon_exchange`; parameter modifiers
/// `electric_field` and `red_mass`, both of which bound-state searches may vary, and
/// `rabi_frequency`, `detuning` and `ellipticity` of one of the fields ([`FieldChange`]), which
/// panic if the input has no such field; levels over all of them except `red_mass`.
pub struct MicrowaveShieldingProblem;

/// Returns the recipe of a modifier that sets the parameter of a field given by `parameter`.
///
/// The modifier panics if the input does not have the field.
fn field_change<V, C: 'static>(parameter: fn(&mut Microwave) -> &mut V) -> ModifierRecipe<MicrowaveShieldingInputs, C>
where
    V: GridValue + DeserializeOwned + schemars::JsonSchema + Clone + Send + Sync + 'static,
{
    let select = |i: &MicrowaveShieldingInputs| -> Input<Microwaves> { i.params.microwaves };

    ModifierRecipe::update_input(select, move |microwaves: &mut Microwaves, change: &FieldChange<V>| {
        let field = (microwaves.get_mut(&change.field))
            .unwrap_or_else(|| panic!("no microwave field {} to scan", change.field.name()));

        *parameter(field) = change.value.clone();
    })
}

/// Returns the modifiers of the parameters of single fields.
fn field_mods<C: 'static>() -> ModifierRegistry<MicrowaveShieldingInputs, C> {
    ModifierRegistry::new()
        .with("rabi_frequency", field_change(|field| &mut field.rabi_frequency))
        .with("detuning", field_change(|field| &mut field.detuning))
        .with("ellipticity", field_change(|field| &mut field.ellipticity))
}

/// Returns whether the total projection `projection` has the parity. A half-integer one has neither
/// of them, but that of two identical molecules is an integer.
fn has_parity(projection: HalfI32, parity: Parity) -> bool {
    match parity {
        Parity::All => true,
        Parity::Even => projection.double_value().rem_euclid(4) == 0,
        Parity::Odd => projection.double_value().rem_euclid(4) == 2,
    }
}

/// The recipe of [`DressedPair`].
#[derive(PartialEq)]
struct DressedPairRecipe {
    pair: RotorRotorRecipe,
    fields: Vec<FieldPolarization>,
    photons_max: u32,
    photon_exchange: u32,
}

/// Two rotors with the photons of the microwave fields.
struct DressedPair {
    pair: RotorRotor,
    fields: Vec<(FieldPolarization, MicrowaveField)>,
    photons_max: i32,
}

impl DressedPair {
    /// Pushes the factors of the pair, then those of the photons of every field.
    fn push(space: &mut FactorSpace, recipe: &DressedPairRecipe) -> Self {
        let pair = RotorRotor::push(space, &recipe.pair);
        let (photons_max, exchange) = (recipe.photons_max as i32, recipe.photon_exchange as i32);
        let fields = (recipe.fields.iter())
            .map(|&field| (field, MicrowaveField::push(space, -photons_max - exchange..=exchange)))
            .collect();

        Self {
            pair,
            fields,
            photons_max,
        }
    }

    /// Returns the number of photons `N_i` of every field in the product state `labels`.
    fn photon_numbers(&self, labels: ProductState) -> Vec<i32> {
        self.fields.iter().map(|(_, field)| labels[field.photon_number]).collect()
    }

    /// Returns the total number of photons `Σ_i N_i` in the product state `labels`.
    fn photons(&self, labels: ProductState) -> i32 {
        self.fields.iter().map(|(_, field)| labels[field.photon_number]).sum()
    }

    /// Returns whether the total number of photons in the product state `labels` is kept.
    fn allows_photons(&self, labels: ProductState) -> bool {
        (-self.photons_max..=0).contains(&self.photons(labels))
    }

    /// Returns the energy of the product state `labels` of the pair `dressed` in units of `B`,
    /// without the static field and the detunings, relative to the near-resonant states.
    fn field_free_energy(&self, dressed: &DressedRotorRotor, labels: ProductState) -> i32 {
        let rotation = |n_tilde: u32| (n_tilde * (n_tilde + 1)) as i32;

        rotation(labels[dressed.n_a].n_tilde) + rotation(labels[dressed.n_b].n_tilde) + 2 * self.photons(labels)
    }

    /// Returns the projection `Σ_i q_i N_i` of the photons in the product state `labels`.
    fn photon_projection(&self, labels: ProductState) -> i32 {
        (self.fields.iter())
            .map(|(polarization, field)| polarization.projection() * labels[field.photon_number])
            .sum()
    }
}

/// Checks the angle of ellipticity `ellipticity` of `field`, with the states selected by
/// `selection`.
fn validate_ellipticity(field: FieldPolarization, ellipticity: f64, selection: &StateSelection) -> Result<()> {
    if ellipticity == 0.0 {
        return Ok(());
    }

    ensure!(
        ellipticity.abs() <= MAX_ELLIPTICITY,
        "{ellipticity} is outside -{MAX_ELLIPTICITY}..={MAX_ELLIPTICITY} degrees"
    );
    ensure!(field != FieldPolarization::Pi, "only a circular field can be elliptical");
    ensure!(
        selection.projection.is_none(),
        "an elliptical field does not conserve the total projection, give projection_parity instead of projection"
    );

    Ok(())
}

impl Problem for MicrowaveShieldingProblem {
    type BasisRecipe = MicrowaveShieldingBasis;
    type Params = MicrowaveShieldingParams;

    const NAME: &str = "microwave shielding";

    const DESCRIPTION: &str = "Two identical polar molecules in microwave fields and a static electric field";

    fn validate(basis_recipe: &Self::BasisRecipe, params: &Self::Params) -> Result<()> {
        let n_max = basis_recipe.n_tilde_max.unwrap_or(u32::MAX).min(basis_recipe.n_max);
        ensure!(
            n_max >= 1,
            "the fields drive the transition n = 0 -> 1, which needs n_max >= 1"
        );
        if let Some(energies) = &basis_recipe.kept_energies {
            ensure!(
                energies.contains(&0),
                "kept_energies: {energies:?} does not contain 0, the near-resonant states"
            );
        }
        ensure!(!params.microwaves.is_empty(), "microwaves: no field is given");

        let converter = atomic_units::units_converter();
        let is_static = converter.try_scalar_value(&params.electric_field).context("electric_field")? != 0.0;
        let mut detunings: Vec<(FieldPolarization, f64)> = vec![];
        for (&field, microwave) in &params.microwaves {
            let detuning = (converter.try_scalar_value(&microwave.detuning))
                .with_context(|| format!("detuning of the field {}", field.name()))?;
            (converter.try_scalar_value(&microwave.rabi_frequency))
                .with_context(|| format!("rabi_frequency of the field {}", field.name()))?;
            validate_ellipticity(field, microwave.ellipticity, &basis_recipe.selection)
                .with_context(|| format!("ellipticity of the field {}", field.name()))?;

            for &(other, other_detuning) in &detunings {
                // a static field shifts the states m = 0 and |m| = 1 of n = 1 differently
                let is_same_transition = !is_static || field.projection().abs() == other.projection().abs();
                let tolerance = DETUNING_TOLERANCE * detuning.abs().max(other_detuning.abs());
                ensure!(
                    !is_same_transition || (detuning - other_detuning).abs() > tolerance,
                    "the fields {} and {} have equal frequencies, so they are one field of another polarization",
                    other.name(),
                    field.name()
                );
            }
            detunings.push((field, detuning));
        }

        Ok(())
    }

    fn build(mut graph: GraphBuilder, inputs: MicrowaveShieldingInputs) -> System<MicrowaveShieldingInputs> {
        let Inputs {
            basis:
                MicrowaveShieldingBasisInputs {
                    rotor,
                    n_max,
                    n_tilde_max,
                    photons_max,
                    photon_exchange,
                    kept_energies,
                    l,
                    selection,
                    projection_parity,
                },
            params:
                MicrowaveShieldingParamsInputs {
                    microwaves,
                    electric_field,
                    red_mass,
                    rot_const,
                    dipole,
                    long_range,
                },
        } = inputs;

        // the structure does not depend on the strengths and detunings of the fields
        let fields = derived!(graph, |microwaves| microwaves.keys().copied().collect::<Vec<_>>());
        let recipe = derived!(graph, |rotor, n_max, l, fields, photons_max, photon_exchange| {
            DressedPairRecipe {
                pair: RotorRotorRecipe {
                    rotor_a: (*rotor).clone(),
                    rotor_b: (*rotor).clone(),
                    n_max: *n_max,
                    l: *l,
                },
                fields: (*fields).clone(),
                photons_max: *photons_max,
                photon_exchange: *photon_exchange,
            }
        });
        let structure = structure_node(&mut graph, recipe, DressedPair::push);

        let rot_energy_factor = rot_const.au_node(&mut graph);
        let stark_factor = (electric_field, dipole).au_node(&mut graph);
        let dressed = derived!(graph, no_eq, |structure,
                                              rot_energy_factor,
                                              stark_factor,
                                              n_max,
                                              n_tilde_max| {
            let (space, DressedPair { pair, .. }) = &*structure;
            let hamiltonian = monomer_hamiltonian(&pair.rotor_a.rot, *rot_energy_factor, *stark_factor);

            // the molecules are identical, so rotor `b` is dressed alike
            pair.dressed(space, &hamiltonian, None, n_tilde_max.unwrap_or(*n_max))
        });
        let basis = derived!(graph, no_eq, |structure,
                                            dressed,
                                            kept_energies,
                                            selection,
                                            projection_parity| {
            let (_, pair) = &*structure;
            let selected = dressed.space().select(
                |x| {
                    let projection = dressed.projection(x) + pair.photon_projection(x).into();

                    let energy = pair.field_free_energy(&dressed, x);

                    pair.allows_photons(x)
                        && (*kept_energies).as_ref().is_none_or(|energies| energies.contains(&energy))
                        && selection.allows(projection, dressed.l(x))
                        && has_parity(projection, *projection_parity)
                },
                |x| dressed.l(x),
            );

            dressed.symmetrised(&selected)
        });

        // energies of the transitions from |0̃ 0⟩ to |1̃ m⟩ with m = 0 and |m| = 1
        let transitions = derived!(graph, |structure, rot_energy_factor, stark_factor| {
            let (space, DressedPair { pair, .. }) = &*structure;
            let rotation = pair.rotor_a.rot;
            let hamiltonian = monomer_hamiltonian(&rotation, *rot_energy_factor, *stark_factor);
            let states = rotation.dressed_energies(space, &hamiltonian);
            let energy = |n_tilde: u32, m: i32| {
                let state = states.iter().find(|(x, _)| x.n_tilde == n_tilde && x.m == m);

                state.expect("n_max >= 1 is validated").1
            };

            [0, 1].map(|m| energy(1, m) - energy(0, 0))
        });

        let mut builder = HamiltonianBuilder::new(graph, inputs, structure, basis, red_mass);
        pair_terms(&mut builder, |pair| &pair.pair, rot_energy_factor, stark_factor, dipole);
        long_range_term(&mut builder, long_range);

        // the matrices of a field depend on its ellipticity, but not on its strength and detuning
        let system = builder.system();
        let channels = system.channels();
        let polarizations = derived!(system.graph(), |microwaves| {
            (microwaves.iter())
                .map(|(field, microwave)| field.polarization(microwave.ellipticity))
                .collect::<Vec<_>>()
        });
        let field_blocks = derived!(system.graph(), no_eq, |structure, basis, channels, polarizations| {
            let (_, DressedPair { pair, fields, .. }) = &*structure;

            (fields.iter().zip(polarizations.iter()))
                .map(|((_, field), &polarization)| {
                    let coupling =
                        field.coupling(&pair.rotor_a.rot, polarization) + field.coupling(&pair.rotor_b.rot, polarization);

                    [field.photons(), coupling]
                        .map(|operator| Arc::new(channels.angular_blocks(operator.assemble_blocks(&basis))))
                })
                .collect::<Vec<_>>()
        });
        let frequencies = derived!(system.graph(), |microwaves, transitions| {
            (microwaves.iter())
                .map(|(polarization, microwave)| {
                    transitions[polarization.projection().unsigned_abs() as usize] + au(&microwave.detuning)
                })
                .collect::<Vec<_>>()
        });
        let field_terms = derived!(system.graph(), no_eq, |microwaves, field_blocks, frequencies| {
            (microwaves.iter().zip(field_blocks.iter()).zip(frequencies.iter()))
                .flat_map(|(((polarization, microwave), [photons, coupling]), &frequency)| {
                    [
                        AsymptoticTerm {
                            name: format!("photons_{}", polarization.name()).into(),
                            factor: frequency,
                            blocks: Arc::clone(photons),
                        },
                        AsymptoticTerm {
                            name: format!("microwave_{}", polarization.name()).into(),
                            factor: au(&microwave.rabi_frequency),
                            blocks: Arc::clone(coupling),
                        },
                    ]
                })
                .collect::<Vec<_>>()
        });
        system.asymptotic_terms(field_terms);

        // one molecule in the fields, then the pair
        let near_resonant = derived!(system.graph(), no_eq, |structure, dressed, rotor| {
            let (_, pair) = &*structure;
            let has_spins = [rotor.s, rotor.i_a, rotor.i_b].iter().any(|spin| spin.double_value() != 0);

            (!has_spins).then(|| near_resonant_states(&dressed, pair))
        });
        let shielded = derived!(
            system.graph(),
            no_eq,
            |structure,
             dressed,
             basis,
             near_resonant,
             rot_energy_factor,
             stark_factor,
             microwaves,
             polarizations,
             frequencies| {
                let (_, dressed_pair) = &*structure;
                let rotation = &dressed_pair.pair.rotor_a.rot;
                let near_resonant = Option::as_ref(&near_resonant)?;

                let mut hamiltonian = monomer_hamiltonian(rotation, *rot_energy_factor, *stark_factor);
                let fields = dressed_pair.fields.iter().zip(microwaves.values());
                for (((_, field), microwave), (&polarization, &frequency)) in
                    fields.zip(polarizations.iter().zip(frequencies.iter()))
                {
                    hamiltonian += field.photons() * frequency;
                    hamiltonian += field.coupling(rotation, polarization) * au(&microwave.rabi_frequency);
                }
                let upper = UpperState::new(&dressed, dressed_pair, near_resonant, &hamiltonian);

                Some(upper.shielded_pairs(&dressed, dressed_pair, &basis))
            }
        );
        system.prepared_states(shielded);

        builder.build()
    }

    fn params_mods<C: 'static>() -> ModifierRegistry<MicrowaveShieldingInputs, C> {
        MicrowaveShieldingParams::scan_mods(ScanKind::Grid, |i: &MicrowaveShieldingInputs| i.params).extend(field_mods())
    }

    fn levels_mods<C: 'static>() -> ModifierRegistry<MicrowaveShieldingInputs, C> {
        MicrowaveShieldingParams::scan_mods(ScanKind::Levels, |i: &MicrowaveShieldingInputs| i.params).extend(field_mods())
    }
}

#[cfg(test)]
mod tests {
    use cc_math_utils::assert_approx_eq;
    use coupled_chan_rs::cc_calculations::modifier::ModifierLookup;
    use coupled_chan_rs::coupled_chan::Interaction;
    use coupled_chan_rs::coupled_chan::multi_channel::Matrix;
    use coupled_chan_rs::hilbert_space::faer::Side;
    use serde_json::{
        Value,
        json,
    };

    use super::*;
    use crate::{
        MoleculeShieldingBasis,
        MoleculeShieldingParams,
        MoleculeShieldingProblem,
    };

    type Shielding = System<MicrowaveShieldingInputs>;

    const MHZ: f64 = 1.5198298460570e-10;

    /// Spin-free bosonic molecules with `n ≤ 1`, up to 2 absorbed photons, even `l ≤ l_max`, the
    /// total projection 0.
    fn basis(l_max: u32, photon_exchange: u32) -> Value {
        json!({
            "name": "M", "s": 0, "i_a": 0, "i_b": 0,
            "n_max": 1, "photons_max": 2, "photon_exchange": photon_exchange,
            "l": { "l_max_projections": l_max }, "l_parity": "even", "projection": 0
        })
    }

    fn microwave(rabi_frequency: f64, detuning: f64) -> Value {
        json!({ "rabi_frequency": [rabi_frequency, "MHz"], "detuning": [detuning, "MHz"] })
    }

    fn caf(microwaves: Value) -> Value {
        json!({
            "microwaves": microwaves,
            "red_mass": [29.480497, "u"], "rot_const": [10.267, "GHz"], "dipole": [3.07, "D"]
        })
    }

    /// NaCs in the fields `σ+` and `π` with the Rabi frequencies 10 MHz, the latter detuned by 10
    /// MHz.
    fn nacs(detuning_sigma: f64) -> Value {
        json!({
            "microwaves": { "sigma_plus": microwave(10.0, detuning_sigma), "pi": microwave(10.0, 10.0) },
            "red_mass": [77.9, "u"], "rot_const": [1.74, "GHz"], "dipole": [4.6, "D"]
        })
    }

    fn inputs(basis: Value, params: Value) -> (MicrowaveShieldingBasis, MicrowaveShieldingParams) {
        (
            serde_json::from_value(basis).unwrap(),
            serde_json::from_value(params).unwrap(),
        )
    }

    fn system(basis: Value, params: Value) -> Shielding {
        let (basis, params) = inputs(basis, params);
        MicrowaveShieldingProblem::validate(&basis, &params).unwrap();

        MicrowaveShieldingProblem::system(basis, params)
    }

    /// The threshold in MHz of the channel `index`.
    fn threshold(system: &mut Shielding, index: usize) -> f64 {
        system.asymptotic_states().eigenstates.levels.asymptote[index] / MHZ
    }

    /// The upper dressed state of a molecule in resonant fields: its energy `E` in MHz and the
    /// population `v²` of `|1 1⟩` and `|1 0⟩` for the fields `(Ω, Δ)` in `σ+` and `π`, by bisection
    /// of `E = Σ (Ω / 2)² / (E + Δ)`.
    fn upper_state(fields: [(f64, f64); 2]) -> (f64, [f64; 2]) {
        let (mut low, mut high) = (0.0, 1e3);
        for _ in 0..200 {
            let e = (low + high) / 2.0;
            let sum: f64 = fields.iter().map(|(rabi, detuning)| rabi * rabi / 4.0 / (e + detuning)).sum();
            if sum > e { low = e } else { high = e }
        }
        let ratios = fields.map(|(rabi, detuning)| (rabi / 2.0 / (low + detuning)).powi(2));
        let norm = 1.0 + ratios[0] + ratios[1];

        (low, ratios.map(|x| x / norm))
    }

    /// Numbers of channels counted by an independent program.
    #[test]
    fn test_channels() {
        let sigma = || caf(json!({ "sigma_plus": microwave(10.0, 0.0) }));
        for (params, photon_exchange, l_max, expected) in [
            (sigma(), 0, 0, 7),
            (sigma(), 0, 6, 93),
            // no effect for one field
            (sigma(), 2, 6, 93),
            (nacs(6.0), 0, 0, 17),
            (nacs(6.0), 1, 0, 26),
            (nacs(6.0), 2, 0, 30),
            (nacs(6.0), 1, 6, 366),
        ] {
            let size = system(basis(l_max, photon_exchange), params).channels().size();
            assert_eq!(size, expected, "photon_exchange = {photon_exchange}, l_max = {l_max}");
        }

        let mut system = system(basis(0, 0), nacs(6.0));
        let names: Vec<_> = system.asymptotic_terms().iter().map(|term| term.name.clone()).collect();
        assert_eq!(
            names.join(" "),
            "rotor_energy stark photons_sigma_plus microwave_sigma_plus photons_pi microwave_pi"
        );
    }

    fn with_energies(mut basis: Value, kept_energies: &[i32]) -> Value {
        basis["kept_energies"] = json!(kept_energies);

        basis
    }

    /// Numbers of channels counted by an independent program.
    #[test]
    fn test_kept_energies_channels() {
        let sigma = || caf(json!({ "sigma_plus": microwave(10.0, 0.0) }));
        for (params, photon_exchange, expected) in [(sigma(), 0, 51), (nacs(6.0), 1, 190), (nacs(6.0), 2, 273)] {
            let recipe = with_energies(basis(6, photon_exchange), &[0, 4]);
            let size = system(recipe, params).channels().size();
            assert_eq!(size, expected, "photon_exchange = {photon_exchange}");
        }
        let recipe = with_energies(all_projections(6, 0, "even"), &[0, 4]);
        assert_eq!(system(recipe, elliptical("sigma_plus", 3.0)).channels().size(), 236);
    }

    /// Without a static field the parity of `n_a + n_b + Σ_i N_i` is conserved, so the states at 0,
    /// ±4 and those at ±2 are not coupled: together they have the energies of the whole basis.
    #[test]
    fn test_kept_energies_parity() {
        let recipe = || basis(2, 1);
        let distance = 1000.0;
        let expected = energies(&mut system(recipe(), nacs(6.0)), distance);

        let mut actual = energies(&mut system(with_energies(recipe(), &[-4, 0, 4]), nacs(6.0)), distance);
        // the states at ±2 alone are not a valid input, as they do not contain the entrance channel
        let (odd, params) = inputs(with_energies(recipe(), &[-2, 2]), nacs(6.0));
        actual.extend(energies(&mut MicrowaveShieldingProblem::system(odd, params), distance));
        actual.sort_by(f64::total_cmp);

        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-8 * MHZ, "{actual} {expected}");
        }
    }

    #[test]
    fn test_kept_energies_without_entrance() {
        let (recipe, params) = inputs(with_energies(basis(0, 0), &[4]), nacs(6.0));
        let error = MicrowaveShieldingProblem::validate(&recipe, &params).unwrap_err();

        assert!(error.to_string().contains("does not contain 0"), "{error}");
    }

    /// The threshold of two molecules in the upper dressed state, from a calculation with an
    /// independent program (5 decimal places). It is near `−Δ + √(Ω² + Δ²)`, the value in the
    /// rotating-wave approximation, and keeps its index.
    #[test]
    fn test_one_field_threshold() {
        for (rabi, detuning, expected) in [
            (10.0, 0.0, 9.99970),
            (10.0, 1.0, 9.04957),
            (10.0, 10.0, 4.14198),
            (100.0, 0.0, 99.96949),
            (100.0, -50.0, 161.77896),
        ] {
            // the mirror image of σ+ has the same thresholds
            for field in ["sigma_plus", "sigma_minus"] {
                let params = caf(json!({ field: microwave(rabi, detuning) }));
                let actual = threshold(&mut system(basis(0, 0), params), 2);

                assert!((actual - expected).abs() < 1e-5, "{field}, {rabi}, {detuning}: {actual}");
                let rotating_wave = -detuning + f64::hypot(rabi, detuning);
                assert_approx_eq!(actual, rotating_wave, 4e-4, "{field}, {rabi}, {detuning}");
            }
        }
    }

    /// The first-order dipole–dipole interaction of two molecules in the upper dressed state
    /// couples `l = 0` to `l = 2` by `(4 / 3) ⟨2 0|C^(2)_0|0 0⟩ u² (v_π² − v_σ² / 2)` with `⟨2
    /// 0|C^(2)_0|0 0⟩ = 1 / √5`, the populations `v²` of the states excited by each field and `u²`
    /// of the ground state. It vanishes at `v_σ² = 2 v_π²`.
    #[test]
    fn test_two_fields() {
        let mut couplings = vec![];
        for detuning in [2.0, 5.0, 5.5, 6.0, 8.0, 12.0] {
            let (energy, [v_sigma, v_pi]) = upper_state([(10.0, detuning), (10.0, 10.0)]);
            let mut system = system(basis(2, 1), nacs(detuning));
            let states = system.asymptotic_states();
            let levels = &states.eigenstates.levels;

            // the upper state in l = 0, and the state of l = 2 with the same threshold
            let s_wave = 13;
            let threshold = levels.asymptote[s_wave];
            assert_approx_eq!(threshold / MHZ, 2.0 * energy, 5e-4, "detuning = {detuning}");
            let d_wave: Vec<usize> = (0..levels.l.len())
                .filter(|&i| levels.l[i] == 2 && (levels.asymptote[i] - threshold).abs() < 1e-9 * MHZ)
                .collect();
            assert_eq!(d_wave.len(), 1);

            let transformation = &states.eigenstates.transformation;
            let masking: Arc<Matrix> = Arc::clone(&system.radial_terms()[0].masking);
            let dipole_dipole = transformation.transpose() * &*masking * transformation;
            let coupling = dipole_dipole[(s_wave, d_wave[0])].abs();

            let expected = 4.0 / 3.0 / f64::sqrt(5.0) * (1.0 - v_sigma - v_pi) * (v_pi - v_sigma / 2.0);
            // off-resonant states are admixed with amplitudes of Ω / 4B = 1.4e-3, which changes the
            // coupling, of at most 0.07, by less than 1e-4
            assert!((coupling - expected.abs()).abs() < 1e-4, "{detuning}: {coupling} {expected}");
            couplings.push(expected);
        }

        // cancelled between 5.5 and 6 MHz
        assert!(couplings[2] * couplings[3] < 0.0);
    }

    /// The index and the weight of the state `shielded` with its `l` and `m_l`.
    fn shielded(system: &mut Shielding) -> Vec<([i32; 2], usize, f64)> {
        let states = system.asymptotic_states();
        let prepared = states.prepared.as_ref().unwrap();

        (prepared.channels.iter())
            .map(|channel| {
                let relative = [0, 1].map(|i| channel.relative[i].double_value() / 2);
                let index = channel.index.expect("the state is clear");
                assert_eq!(states.exchange_factor(index), Some(2));

                (relative, index, channel.weight)
            })
            .collect()
    }

    /// The state `shielded` with `l = 0` has the indices found by its threshold `2 E_+` in an
    /// independent program, and the same threshold in the higher `l`, where `m_l = 0`.
    #[test]
    fn test_shielded_state() {
        let sigma = |detuning| caf(json!({ "sigma_plus": microwave(10.0, detuning) }));
        let kept = |photon_exchange| with_energies(basis(4, photon_exchange), &[0, 4]);
        for (recipe, params, expected) in [
            (basis(4, 0), sigma(1.0), 2),
            (basis(4, 0), sigma(-5.0), 2),
            (basis(4, 0), nacs(6.0), 10),
            (basis(4, 1), nacs(6.0), 13),
            (basis(4, 2), nacs(6.0), 14),
            (kept(0), nacs(6.0), 6),
            (kept(1), nacs(6.0), 8),
            (kept(2), nacs(6.0), 9),
            (kept(3), nacs(9.75), 9),
        ] {
            let mut system = system(recipe, params);
            let found = shielded(&mut system);
            let states = system.asymptotic_states();

            assert_eq!(found[0].1, expected, "{found:?}");
            assert_eq!(found.iter().map(|x| x.0).collect::<Vec<_>>(), [[0, 0], [2, 0], [4, 0]]);
            for (relative, index, weight) in found {
                assert!(weight > 0.999, "{relative:?}: {weight}");
                assert_eq!(states.eigenstates.levels.l[index], relative[0] as u32);
                assert_eq!(states.eigenstates.states[index], states.eigenstates.states[expected]);
            }
        }
    }

    /// The threshold of the state `shielded` in one field is `−Δ + √(Ω² + Δ²)`, the value of the
    /// rotating-wave approximation, which no other channel of `l = 0` has.
    #[test]
    fn test_shielded_state_threshold() {
        for field in ["sigma_plus", "sigma_minus", "pi"] {
            for detuning in [-20.0, -1.0, 0.0, 1.0, 20.0] {
                let mut system = system(basis(0, 0), caf(json!({ field: microwave(10.0, detuning) })));
                let (_, index, weight) = shielded(&mut system)[0];
                let expected = -detuning + f64::hypot(10.0, detuning);

                assert!(weight > 0.999, "{field}, {detuning}: {weight}");
                // the error is that of `test_one_field_threshold`
                assert_approx_eq!(threshold(&mut system, index), expected, 1e-3, "{field}, {detuning}");
                let near = (0..system.channels().size())
                    .filter(|&i| (threshold(&mut system, i) - expected).abs() < 0.1)
                    .count();
                assert_eq!(near, 1, "{field}, {detuning}");
            }
        }
    }

    /// In an elliptical field the channels of all `m_l` have equal thresholds. The state `shielded`
    /// is a channel for each of them, in which no other `m_l` is mixed.
    #[test]
    fn test_shielded_state_elliptical() {
        let mut system = system(all_projections(2, 0, "even"), elliptical("sigma_plus", 10.0));
        let found = shielded(&mut system);
        let states = system.asymptotic_states();

        // only even `m_l`, as the state conserves the parity of the other projections
        let relative: Vec<_> = found.iter().map(|x| x.0).collect();
        assert_eq!(relative, [[0, 0], [2, -2], [2, 0], [2, 2]]);
        let state = states.eigenstates.states[found[0].1];
        for (relative, index, weight) in found {
            assert!(weight > 0.999, "{relative:?}: {weight}");
            assert!(!states.mixed[index]);
            assert_eq!(states.eigenstates.states[index], state);
        }
    }

    /// A static field shifts `|1̃ 0⟩` and `|1̃ ±1⟩` differently, by much more than `Ω` and `Δ`. Both
    /// fields still shift the ground state up, by `Ω² / 4Δ` for each molecule if `Ω ≪ Δ`.
    #[test]
    fn test_shielded_state_static_field() {
        let mut recipe = basis(0, 0);
        recipe["n_max"] = json!(4);
        recipe["n_tilde_max"] = json!(1);

        for field in ["sigma_plus", "pi"] {
            let energy = |rabi: f64| {
                let mut params = caf(json!({ field: microwave(rabi, 10.0) }));
                params["electric_field"] = json!([3.0, "kV/cm"]);
                let mut system = system(recipe.clone(), params);
                let (_, index, weight) = shielded(&mut system)[0];
                assert!(weight > 0.999, "{field}: {weight}");

                threshold(&mut system, index)
            };
            // the static field changes the transition dipole moment, so `Ω` is only approximate
            let shift = energy(1.0) - energy(0.0);
            let expected = 2.0 / 40.0;
            assert!((shift / expected - 1.0).abs() < 0.1, "{field}: {shift} MHz");
        }
    }

    #[test]
    fn test_no_shielded_state_with_spins() {
        let mut recipe = basis(0, 0);
        recipe["i_a"] = json!(0.5);
        recipe["i_b"] = json!(0.5);

        assert!(system(recipe, nacs(6.0)).asymptotic_states().prepared.is_none());
    }

    /// Energies of `H` in ascending order at the distance `r`, without the centrifugal energy.
    fn energies<I: Send + Sync + 'static>(system: &mut System<I>, r: f64) -> Vec<f64> {
        let asymptotic = system.asymptotic();
        let mut hamiltonian = asymptotic.as_matrix();
        for term in system.radial_terms().iter() {
            hamiltonian += &*term.masking * term.curve.value(r);
        }

        hamiltonian.self_adjoint_eigenvalues(Side::Lower).unwrap()
    }

    /// Without the coupling to the fields, the energies for every number of photons are those of
    /// `molecule shielding` for the remaining projection, shifted by the energy of the photons.
    #[test]
    fn test_uncoupled_fields() {
        let common = json!({
            "electric_field": [10.0, "kV/cm"], "red_mass": [30.0, "u"],
            "rot_const": [10.0, "GHz"], "dipole": [3.0, "D"],
            "long_range": { "lennard_jones": { "d_e": [100.0, "cm_inv"], "r_e": [7.0, "bohr"] } }
        });
        let mut basis_recipe = basis(2, 0);
        basis_recipe["n_max"] = json!(4);
        basis_recipe["n_tilde_max"] = json!(1);
        let mut params = common.clone();
        params["microwaves"] = json!({ "sigma_plus": microwave(0.0, 30.0) });
        let mut shielding = system(basis_recipe, params);
        let frequency = shielding.asymptotic_terms()[2].factor;

        let mut expected = vec![];
        for photons in 0..=2 {
            let recipe = json!({
                "name": "M", "s": 0, "i_a": 0, "i_b": 0, "n_max": 4, "n_tilde_max_p": 1,
                "l": { "l_max_projections": 2 }, "l_parity": "even", "projection": photons
            });
            let recipe: MoleculeShieldingBasis = serde_json::from_value(recipe).unwrap();
            let params: MoleculeShieldingParams = serde_json::from_value(common.clone()).unwrap();
            let mut without_photons = MoleculeShieldingProblem::system(recipe, params);

            expected.extend(
                energies(&mut without_photons, 50.0)
                    .iter()
                    .map(|e| e - photons as f64 * frequency),
            );
        }
        expected.sort_by(f64::total_cmp);

        let actual = energies(&mut shielding, 50.0);
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-13 * frequency, "{actual} {expected}");
        }
    }

    /// `basis` with all projections of `parity` in place of the total projection 0.
    fn all_projections(l_max: u32, photon_exchange: u32, parity: &str) -> Value {
        let mut recipe = basis(l_max, photon_exchange);
        recipe["projection"] = Value::Null;
        recipe["projection_parity"] = json!(parity);

        recipe
    }

    fn elliptical(field: &str, ellipticity: f64) -> Value {
        let mut microwave = microwave(10.0, 3.0);
        microwave["ellipticity"] = json!(ellipticity);

        caf(json!({ field: microwave }))
    }

    /// Numbers of channels counted by an independent program.
    #[test]
    fn test_projection_parity() {
        for (params, photon_exchange, parity, expected) in [
            (elliptical("sigma_plus", 3.0), 0, "even", 92),
            (elliptical("sigma_plus", 3.0), 0, "all", 180),
            (nacs(6.0), 1, "even", 356),
        ] {
            let size = system(all_projections(2, photon_exchange, parity), params).channels().size();
            assert_eq!(size, expected, "photon_exchange = {photon_exchange}, {parity}");
        }
    }

    /// Linear polarizations along `x`, `y` and `z` differ by a rotation, which does not change the
    /// energies of all projections together. The ones in the `xy` plane are given from either
    /// circular component.
    #[test]
    fn test_linear_polarizations() {
        let distance = 1000.0;
        let parallel = elliptical("pi", 0.0);
        let expected = energies(&mut system(all_projections(2, 0, "all"), parallel), distance);

        for field in ["sigma_plus", "sigma_minus"] {
            for ellipticity in [-45.0, 45.0] {
                let mut system = system(all_projections(2, 0, "all"), elliptical(field, ellipticity));
                let actual = energies(&mut system, distance);

                assert_eq!(actual.len(), expected.len());
                let difference = (actual.iter().zip(&expected)).fold(0.0, |max: f64, (a, b)| max.max((a - b).abs()));
                assert!(difference < 1e-8 * MHZ, "{field}, {ellipticity}: {:e} MHz", difference / MHZ);
            }
        }

        // the circular polarization is not one of them
        let circular = energies(
            &mut system(all_projections(2, 0, "all"), elliptical("sigma_plus", 0.0)),
            distance,
        );
        let difference = (circular.iter().zip(&expected)).fold(0.0, |max: f64, (a, b)| max.max((a - b).abs()));
        assert!(difference > 0.1 * MHZ);
    }

    /// The modifiers of a field give the system with the changed input.
    #[test]
    fn test_modifiers() {
        let recipe = || all_projections(0, 1, "even");
        let mut system = system(recipe(), nacs(6.0));
        threshold(&mut system, 0);

        let mut expected = nacs(7.0);
        expected["microwaves"]["pi"]["rabi_frequency"] = json!([8.0, "MHz"]);
        expected["microwaves"]["sigma_plus"]["ellipticity"] = json!(3.0);
        let mods = MicrowaveShieldingProblem::params_mods::<()>();
        for (name, value) in [
            ("detuning", json!({ "field": "sigma_plus", "value": [7.0, "MHz"] })),
            ("rabi_frequency", json!({ "field": "pi", "value": [8.0, "MHz"] })),
            ("ellipticity", json!({ "field": "sigma_plus", "value": 3.0 })),
        ] {
            let change = mods.create(name, value.clone()).unwrap();
            assert_eq!(change.part().as_deref(), value["field"].as_str());
            change.apply(&mut system.inputs_mut(), &mut ());
        }

        let (recipe, params) = inputs(recipe(), expected);
        let mut expected = MicrowaveShieldingProblem::system(recipe, params);
        assert_eq!(energies(&mut system, 1000.0), energies(&mut expected, 1000.0));
    }

    #[test]
    #[should_panic(expected = "no microwave field pi to scan")]
    fn test_modifier_of_missing_field() {
        let mut system = system(basis(0, 0), elliptical("sigma_plus", 0.0));
        let change = json!({ "field": "pi", "value": [7.0, "MHz"] });
        let change = MicrowaveShieldingProblem::params_mods::<()>()
            .create("detuning", change)
            .unwrap();
        change.apply(&mut system.inputs_mut(), &mut ());
    }

    #[test]
    fn test_validate() {
        let error = |basis: Value, params: Value| {
            let (basis, params) = inputs(basis, params);

            MicrowaveShieldingProblem::validate(&basis, &params).map_err(|error| format!("{error:#}"))
        };
        let equal = json!({ "sigma_plus": microwave(10.0, 6.0), "pi": microwave(5.0, 6.0) });

        let mut ground = basis(0, 0);
        ground["n_max"] = json!(0);
        assert!(error(ground, nacs(6.0)).unwrap_err().contains("n_max >= 1"));
        assert!(error(basis(0, 0), caf(json!({}))).unwrap_err().contains("no field"));
        let message = error(basis(0, 0), caf(equal.clone())).unwrap_err();
        assert!(message.contains("sigma_plus and pi have equal frequencies"), "{message}");
        let unit = json!({ "pi": { "rabi_frequency": [1, "MHz"], "detuning": [1, "parsec"] } });
        assert!(
            error(basis(0, 0), caf(unit))
                .unwrap_err()
                .contains("detuning of the field pi")
        );

        let even = || all_projections(0, 0, "even");
        assert!(error(even(), elliptical("sigma_plus", 3.0)).is_ok());
        for (recipe, field, ellipticity, expected) in [
            (basis(0, 0), "sigma_plus", 3.0, "does not conserve the total projection"),
            (even(), "sigma_minus", 46.0, "outside -45..=45 degrees"),
            (even(), "pi", 3.0, "only a circular field"),
        ] {
            let message = error(recipe, elliptical(field, ellipticity)).unwrap_err();
            assert!(message.contains(expected), "{message}");
        }

        // the static field splits the transitions of σ and π, not those of σ+ and σ−
        let in_field = |microwaves| {
            let mut params = caf(microwaves);
            params["electric_field"] = json!([1, "kV/cm"]);
            error(basis(0, 0), params)
        };
        assert!(in_field(equal).is_ok());
        let circular = json!({ "sigma_plus": microwave(10.0, 6.0), "sigma_minus": microwave(5.0, 6.0) });
        assert!(in_field(circular).is_err());
    }
}
