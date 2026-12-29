use anyhow::Result;
use cc_dataset::arrow_array::ArrayRef;
use cc_dataset::arrow_schema::Field;
use cc_system::System;
use coupled_chan::Interaction;
use serde::Deserialize;
use unit_systems::atomic_units;
use unit_systems::quantities::Scalar;
use unit_systems::quantities::phys_quantities::Length;

use crate::calculations::mat_as_nested_vec;
use crate::dependence::SingleCalc;
use crate::modifier::{
    ModifierRecipe,
    ModifierRegistry,
};
use crate::record::{
    ColumnValue,
    Record,
    Tensor,
};

#[derive(Clone, Default, Deserialize, schemars::JsonSchema)]
#[serde(default)]
#[schemars(deny_unknown_fields)]
pub struct HamiltonianTermsInput {
    /// The name of the only term to save; without it all terms are saved.
    pub term_name: Option<Box<str>>,
    /// The distance at which the radial terms are calculated; without it the terms are those of
    /// separated particles.
    pub distance: Option<Scalar<Length>>,
}

#[derive(Debug, Clone)]
pub struct OperatorData {
    pub matrix: Vec<Vec<f64>>,
    pub coupling: f64,
}

/// The Hamiltonian terms: with a distance, the masking and the curve value of each radial term;
/// without it, the matrix and the factor of each asymptotic term. With a term name, only that
/// term.
pub struct HamiltonianTermsCalc;

/// Terms by name, in the order of the system's terms.
///
/// As a [`Record`], `names` and `couplings` have an item per term, and `matrices` are the matrices
/// of all terms, with the index of the term first.
#[derive(Clone, Debug)]
pub struct TermsData(pub Vec<(Box<str>, OperatorData)>);

impl Record for TermsData {
    fn columns() -> Vec<Field> {
        vec![
            Vec::<Box<str>>::field("names"),
            Vec::<f64>::field("couplings"),
            Tensor::<f64, 3>::field("matrices"),
        ]
    }

    fn row(&self) -> Vec<ArrayRef> {
        let names: Vec<_> = self.0.iter().map(|(name, _)| name.clone()).collect();
        let couplings: Vec<_> = self.0.iter().map(|(_, data)| data.coupling).collect();

        let size = self.0.first().map_or(0, |(_, data)| data.matrix.len());
        let elements = self.0.iter().flat_map(|(_, data)| data.matrix.iter().flatten().copied());
        let matrices = Tensor::new(elements.collect(), [names.len(), size, size]);

        vec![names.to_row(), couplings.to_row(), matrices.to_row()]
    }
}

impl<I> SingleCalc<I> for HamiltonianTermsCalc {
    type Input = HamiltonianTermsInput;
    type Data = TermsData;

    fn calculate(
        &self,
        system: &mut System<I>,
        input: &mut HamiltonianTermsInput,
    ) -> impl IntoIterator<Item = Result<TermsData>> {
        let terms: Vec<(Box<str>, OperatorData)> = if let Some(distance) = &input.distance {
            let r = atomic_units::units_converter().scalar_value(distance);

            (system.radial_terms().iter())
                .map(|term| {
                    let data = OperatorData {
                        matrix: mat_as_nested_vec((*term.masking).as_ref()),
                        coupling: term.curve.value(r),
                    };

                    (term.name.clone(), data)
                })
                .collect()
        } else {
            (system.asymptotic_terms().iter())
                .map(|term| {
                    let data = OperatorData {
                        matrix: mat_as_nested_vec(term.blocks.as_matrix().as_ref()),
                        coupling: term.factor,
                    };

                    (term.name.clone(), data)
                })
                .collect()
        };

        let Some(name) = &input.term_name else {
            return [Ok(TermsData(terms))];
        };

        let names: Vec<&Box<str>> = terms.iter().map(|(term, _)| term).collect();
        let kind = if input.distance.is_some() { "radial" } else { "asymptotic" };
        let message = format!("no {kind} term {name}, available {names:?}");

        match terms.into_iter().find(|(term, _)| term == name) {
            Some(term) => [Ok(TermsData(vec![term]))],
            None => [Err(anyhow::anyhow!(message))],
        }
    }
}

/// Modifiers of the Hamiltonian terms input: `distance`.
pub fn hamiltonian_terms_mods<I: 'static>() -> ModifierRegistry<I, HamiltonianTermsInput> {
    ModifierRegistry::new().with(
        "distance",
        ModifierRecipe::set_calc(|c: &mut HamiltonianTermsInput, d: &Scalar<Length>| c.distance = Some(d.clone())),
    )
}

#[cfg(test)]
mod tests {
    use cc_dataset::arrow_array::cast::AsArray;
    use serde_json::json;

    use super::*;
    use crate::modifier::ModifierLookup;
    use crate::record::test_utils::{
        list,
        record_batch,
        tensor,
    };
    use crate::toy::{
        default_toy,
        rotation,
        single,
        well,
    };

    #[test]
    fn test_hamiltonian_terms() {
        let mut toy = default_toy();
        let basis = toy.system.get(toy.basis);
        let names = |terms: &TermsData| terms.0.iter().map(|(name, _)| name.to_string()).collect::<Vec<_>>();
        let mut input = HamiltonianTermsInput::default();

        let terms = single(HamiltonianTermsCalc.calculate(&mut toy.system, &mut input)).unwrap();
        assert_eq!(names(&terms), ["rotation", "mixing"]);
        assert_eq!(terms.0[0].1.coupling, 2.0);
        assert_eq!(
            terms.0[0].1.matrix,
            mat_as_nested_vec(rotation(toy.l).assemble(&basis).as_ref())
        );
        assert_eq!(terms.0[1].1.coupling, 0.25);

        input.distance = Some(Scalar::new(1.5, Length, "bohr"));
        let terms = single(HamiltonianTermsCalc.calculate(&mut toy.system, &mut input)).unwrap();
        assert_eq!(names(&terms), ["well"]);
        assert_eq!(terms.0[0].1.coupling, -3.0);
        assert_eq!(terms.0[0].1.matrix, mat_as_nested_vec(well(toy.m).assemble(&basis).as_ref()));

        input.term_name = Some("rotation".into());
        let error = single(HamiltonianTermsCalc.calculate(&mut toy.system, &mut input)).unwrap_err();
        assert_eq!(error.to_string(), r#"no radial term rotation, available ["well"]"#);

        input.distance = None;
        let terms = single(HamiltonianTermsCalc.calculate(&mut toy.system, &mut input)).unwrap();
        assert_eq!(names(&terms), ["rotation"]);
    }

    #[test]
    fn test_record() {
        let term = |name: &str, coupling, matrix| (name.into(), OperatorData { matrix, coupling });
        let row = record_batch(&TermsData(vec![
            term("rotation", 2.0, vec![vec![1.0, 2.0], vec![3.0, 4.0]]),
            term("mixing", 0.5, vec![vec![5.0, 6.0], vec![7.0, 8.0]]),
        ]));

        let names = row["names"].as_list::<i32>().value(0);
        assert_eq!(
            names.as_string::<i32>().iter().flatten().collect::<Vec<_>>(),
            ["rotation", "mixing"]
        );
        assert_eq!(list(&row, "couplings"), [2.0, 0.5]);
        let elements = (1..=8).map(f64::from).collect();
        assert_eq!(tensor(&row, "matrices"), (elements, vec![2, 2, 2]));
    }

    #[test]
    fn test_distance_mod() {
        let mut toy = default_toy();

        let mut input = HamiltonianTermsInput::default();
        let modifier = hamiltonian_terms_mods().create("distance", json!([2.0, "bohr"])).unwrap();
        modifier.apply(&mut toy.system.inputs_mut(), &mut input);
        assert_eq!(input.distance, Some(Scalar::new(2.0, Length, "bohr")));
    }
}
