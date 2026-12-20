use std::path::PathBuf;

use anyhow::{
    Context,
    Result,
};
use cc_qol_utils::saving::{
    DataSaver,
    FileAccess,
    JsonFormat,
};
use rayon::prelude::*;
use serde::{
    Deserialize,
    Deserializer,
    Serialize,
};
use serde_json::{
    Number,
    Value,
};
use smallvec::SmallVec;

use crate::calculations::modifications::{
    ModificationAction,
    ModifyParam,
    ModifyRegistry,
};
use crate::calculations::{
    Calc,
    Modified,
    SingleCalc,
};
use crate::problems::{
    Problem,
    TypedProblemInput,
};
use cc_system::System;
use cc_system::parameters::Parameters;

pub struct DependenceCalc<C: SingleCalc> {
    single_calc: C,
    registry: ModifyRegistry<C::P, C::CalcInput>,
}

impl<C: SingleCalc> DependenceCalc<C> {
    pub fn new(single_calc: C, registry: ModifyRegistry<C::P, C::CalcInput>) -> Self {
        Self { single_calc, registry }
    }
}

#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields, rename = "DependenceCalcInput<{C}>")]
pub struct DependenceCalcInput<C> {
    pub save_filepath: PathBuf,
    #[serde(default = "default_file_access")]
    pub save_option: FileAccess,

    #[serde(flatten)]
    pub calc: C,
    #[serde(default)]
    pub grid: Option<GridParams>,

    #[serde(default)]
    pub parallelism: Parallelism,
}

#[derive(Clone, Debug, Serialize)]
pub struct DependenceData<P, D> {
    pub index: usize,
    pub parameter: P,
    pub data: D,
}

fn default_file_access() -> FileAccess {
    FileAccess::Append
}

impl<C> Calc for DependenceCalc<C>
where
    C: SingleCalc,
{
    type P = C::P;
    type CalcInput = DependenceCalcInput<C::CalcInput>;

    fn name(&self) -> String {
        format!("Dependence calc for problem {}", Self::P::NAME)
    }

    fn validate_input(&self, input: &Self::CalcInput) -> Result<()> {
        if let Some(grid) = &input.grid {
            grid.validate_grid(&self.registry)?
        }

        Ok(())
    }

    fn run(
        &self,
        input: TypedProblemInput<<Self::P as Problem>::BasisRecipe, <Self::P as Problem>::Params, Self::CalcInput>,
        problem: &Self::P,
    ) -> Result<()> {
        self.single_calc
            .validate_input(&input.calc_parameters.calc)
            .context("Validation error in calculation_parameters:")?;

        let hamiltonian_spec = Self::P::build(&input.basis_recipe, &input.parameters);
        let system = System::new(hamiltonian_spec, input.parameters.registry());
        let save_filepath = &input.calc_parameters.save_filepath.to_string_lossy();
        let save_option = input.calc_parameters.save_option;
        let parallel_no = input.calc_parameters.parallelism;
        println!("{:?}", system.basis());

        if let Some(grid) = &input.calc_parameters.grid {
            let saver = DataSaver::new(save_filepath, JsonFormat, save_option)?;
            let n = grid.size();
            let indices: Vec<usize> = (0..n).skip(input.worker).step_by(input.workers).collect();

            ParallelExecutor::new(system)
                .with_parallelism(parallel_no)
                .par_execute(indices, |s, i| {
                    let mut input = input.clone();
                    let grid_points = grid.get(i, &self.registry)?;

                    let mut modified = Modified {
                        system: s,
                        basis: &mut input.basis_recipe,
                        params: &mut input.parameters,
                        calc_input: &mut input.calc_parameters.calc,
                    };

                    let mut prep: Vec<ModificationAction> = grid_points
                        .modifiers
                        .as_ref()
                        .iter()
                        .map(|x| x.prep_modify(&mut modified))
                        .collect();

                    // sort by BasisChange first
                    prep.sort_by(|a, b| match (a, b) {
                        (ModificationAction::BasisChange, _) => std::cmp::Ordering::Less,
                        (_, ModificationAction::BasisChange) => std::cmp::Ordering::Greater,
                        (ModificationAction::ParamModify(_), _) => std::cmp::Ordering::Less,
                        (_, ModificationAction::ParamModify(_)) => std::cmp::Ordering::Greater,
                        _ => std::cmp::Ordering::Greater,
                    });

                    let mut last_basis_change = false;
                    for p in prep {
                        if matches!(p, ModificationAction::BasisChange) {
                            last_basis_change = true
                        } else if last_basis_change {
                            // if last modification was basis change, update the system before other
                            // changes
                            let spec = Self::P::build(modified.basis, modified.params);
                            *modified.system = System::new(spec, modified.system.param_registry().to_owned());

                            last_basis_change = false
                        }
                        if let ModificationAction::ParamModify(modify) = p {
                            modified.system.modify_params(modify);
                        }
                    }
                    // if basis change was the last change also update system
                    if last_basis_change {
                        let spec = Self::P::build(modified.basis, modified.params);
                        *modified.system = System::new(spec, modified.system.param_registry().to_owned());
                    }

                    let mut result = Ok(());
                    for data in self.single_calc.calculate(&mut modified, problem) {
                        if let Ok(data) = data {
                            saver.send(DependenceData {
                                index: i,
                                parameter: grid_points.numbers.clone(),
                                data,
                            });
                        } else if let Err(err) = data {
                            eprintln!("{}", err);
                            result = Err(err);
                        }
                    }

                    result
                })?;
        } else {
            let saver = DataSaver::new(save_filepath, JsonFormat, save_option)?;

            let mut input = input;
            let mut system = system;
            let modified = &mut Modified {
                system: &mut system,
                basis: &mut input.basis_recipe,
                params: &mut input.parameters,
                calc_input: &mut input.calc_parameters.calc,
            };
            let calc = self.single_calc.calculate(modified, problem);

            let mut result = Ok(());
            for data in calc {
                if let Ok(data) = data {
                    saver.send(data);
                } else if let Err(err) = data {
                    eprintln!("{}", err);
                    result = Err(err);
                }
            }

            result?;
        }

        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type")]
#[serde(rename_all = "snake_case")]
#[schemars(deny_unknown_fields)]
pub enum GridParams {
    Cartesian { components: Vec<GridParams> },
    Line { components: Vec<GridParams> },
    Linear { start: NamedValue, end: NamedValue, n: usize },
    Log { start: NamedValue, end: NamedValue, n: usize },
    Points { name: Box<str>, values: Vec<Value> },
    Sum { components: Vec<GridParams> },
}

impl GridParams {
    pub fn size(&self) -> usize {
        match self {
            GridParams::Cartesian { components } => {
                assert!(!components.is_empty(), "Empty cartesian grid param components");
                components.iter().map(|x| x.size()).product()
            }
            GridParams::Line { components } => {
                assert!(!components.is_empty(), "Empty line grid param components");
                let mut lens = components.iter().map(|x| x.size());

                let n = lens.next().unwrap();
                for l in lens {
                    assert_eq!(n, l, "Line grid params components have unequal grid points")
                }

                n
            }
            GridParams::Linear { start: _, end: _, n } => *n,
            GridParams::Log { start: _, end: _, n } => *n,
            GridParams::Points { name: _, values } => values.len(),
            GridParams::Sum { components } => components.iter().map(|x| x.size()).sum(),
        }
    }

    /// Returns the grid point `index`: the numbers of its values and the modifiers that set them.
    ///
    /// # Errors
    ///
    /// Returns an error if a value names a modifier unknown to `lookup` or is not a valid value
    /// of its modifier.
    ///
    /// # Panics
    ///
    /// Panics if `index` is not smaller than [`size`](Self::size), or if the limits of a linear or
    /// log grid name different modifiers (checked by [`validate_grid`](Self::validate_grid)).
    pub fn get<L: ModifierLookup>(&self, index: usize, lookup: &L) -> Result<GridPoint<L::Modifier>> {
        assert!(index < self.size(), "Index of GridParams larger than its size");
        let mut grid_point = GridPoint {
            numbers: SmallVec::new(),
            modifiers: SmallVec::new(),
        };

        match self {
            GridParams::Cartesian { components } => {
                let mut reduced_index = index;
                for (i, c) in components.iter().enumerate().rev() {
                    let c_len = c.size();
                    let index = reduced_index % c_len;
                    reduced_index /= c_len;

                    let sub_points = components[i].get(index, lookup)?;

                    grid_point.numbers.insert_many(0, sub_points.numbers);
                    grid_point.modifiers.insert_many(0, sub_points.modifiers);
                }
            }
            GridParams::Line { components } => {
                for c in components {
                    let sub_points = c.get(index, lookup)?;

                    grid_point.numbers.extend(sub_points.numbers);
                    grid_point.modifiers.extend(sub_points.modifiers);
                }
            }
            GridParams::Linear { start, end, n } => {
                let (start, end, mut modifier) = interval(start, end, lookup)?;
                let value = num_linspace(start, end, *n, index);

                modifier.set_number(value.clone())?;
                grid_point.numbers = smallvec::smallvec![value];
                grid_point.modifiers = smallvec::smallvec![modifier];
            }
            GridParams::Log { start, end, n } => {
                let (start, end, mut modifier) = interval(start, end, lookup)?;
                let value = num_logspace(start, end, *n, index);

                modifier.set_number(value.clone())?;
                grid_point.numbers = smallvec::smallvec![value];
                grid_point.modifiers = smallvec::smallvec![modifier];
            }
            GridParams::Points { name, values } => {
                let modifier = lookup.create(name, values[index].clone())?;

                grid_point.numbers = smallvec::smallvec![modifier.as_number()?];
                grid_point.modifiers = smallvec::smallvec![modifier];
            }
            GridParams::Sum { components } => {
                let mut size_start = 0;

                for (i, s) in components.iter().map(|x| x.size()).enumerate() {
                    if size_start + s <= index {
                        size_start += s;
                        continue;
                    }

                    grid_point = components[i].get(index - size_start, lookup)?;
                    break;
                }
            }
        }

        Ok(grid_point)
    }

    /// Checks that every value of the grid creates a modifier of `lookup` and that the limits of
    /// each linear and log grid name the same modifier.
    pub fn validate_grid<L: ModifierLookup>(&self, lookup: &L) -> Result<()> {
        match self {
            GridParams::Cartesian { components } | GridParams::Line { components } | GridParams::Sum { components } => {
                for c in components {
                    c.validate_grid(lookup)?;
                }
            }
            GridParams::Linear { start, end, n: _ } | GridParams::Log { start, end, n: _ } => {
                if start.name != end.name {
                    anyhow::bail!(
                        "grid limits of different parameters - start: {}, end: {}",
                        start.name,
                        end.name
                    );
                }
                interval(start, end, lookup)?;
            }
            GridParams::Points { name, values } => {
                for value in values {
                    lookup.create(name, value.clone())?.as_number()?;
                }
            }
        }

        Ok(())
    }
}

/// Returns the numbers of the limits `start` and `end` of a linear or log grid and the modifier
/// created from `start`.
fn interval<L: ModifierLookup>(
    start: &NamedValue,
    end: &NamedValue,
    lookup: &L,
) -> Result<(Number, Number, Box<L::Modifier>)> {
    assert_eq!(start.name, end.name, "grid limits of different parameters");

    let modifier = lookup.create(&start.name, start.value.clone())?;
    let start = modifier.as_number()?;
    let end = lookup.create(&end.name, end.value.clone())?.as_number()?;

    Ok((start, end, modifier))
}

/// A modifier created from a grid value, with the number that represents its value in grids
/// (interpolation between limits) and in the output.
pub trait GridModifier {
    /// Returns the number of the value.
    fn as_number(&self) -> Result<Number>;

    /// Sets the value from a number.
    fn set_number(&mut self, number: Number) -> Result<()>;
}

/// The named modifiers that grid values can refer to.
pub trait ModifierLookup {
    type Modifier: GridModifier + ?Sized;

    /// Creates the modifier `name` with the value given in the input as `value`.
    ///
    /// # Errors
    ///
    /// Returns an error if there is no modifier `name` or `value` is not a valid value of it.
    fn create(&self, name: &str, value: Value) -> Result<Box<Self::Modifier>>;
}

impl<P: Problem, C> GridModifier for dyn ModifyParam<P = P, C = C> {
    fn as_number(&self) -> Result<Number> {
        Ok(ModifyParam::as_number(self))
    }

    fn set_number(&mut self, number: Number) -> Result<()> {
        self.mut_number(number);

        Ok(())
    }
}

impl<P: Problem, C> ModifierLookup for ModifyRegistry<P, C> {
    type Modifier = dyn ModifyParam<P = P, C = C>;

    fn create(&self, name: &str, value: Value) -> Result<Box<Self::Modifier>> {
        let modifier = self.0.get(name).with_context(|| {
            let mut names: Vec<&Box<str>> = self.0.keys().collect();
            names.sort();
            format!("unknown dependence type {name}, available {names:?}")
        })?;

        Ok((modifier.recipe)(value))
    }
}

pub struct GridPoint<M: ?Sized> {
    pub numbers: SmallVec<[Number; 3]>,
    pub modifiers: SmallVec<[Box<M>; 3]>,
}

pub fn num_linspace(start: Number, end: Number, n: usize, i: usize) -> Number {
    if n == 1 {
        return start;
    }

    if start.is_f64() && end.is_f64() {
        let start = start.as_f64().unwrap();
        let end = end.as_f64().unwrap();

        let step = (end - start) / (n as f64 - 1.0);

        Number::from_f64(start + i as f64 * step).unwrap()
    } else if start.is_i64() && end.is_i64() {
        let start = start.as_i64().unwrap();
        let end = end.as_i64().unwrap();

        let step = (end - start) / (n as i64 - 1);
        if step.abs() < 1 {
            return Number::from_i128(start as i128 + i as i128 * (end - start).signum() as i128).unwrap();
        }

        Number::from_i128((start + i as i64 * step) as i128).unwrap()
    } else {
        panic!("different start and end number types for linspace provided")
    }
}

pub fn num_logspace(start: Number, end: Number, n: usize, i: usize) -> Number {
    if n == 1 {
        return start;
    }

    if start.is_f64() && end.is_f64() {
        let start_num = start.as_f64().expect("Logspace can only be performed on positive numbers");
        let end_num = end.as_f64().expect("Logspace can only be performed on positive numbers");

        let start = start_num.log10();
        let end = end_num.log10();

        let step = (end - start) / (n as f64 - 1.0);

        Number::from_f64((10f64).powf(start + (i as f64) * step)).unwrap()
    } else if start.is_i64() && end.is_i64() {
        let start_num = start.as_u64().expect("Logspace can only be performed on positive numbers");
        let end_num = end.as_u64().expect("Logspace can only be performed on positive numbers");

        let start = (start_num as f64).log10();
        let end = (end_num as f64).log10();

        let step = (end - start) / (n as f64 - 1.0);

        Number::from_i128((10f64.powf(start + i as f64 * step)) as i128).unwrap()
    } else {
        panic!("different start and end number types for logspace provided")
    }
}

use indicatif::{
    ProgressBar,
    ProgressStyle,
};

pub struct ParallelExecutor<T> {
    indicator: Indicator,
    parallelism: Parallelism,
    execute: T,
}

impl<T: Send + Clone> ParallelExecutor<T> {
    pub fn new(execute: T) -> Self {
        Self {
            indicator: Default::default(),
            parallelism: Default::default(),
            execute,
        }
    }

    pub fn with_indicator(mut self, indicator: Indicator) -> Self {
        self.indicator = indicator;

        self
    }

    pub fn with_parallelism(mut self, parallelism: Parallelism) -> Self {
        self.parallelism = parallelism;

        self
    }

    pub fn par_execute<'a, D, F>(mut self, data: Vec<D>, op: F) -> Result<()>
    where
        D: Send + Sync + std::fmt::Debug + 'a + Clone,
        F: Fn(&mut T, D) -> Result<()> + Sync + Send,
    {
        let bar = match self.indicator {
            Indicator::Progress(style) => Some(ProgressBar::new(data.len() as u64).with_style(style)),
            Indicator::None => None,
        };

        match self.parallelism {
            Parallelism::Rayon(n) => {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(n).build()?;
                pool.install(|| {
                    data.into_par_iter().for_each_with(self.execute, |p, d| {
                        if let Some(b) = &bar {
                            b.inc(1);
                        }
                        if let Err(e) = op(p, d.clone()) {
                            eprintln!("error {e} encountered on data {d:?}")
                        }
                    });
                });
            }
            Parallelism::Seq => {
                for d in data.into_iter() {
                    if let Some(b) = &bar {
                        b.inc(1);
                    }

                    if let Err(e) = op(&mut self.execute, d.clone()) {
                        eprintln!("error {e} encountered on data {d:?}")
                    }
                }
            }
        }

        if let Some(b) = bar {
            b.finish();
        }

        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(deny_unknown_fields)]
pub enum Parallelism {
    Rayon(usize),
    Seq,
}

impl Default for Parallelism {
    fn default() -> Self {
        Parallelism::Rayon(rayon::current_num_threads())
    }
}

#[derive(Clone)]
pub enum Indicator {
    Progress(ProgressStyle),
    None,
}

impl Default for Indicator {
    fn default() -> Self {
        Self::Progress(default_progress_style())
    }
}

pub fn default_progress_style() -> ProgressStyle {
    ProgressStyle::with_template("{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos:>7}/{len:7} ({eta})")
        .unwrap()
        .progress_chars("#>-")
}

#[derive(Clone, Debug)]
pub struct NamedValue {
    pub name: Box<str>,
    pub value: Value,
}

impl NamedValue {
    pub fn new(name: &str, value: Value) -> Self {
        Self {
            name: name.into(),
            value,
        }
    }
}

impl schemars::JsonSchema for NamedValue {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "NamedValue".into()
    }

    fn json_schema(_gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({
            "additionalProperties": true,
            "type": "object",
        })
    }
}

impl<'de> Deserialize<'de> for NamedValue {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let map = serde_json::Value::deserialize(deserializer)?;

        let obj = map
            .as_object()
            .ok_or_else(|| serde::de::Error::custom("expected an object"))?;

        if obj.len() != 1 {
            return Err(serde::de::Error::custom("expected exactly one field"));
        }

        let (name, value) = obj.iter().next().unwrap();

        Ok(NamedValue {
            name: name.as_str().into(),
            value: value.to_owned(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use schemars::JsonSchema;
    use std::marker::PhantomData;

    use crate::calculations::modifications::ModifyRegistry;
    use crate::modify_recipe;

    #[derive(Deserialize, Parameters, Clone, Debug, JsonSchema)]
    pub struct MockParameters {}

    pub struct MockProblem;

    impl Problem for MockProblem {
        type BasisRecipe = ();
        type Params = MockParameters;

        const NAME: &str = "";

        const DESCRIPTION: &str = "";

        fn build(_basis_recipe: &Self::BasisRecipe, _params: &Self::Params) -> cc_system::hamiltonian_spec::HamiltonianSpec {
            unimplemented!()
        }

        fn calculations(&self) -> &std::collections::HashMap<Box<str>, Box<dyn crate::calculations::DynCalc<Self>>> {
            unimplemented!()
        }
    }

    pub struct MockModify<P: Problem, C> {
        value: f64,
        phantom: PhantomData<(P, C)>,
    }

    impl<P: Problem, C> MockModify<P, C> {
        pub fn new(value: f64) -> Self {
            Self {
                value,
                phantom: PhantomData,
            }
        }
    }

    impl<P, C> ModifyParam for MockModify<P, C>
    where
        P: Problem,
        C: Send + Sync,
    {
        type P = P;
        type C = C;

        fn prep_modify(&self, _modified: &mut Modified<Self::P, Self::C>) -> ModificationAction {
            unimplemented!()
        }

        fn as_number(&self) -> Number {
            Number::from_f64(self.value).unwrap()
        }

        fn mut_number(&mut self, number: Number) {
            self.value = number.as_f64().unwrap();
        }
    }

    #[test]
    fn test_dependence_grid() {
        let registry: ModifyRegistry<MockProblem, ()> = ModifyRegistry::from([
            ("linear", modify_recipe!(|x| MockModify::new(x))),
            ("log", modify_recipe!(|x| MockModify::new(x))),
            ("points", modify_recipe!(|x| MockModify::new(x))),
            ("sum", modify_recipe!(|x| MockModify::new(x))),
        ]);

        let grid = GridParams::Cartesian {
            components: vec![
                GridParams::Line {
                    components: vec![
                        GridParams::Linear {
                            start: NamedValue::new("linear", serde_json::Value::Number(Number::from_f64(0.).unwrap())),
                            end: NamedValue::new("linear", serde_json::Value::Number(Number::from_f64(5.).unwrap())),
                            n: 6,
                        },
                        GridParams::Log {
                            start: NamedValue::new("log", serde_json::Value::Number(Number::from_f64(1e0).unwrap())),
                            end: NamedValue::new("log", serde_json::Value::Number(Number::from_f64(1e5).unwrap())),
                            n: 6,
                        },
                        GridParams::Points {
                            name: "points".into(),
                            values: vec![
                                serde_json::Value::Number(Number::from_f64(-1.).unwrap()),
                                serde_json::Value::Number(Number::from_f64(-2.).unwrap()),
                                serde_json::Value::Number(Number::from_f64(-3.).unwrap()),
                                serde_json::Value::Number(Number::from_f64(-4.).unwrap()),
                                serde_json::Value::Number(Number::from_f64(-5.).unwrap()),
                                serde_json::Value::Number(Number::from_f64(-6.).unwrap()),
                            ],
                        },
                    ],
                },
                GridParams::Points {
                    name: "points".into(),
                    values: vec![
                        serde_json::Value::Number(Number::from_f64(1.).unwrap()),
                        serde_json::Value::Number(Number::from_f64(2.).unwrap()),
                    ],
                },
                GridParams::Sum {
                    components: vec![
                        GridParams::Points {
                            name: "points".into(),
                            values: vec![serde_json::Value::Number(Number::from_f64(0.5).unwrap())],
                        },
                        GridParams::Points {
                            name: "points".into(),
                            values: vec![serde_json::Value::Number(Number::from_f64(1.5).unwrap())],
                        },
                        GridParams::Points {
                            name: "points".into(),
                            values: vec![serde_json::Value::Number(Number::from_f64(2.5).unwrap())],
                        },
                    ],
                },
            ],
        };

        let i = 0;
        let expected = vec![
            Number::from_f64(0.0).unwrap(),
            Number::from_f64(1.0).unwrap(),
            Number::from_f64(-1.0).unwrap(),
            Number::from_f64(1.0).unwrap(),
            Number::from_f64(0.5).unwrap(),
        ];
        let points = grid.get(i, &registry).unwrap();
        assert_eq!(&expected, points.numbers.as_ref());

        let i = 8;
        let expected = vec![
            Number::from_f64(1.0).unwrap(),
            Number::from_f64(10.0).unwrap(),
            Number::from_f64(-2.0).unwrap(),
            Number::from_f64(1.0).unwrap(),
            Number::from_f64(2.5).unwrap(),
        ];
        let points = grid.get(i, &registry).unwrap();
        assert_eq!(&expected, points.numbers.as_ref());

        let i = 12;
        let expected = vec![
            Number::from_f64(2.0).unwrap(),
            Number::from_f64(100.0).unwrap(),
            Number::from_f64(-3.0).unwrap(),
            Number::from_f64(1.0).unwrap(),
            Number::from_f64(0.5).unwrap(),
        ];
        let points = grid.get(i, &registry).unwrap();
        assert_eq!(&expected, points.numbers.as_ref());

        let i = grid.size() - 2;
        let expected = vec![
            Number::from_f64(5.0).unwrap(),
            Number::from_f64(1e5).unwrap(),
            Number::from_f64(-6.0).unwrap(),
            Number::from_f64(2.0).unwrap(),
            Number::from_f64(1.5).unwrap(),
        ];
        let points = grid.get(i, &registry).unwrap();
        assert_eq!(&expected, points.numbers.as_ref());
    }
}
