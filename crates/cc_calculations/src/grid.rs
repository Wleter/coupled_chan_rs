use std::fmt::{
    self,
    Display,
};

use anyhow::Result;
use serde::{
    Deserialize,
    Deserializer,
};
use serde_json::{
    Number,
    Value,
};
use smallvec::SmallVec;

use crate::modifier::{
    GridModifier,
    ModifierLookup,
};

/// The points at which a calculation is repeated, with the parameters that they set.
#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type")]
#[serde(rename_all = "snake_case")]
#[schemars(deny_unknown_fields)]
pub enum GridParams {
    /// All combinations of the points of the components, those of the last component change
    /// fastest.
    Cartesian {
        /// Grids of different parameters.
        components: Vec<GridParams>,
    },
    /// The points of all components side by side: the first point of each, then the second of each,
    /// and so on.
    Line {
        /// Grids of different parameters with equal numbers of points.
        components: Vec<GridParams>,
    },
    /// Equally spaced values of a parameter.
    Linear {
        /// The first value, e.g. `{ "magnetic_field": [0, "Gauss"] }`.
        start: NamedValue,
        /// The last value, of the same parameter.
        end: NamedValue,
        /// The number of points, with both limits.
        n: usize,
    },
    /// Values of a parameter with a constant ratio of neighbouring ones.
    Log {
        /// The first value, positive, e.g. `{ "magnetic_field": [1, "Gauss"] }`.
        start: NamedValue,
        /// The last value, of the same parameter.
        end: NamedValue,
        /// The number of points, with both limits.
        n: usize,
    },
    /// Given values of a parameter.
    Points {
        /// The name of the parameter.
        name: Box<str>,
        /// The values, e.g. `[[0, "Gauss"], [100, "Gauss"]]`.
        values: Vec<Value>,
    },
    /// The points of all components one after another.
    Sum {
        /// Grids, usually of the same parameter in different ranges.
        components: Vec<GridParams>,
    },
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

    /// Returns the grid point `index`: the names and numbers of its values and the
    /// modifiers that set them.
    ///
    /// # Errors
    ///
    /// Returns an error if a value names a modifier unknown to `lookup` or is not a valid value
    /// of its modifier, or if the limits of a linear or log grid are of different parameters.
    ///
    /// # Panics
    ///
    /// Panics if `index` is not smaller than [`size`](Self::size).
    pub fn get<L: ModifierLookup>(&self, index: usize, lookup: &L) -> Result<GridPoint<L::Modifier>> {
        assert!(index < self.size(), "Index of GridParams larger than its size");
        let mut grid_point = GridPoint::empty();

        match self {
            GridParams::Cartesian { components } => {
                let mut reduced_index = index;
                for (i, c) in components.iter().enumerate().rev() {
                    let c_len = c.size();
                    let index = reduced_index % c_len;
                    reduced_index /= c_len;

                    let sub_points = components[i].get(index, lookup)?;

                    grid_point.names.insert_many(0, sub_points.names);
                    grid_point.numbers.insert_many(0, sub_points.numbers);
                    grid_point.modifiers.insert_many(0, sub_points.modifiers);
                }
            }
            GridParams::Line { components } => {
                for c in components {
                    let sub_points = c.get(index, lookup)?;

                    grid_point.names.extend(sub_points.names);
                    grid_point.numbers.extend(sub_points.numbers);
                    grid_point.modifiers.extend(sub_points.modifiers);
                }
            }
            GridParams::Linear { start, end, n } => {
                let (first, last, mut modifier) = interval(start, end, lookup)?;
                let value = num_linspace(first, last, *n, index);

                modifier.set_number(value.clone())?;
                grid_point.names = smallvec::smallvec![ParameterName::new(&start.name, &*modifier)];
                grid_point.numbers = smallvec::smallvec![value];
                grid_point.modifiers = smallvec::smallvec![modifier];
            }
            GridParams::Log { start, end, n } => {
                let (first, last, mut modifier) = interval(start, end, lookup)?;
                let value = num_logspace(first, last, *n, index);

                modifier.set_number(value.clone())?;
                grid_point.names = smallvec::smallvec![ParameterName::new(&start.name, &*modifier)];
                grid_point.numbers = smallvec::smallvec![value];
                grid_point.modifiers = smallvec::smallvec![modifier];
            }
            GridParams::Points { name, values } => {
                let modifier = lookup.create(name, values[index].clone())?;

                grid_point.names = smallvec::smallvec![ParameterName::new(name, &*modifier)];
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

    /// Returns the names of the parameters of the grid, each once.
    ///
    /// # Errors
    ///
    /// Returns an error if a point of the grid can have more than one value of a parameter, or if a
    /// value is not valid for `lookup`.
    pub fn names<L: ModifierLookup>(&self, lookup: &L) -> Result<Vec<ParameterName>> {
        let mut names = vec![];
        let components = match self {
            GridParams::Linear { start, .. } | GridParams::Log { start, .. } => {
                let modifier = lookup.create(&start.name, start.value.clone())?;

                return Ok(vec![ParameterName::new(&start.name, &*modifier)]);
            }
            GridParams::Points { name, values } => {
                for value in values {
                    let name = ParameterName::new(name, &*lookup.create(name, value.clone())?);
                    if !names.contains(&name) {
                        names.push(name);
                    }
                }

                return Ok(names);
            }
            GridParams::Cartesian { components } | GridParams::Line { components } | GridParams::Sum { components } => {
                components
            }
        };

        for component in components {
            for name in component.names(lookup)? {
                if !names.contains(&name) {
                    names.push(name);
                } else if !matches!(self, GridParams::Sum { .. }) {
                    anyhow::bail!("more than one value of {name} at a grid point");
                }
            }
        }

        Ok(names)
    }

    /// Checks that every value of the grid creates a modifier of `lookup` and that the limits of
    /// each linear and log grid are of the same parameter.
    pub fn validate_grid<L: ModifierLookup>(&self, lookup: &L) -> Result<()> {
        match self {
            GridParams::Cartesian { components } | GridParams::Line { components } | GridParams::Sum { components } => {
                for c in components {
                    c.validate_grid(lookup)?;
                }
            }
            GridParams::Linear { start, end, n: _ } | GridParams::Log { start, end, n: _ } => {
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
///
/// # Errors
///
/// Returns an error if a limit is not valid for `lookup` or the limits are of different parameters.
fn interval<L: ModifierLookup>(
    start: &NamedValue,
    end: &NamedValue,
    lookup: &L,
) -> Result<(Number, Number, Box<L::Modifier>)> {
    let first = lookup.create(&start.name, start.value.clone())?;
    let last = lookup.create(&end.name, end.value.clone())?;

    let start = ParameterName::new(&start.name, &*first);
    let end = ParameterName::new(&end.name, &*last);
    anyhow::ensure!(
        start == end,
        "grid limits of different parameters - start: {start}, end: {end}"
    );

    Ok((first.as_number()?, last.as_number()?, first))
}

/// The name of a parameter of a grid: that of its modifier and, if the values set only a part of
/// the parameter, the part (see [`GridValue::part`](crate::GridValue::part)).
///
/// It is written as `pec_scaling[singlet, short_range]`, without a part as `magnetic_field`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParameterName {
    pub modifier: Box<str>,
    pub part: Option<String>,
}

impl ParameterName {
    /// Creates the name of the parameter that `modifier`, created under the name `name`, sets.
    fn new(name: &str, modifier: &(impl GridModifier + ?Sized)) -> Self {
        Self {
            modifier: name.into(),
            part: modifier.part(),
        }
    }
}

impl Display for ParameterName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.part {
            Some(part) => write!(f, "{}[{part}]", self.modifier),
            None => write!(f, "{}", self.modifier),
        }
    }
}

/// A point of a grid: the names and numbers of its values and the modifiers that set them, all in
/// the same order.
pub struct GridPoint<M: ?Sized> {
    pub names: SmallVec<[ParameterName; 3]>,
    pub numbers: SmallVec<[Number; 3]>,
    pub modifiers: SmallVec<[Box<M>; 3]>,
}

impl<M: ?Sized> GridPoint<M> {
    /// Returns the point without values, of a calculation without a grid.
    pub fn empty() -> Self {
        Self {
            names: SmallVec::new(),
            numbers: SmallVec::new(),
            modifiers: SmallVec::new(),
        }
    }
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
            "minProperties": 1,
            "maxProperties": 1,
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

    /// A modifier holding a number.
    struct MockModifier(Number);

    impl GridModifier for MockModifier {
        fn part(&self) -> Option<String> {
            None
        }

        fn as_number(&self) -> Result<Number> {
            Ok(self.0.clone())
        }

        fn set_number(&mut self, number: Number) -> Result<()> {
            self.0 = number;

            Ok(())
        }
    }

    /// Creates a [`MockModifier`] of any number for the modifiers `names`.
    struct MockLookup(&'static [&'static str]);

    impl ModifierLookup for MockLookup {
        type Modifier = MockModifier;

        fn create(&self, name: &str, value: Value) -> Result<Box<MockModifier>> {
            anyhow::ensure!(self.0.contains(&name), "unknown dependence type {name}");
            let Value::Number(number) = value else {
                anyhow::bail!("not a number");
            };

            Ok(Box::new(MockModifier(number)))
        }
    }

    #[test]
    fn test_dependence_grid() {
        let registry = MockLookup(&["linear", "log", "points", "sum"]);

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

    #[test]
    fn test_names() {
        let points = |name: &str| GridParams::Points {
            name: name.into(),
            values: vec![Value::from(1.0)],
        };
        let line = |names: [&str; 2]| GridParams::Line {
            components: names.map(points).into(),
        };
        let sum = GridParams::Sum {
            components: vec![line(["b", "a"]), line(["c", "a"])],
        };

        let lookup = MockLookup(&["a", "b", "c"]);
        let text = |names: &[ParameterName]| names.iter().map(ToString::to_string).collect::<Vec<_>>();
        assert_eq!(text(&sum.names(&lookup).unwrap()), ["b", "a", "c"]);
        let point = sum.get(1, &lookup).unwrap();
        assert_eq!(text(&point.names), ["c", "a"]);

        assert!(line(["a", "a"]).names(&lookup).is_err());
    }
}
