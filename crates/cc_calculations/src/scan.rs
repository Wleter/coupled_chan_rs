//! Modifiers of parameters from the attributes of their fields.

pub use cc_derive::Scan;
use cc_system::Parameters;

use crate::modifier::ModifierRegistry;

/// What a parameter is changed for. Each kind needs other properties of a parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScanKind {
    /// The grids of scattering, bound-state and resonance calculations.
    Grid,
    /// The grids of the energy levels, useful for parameters that change them.
    Levels,
    /// The search of bound states over a parameter. It needs parameters that move the states
    /// monotonically, see [`Problem::bound_search_mods`](crate::Problem::bound_search_mods).
    BoundSearch,
}

/// Parameters of which some can be scanned, with modifiers that set their inputs.
///
/// The derive macro implements this next to [`Parameters`]. A field can be scanned only if it is
/// marked, with the scans that it is for:
///
/// - `#[parameter(scan)]`: [`ScanKind::Grid`];
/// - `#[parameter(scan(levels))]`: also [`ScanKind::Levels`];
/// - `#[parameter(scan(bound_search))]`: also [`ScanKind::BoundSearch`];
/// - `#[parameter(scan(levels, bound_search))]`: all of them.
///
/// The modifier has the name of the field, or that given after the scans, as in
/// `#[parameter(scan, name = "magnetic_field")]`. The type of the field has to be a
/// [`GridValue`](crate::GridValue) that can be deserialized and has a JSON schema.
///
/// Fields inside a `#[parameter(nested)]` field cannot be scanned this way, also if they are marked
/// in their own struct. They and changes other than setting a field need a
/// [`ModifierRecipe`](crate::ModifierRecipe), see [`Problem`](crate::Problem#modifiers).
///
/// # Examples
///
/// ```
/// use cc_calculations::{
///     ModifierRegistry,
///     Scan,
///     ScanKind,
/// };
/// use cc_system::Parameters;
///
/// #[derive(Parameters, Scan)]
/// struct Params {
///     #[parameter(scan(levels, bound_search), name = "magnetic_field")]
///     b_field: f64,
///     #[parameter(scan(bound_search))]
///     red_mass: f64,
///     #[parameter(scan)]
///     rot_const: f64,
///     g_factor: f64,
/// }
///
/// // the inputs of the system are those of `Params` alone
/// let modifiers =
///     |scan| -> ModifierRegistry<ParamsInputs, ()> { Params::scan_mods(scan, |i| *i) };
///
/// assert!(modifiers(ScanKind::Levels).contains("magnetic_field"));
/// assert!(!modifiers(ScanKind::Levels).contains("red_mass"));
/// assert!(modifiers(ScanKind::BoundSearch).contains("red_mass"));
/// assert!(!modifiers(ScanKind::BoundSearch).contains("rot_const"));
/// assert!(modifiers(ScanKind::Grid).contains("rot_const"));
/// assert!(!modifiers(ScanKind::Grid).contains("g_factor"));
/// ```
pub trait Scan: Parameters {
    /// Returns the modifiers of the parameters for `scan`, of a system with inputs `I`, in which
    /// `inputs` selects those of these parameters.
    fn scan_mods<I: 'static, C: 'static>(
        scan: ScanKind,
        inputs: impl Fn(&I) -> Self::Inputs + Copy + Send + Sync + 'static,
    ) -> ModifierRegistry<I, C>;
}

#[cfg(test)]
mod tests {
    use cc_system::{
        GraphBuilder,
        System,
    };
    use serde_json::json;
    use unit_systems::quantities::Scalar;
    use unit_systems::quantities::phys_quantities::{
        Energy,
        MagneticField,
        Mass,
    };

    use super::*;
    use crate::modifier::ModifierLookup;
    use crate::toy::system_of_inputs;

    /// Not to be scanned as a nested field.
    #[derive(Debug, PartialEq, Parameters, Scan)]
    struct Atom {
        #[parameter(scan(levels, bound_search))]
        g_factor: f64,
    }

    #[derive(Debug, PartialEq, Parameters, Scan)]
    struct Params {
        #[parameter(scan(levels, bound_search), name = "magnetic_field")]
        b_field: Scalar<MagneticField>,
        #[parameter(scan(bound_search))]
        red_mass: Scalar<Mass>,
        #[parameter(scan(levels))]
        shift: Scalar<Energy>,
        #[parameter(scan)]
        r#type: u32,
        fixed: f64,
        #[parameter(nested)]
        atom: Atom,
    }

    #[derive(Clone, Copy)]
    struct Inputs {
        params: ParamsInputs,
    }

    const NAMES: [&str; 8] = [
        "magnetic_field",
        "red_mass",
        "shift",
        "type",
        "b_field",
        "fixed",
        "atom",
        "g_factor",
    ];

    fn modifiers(scan: ScanKind) -> ModifierRegistry<Inputs, ()> {
        Params::scan_mods(scan, |i: &Inputs| i.params)
    }

    #[test]
    fn test_kinds_of_scans() {
        for (scan, expected) in [
            (ScanKind::Grid, &["magnetic_field", "red_mass", "shift", "type"][..]),
            (ScanKind::Levels, &["magnetic_field", "shift"]),
            (ScanKind::BoundSearch, &["magnetic_field", "red_mass"]),
        ] {
            let modifiers = modifiers(scan);
            let names: Vec<&str> = NAMES.into_iter().filter(|name| modifiers.contains(name)).collect();
            assert_eq!(names, expected, "{scan:?}");
        }
    }

    fn params() -> Params {
        Params {
            b_field: Scalar::new(1.0, MagneticField, "Gauss"),
            red_mass: Scalar::new(2.0, Mass, "u"),
            shift: Scalar::new(3.0, Energy, "Kelvin"),
            r#type: 4,
            fixed: 5.0,
            atom: Atom { g_factor: 6.0 },
        }
    }

    fn system() -> System<Inputs> {
        let mut graph = GraphBuilder::new();
        let inputs = Inputs {
            params: params().add_inputs(&mut graph),
        };

        system_of_inputs(graph, inputs)
    }

    /// Returns the values of the inputs of `system`.
    fn values(system: &mut System<Inputs>) -> Params {
        let inputs = system.inputs().params;

        Params {
            b_field: (*system.get(inputs.b_field)).clone(),
            red_mass: (*system.get(inputs.red_mass)).clone(),
            shift: (*system.get(inputs.shift)).clone(),
            r#type: *system.get(inputs.r#type),
            fixed: *system.get(inputs.fixed),
            atom: Atom {
                g_factor: *system.get(inputs.atom.g_factor),
            },
        }
    }

    /// Every modifier sets the input of its field and no other.
    #[test]
    fn test_applied_modifiers() {
        let b_field = Scalar::new(10.0, MagneticField, "Tesla");
        let red_mass = Scalar::new(20.0, Mass, "m_e");
        let shift = Scalar::new(30.0, Energy, "cm_inv");

        for (name, value, expected) in [
            ("magnetic_field", json!([10.0, "Tesla"]), Params { b_field, ..params() }),
            ("red_mass", json!([20.0, "m_e"]), Params { red_mass, ..params() }),
            ("shift", json!([30.0, "cm_inv"]), Params { shift, ..params() }),
            ("type", json!(40), Params { r#type: 40, ..params() }),
        ] {
            let mut system = system();
            let modifier = modifiers(ScanKind::Grid).create(name, value).unwrap();
            modifier.apply(&mut system.inputs_mut(), &mut ());

            assert_eq!(values(&mut system), expected, "{name}");
        }
    }
}
