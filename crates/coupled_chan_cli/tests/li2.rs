//! Runs of the program on inputs in `li2_inputs`: the examples of 6Li2 in `example_inputs` on a
//! few points.
//!
//! The expected values of the propagated quantities were calculated with other, more accurate
//! propagators: `johnson_log_deriv` with `local_wavelength` steps (`wave_ratio` 3000, `dr_min` 1e-5
//! bohr, `dr_max` 2 bohr) in all segments. The tolerances are about 3 times the largest difference
//! from them, which is the error of the propagation in the examples.

use std::ffi::OsString;
use std::fs;
use std::path::{
    Path,
    PathBuf,
};
use std::process::{
    Command,
    Output,
};

use cc_dataset::arrow_array::RecordBatch;
use cc_dataset::arrow_array::cast::AsArray;
use cc_dataset::arrow_array::types::{
    Float64Type,
    UInt64Type,
};
use cc_dataset::{
    list_parts,
    open_part,
};
use cc_math_utils::assert_approx_eq;
use hilbert_space::faer::c64;
use serde_json::{
    Value,
    from_value,
    json,
};
use unit_systems::atomic_units;
use unit_systems::quantities::Scalar;
use unit_systems::quantities::phys_quantities::{
    Energy,
    MagneticDipole,
    MagneticField,
};

/// Returns an empty directory for the files of the test `name`.
fn empty_dir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("li2").join(name);
    if dir.exists() {
        fs::remove_dir_all(&dir).unwrap();
    }
    fs::create_dir_all(&dir).unwrap();

    dir
}

/// Returns the output of the program run with `args` in the directory `dir`.
fn output(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_coupled_chan_cli"))
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap()
}

/// Runs the program with `args` in the directory `dir`, expecting success.
fn run(dir: &Path, args: &[&str]) {
    let output = output(dir, args);

    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// Returns the path of the input `<name>.json5`.
fn input_path(name: &str) -> String {
    format!("{}/tests/li2_inputs/{name}.json5", env!("CARGO_MANIFEST_DIR"))
}

/// Runs the input `name` in the directory `dir`, with additional `args`.
fn run_input(dir: &Path, name: &str, args: &[&str]) {
    run(dir, &[&["problem", "-i", &input_path(name)], args].concat());
}

/// Returns the rows of all files of a dataset, sorted by the column `parameter`. Rows of one point
/// are in the order of their calculation.
fn read_rows(dataset: &Path, parameter: &str) -> Vec<RecordBatch> {
    let mut rows = Vec::new();
    for path in list_parts(dataset).unwrap() {
        let mut part = open_part(&path).unwrap();
        rows.extend(part.by_ref().map(Result::unwrap));
        assert!(part.is_finished(), "{}", path.display());
    }
    rows.sort_by(|a, b| number(a, parameter).total_cmp(&number(b, parameter)));

    rows
}

/// Runs the input `name` and returns its rows sorted by `parameter`.
fn calculate(name: &str, parameter: &str) -> Vec<RecordBatch> {
    let dir = empty_dir(name);
    run_input(&dir, name, &[]);

    read_rows(&dir.join(name), parameter)
}

fn number(row: &RecordBatch, name: &str) -> f64 {
    row[name].as_primitive::<Float64Type>().value(0)
}

fn list(row: &RecordBatch, name: &str) -> Vec<f64> {
    row[name]
        .as_list::<i32>()
        .value(0)
        .as_primitive::<Float64Type>()
        .values()
        .to_vec()
}

/// Returns the scattering length `(1 - S) / (1 + S) / ik` in bohr of a row with a single channel.
fn scattering_length(row: &RecordBatch) -> c64 {
    let channels = row["channels"].as_list::<i32>().value(0);
    let momentum = channels.as_struct().column_by_name("momentum").unwrap();
    let &[momentum] = &momentum.as_primitive::<Float64Type>().values()[..] else {
        panic!("expected a single channel")
    };
    let elements = row["s_matrix"].as_struct()["data"].as_list::<i32>().value(0);
    assert_eq!(elements.len(), 1, "elements of the S matrix");
    let [re, im] = ["re", "im"].map(|part| elements.as_struct()[part].as_primitive::<Float64Type>().value(0));
    let s = c64::new(re, im);

    (1.0 - s) / (1.0 + s) / c64::new(0.0, momentum)
}

fn field(value: f64, unit: &str) -> f64 {
    let field: Scalar<MagneticField> = from_value(json!([value, unit])).unwrap();

    atomic_units::units_converter().scalar_value(&field)
}

fn energy(value: f64, unit: &str) -> f64 {
    let energy: Scalar<Energy> = from_value(json!([value, unit])).unwrap();

    atomic_units::units_converter().scalar_value(&energy)
}

#[test]
fn test_scattering() {
    let rows = calculate("scattering", "magnetic_field");
    let expected = [
        (0.0, -7.187864016686893),
        (400.0, -369.2558657147174),
        (800.0, 2814.286107730155),
        (1100.0, -3568.50727172496),
    ];
    assert_eq!(rows.len(), expected.len());

    for (row, (b, a)) in rows.iter().zip(expected) {
        assert_approx_eq!(number(row, "magnetic_field"), field(b, "Gauss"), 1e-14);
        assert_approx_eq!(scattering_length(row).re, a, 2e-5, "B = {b} G");
        assert!(number(row, "flux_defect") < 1e-14, "B = {b} G");
    }
}

#[test]
fn test_reactive_scattering() {
    let rows = calculate("reactive_scattering", "magnetic_field");
    let expected = [
        (0.0, c64::new(-46.634549462112034, -82.84551212037361)),
        (300.0, c64::new(-882.0998136799647, -507.84385104440577)),
        (600.0, c64::new(-1641.5269624117473, -508.23649738662164)),
        (900.0, c64::new(-1936.03135830265, -339.5306548255435)),
        (1200.0, c64::new(-2039.2920146073543, -219.31586683560414)),
    ];
    assert_eq!(rows.len(), expected.len());

    for (row, (b, a)) in rows.iter().zip(expected) {
        assert_approx_eq!(number(row, "magnetic_field"), field(b, "Gauss"), 1e-14);
        assert_approx_eq!((scattering_length(row) / a - 1.0).norm(), 0.0, 4e-5, "B = {b} G");
        assert!(number(row, "flux_defect") < 1.5e-6, "B = {b} G");
    }
}

/// Checks the found `parameter` of bound states, given as `(grid value, nodes, parameter)`.
fn check_bound_states(rows: &[RecordBatch], grid: &str, expected: &[(f64, u64, f64)]) {
    assert_eq!(rows.len(), expected.len());

    for (row, &(value, nodes, parameter)) in rows.iter().zip(expected) {
        assert_approx_eq!(number(row, grid), value, 1e-14);
        assert_eq!(row["nodes"].as_primitive::<UInt64Type>().value(0), nodes);
        assert_approx_eq!(number(row, "parameter"), parameter, 5e-5, "{grid} = {value:e}, {nodes} nodes");
    }
}

#[test]
fn test_bound_states_over_energy() {
    let rows = calculate("bounds", "magnetic_field");
    let expected = [
        (0.0, 77, -1535.1988697012619),
        (0.0, 78, -1524.469574457534),
        (400.0, 77, -625.7460658368575),
        (400.0, 78, -611.4047950092415),
        (800.0, 77, -0.07855324766507979),
    ];

    check_bound_states(
        &rows,
        "magnetic_field",
        &expected.map(|(b, nodes, e)| (field(b, "Gauss"), nodes, energy(e, "MHz"))),
    );
}

#[test]
fn test_bound_states_over_field() {
    let rows = calculate("fields", "energy");
    let expected = [
        (-1.5, 77, 49.05515487564806),
        (-1.5, 78, 40.59165212674106),
        (-0.5, 77, 446.2200986682766),
        (-0.5, 78, 440.4438922289039),
    ];

    check_bound_states(
        &rows,
        "energy",
        &expected.map(|(e, nodes, b)| (energy(e, "GHz"), nodes, field(b, "Gauss"))),
    );
}

#[test]
fn test_resonances() {
    let rows = calculate("resonances", "parameter_res");
    let expected = [
        (620.9929092642103, 0.08736060870099152, 57.194488912387044),
        (891.2865218136725, -235.64622137518592, -1704.9773508830913),
    ];
    assert_eq!(rows.len(), expected.len());

    for (row, (b_res, width, a_bg)) in rows.iter().zip(expected) {
        assert_approx_eq!(number(row, "parameter_res"), field(b_res, "Gauss"), 2e-6);
        assert_approx_eq!(number(row, "width"), field(width, "Gauss"), 1.5e-5, "B_res = {b_res} G");
        // the fit amplifies the rounding of its start: a shift of the bound state by 1e-10 G
        // changes `a_bg` of the broad resonance by 1.5e-6, so the difference from the converged
        // value is up to 2.0e-6
        assert_approx_eq!(number(row, "a_bg"), a_bg, 6e-6, "B_res = {b_res} G");
    }
}

/// The levels of the pair with the projection 0 are sums of the Breit-Rabi energies of the atoms.
#[test]
fn test_levels() {
    let rows = calculate("levels", "magnetic_field");
    assert_eq!(rows.len(), 5);

    let a = energy(152.13333, "MHz");
    let g_e: Scalar<MagneticDipole> = from_value(json!([2.00231930436092, "mu_bohr"])).unwrap();
    let g_e = atomic_units::units_converter().scalar_value(&g_e);

    for row in &rows {
        let zeeman = g_e * number(row, "magnetic_field");
        // energies of an atom with the projection 1/2, or -1/2 for the opposite field
        let atom = |zeeman: f64| {
            let splitting = ((zeeman + a / 2.0).powi(2) / 4.0 + a * a / 2.0).sqrt();

            [-a / 4.0 - splitting, -a / 4.0 + splitting]
        };
        // the projections 3/2 and -3/2 have energies a / 2 ± zeeman / 2
        let mut expected = vec![a];
        for e in atom(zeeman) {
            expected.extend(atom(-zeeman).map(|x| x + e));
        }
        expected.sort_by(f64::total_cmp);

        assert_approx_eq!(iter => list(row, "energies"), expected, 1e-12, "zeeman = {zeeman:e}");
    }
}

/// Workers writing to one dataset calculate the same points as a single run.
#[test]
fn test_workers() {
    let dir = empty_dir("workers");
    run_input(&dir, "reactive_scattering", &[]);
    let single = read_rows(&dir.join("reactive_scattering"), "magnetic_field");

    let dir = empty_dir("workers");
    for worker in ["0", "1"] {
        run_input(&dir, "reactive_scattering", &["-W", "2", "-w", worker]);
    }
    assert_eq!(fs::read_dir(dir.join("reactive_scattering")).unwrap().count(), 2);
    let divided = read_rows(&dir.join("reactive_scattering"), "magnetic_field");

    assert_eq!(single.len(), divided.len());
    for (a, b) in single.iter().zip(&divided) {
        assert_eq!(a.columns(), b.columns());
    }
}

/// Returns the names of the files in the directory `dir`, sorted.
fn file_names(dir: &Path) -> Vec<OsString> {
    let mut names: Vec<_> = fs::read_dir(dir).unwrap().map(|x| x.unwrap().file_name()).collect();
    names.sort();

    names
}

#[test]
fn test_replace() {
    let dir = empty_dir("replace");
    let dataset = dir.join("levels");

    // nothing to replace, then a run that adds a file
    run_input(&dir, "levels", &["--replace"]);
    run_input(&dir, "levels", &[]);
    let earlier = file_names(&dataset);
    assert_eq!(earlier.len(), 2);

    // workers would remove the files of each other
    let input = input_path("levels");
    let divided = output(&dir, &["problem", "-i", &input, "-W", "2", "--replace"]);
    assert!(!divided.status.success());
    assert_eq!(file_names(&dataset), earlier);

    // only the files of results are removed
    fs::write(dataset.join("notes.txt"), "").unwrap();
    run_input(&dir, "levels", &["--replace"]);
    let names = file_names(&dataset);
    assert_eq!(names.len(), 2);
    assert!(names.contains(&"notes.txt".into()));
    assert!(names.iter().all(|x| !earlier.contains(x)));
}

/// A resumed run calculates only the points that the dataset lacks.
#[test]
fn test_resume() {
    let dir = empty_dir("resume");
    let dataset = dir.join("bounds");
    run_input(&dir, "bounds", &[]);
    let single = read_rows(&dataset, "magnetic_field");
    fs::remove_dir_all(&dataset).unwrap();

    // 0 and 800 G, then the point between them
    run_input(&dir, "bounds", &["-W", "2", "-w", "0"]);
    assert_eq!(read_rows(&dataset, "magnetic_field").len(), 3);
    run_input(&dir, "bounds", &["--resume"]);
    let resumed = read_rows(&dataset, "magnetic_field");

    assert_eq!(single.len(), resumed.len());
    for (a, b) in single.iter().zip(&resumed) {
        assert_eq!(a.columns(), b.columns());
    }

    // nothing is left, so no file is added
    let files = file_names(&dataset);
    assert_eq!(files.len(), 2);
    run_input(&dir, "bounds", &["--resume"]);
    assert_eq!(file_names(&dataset), files);

    let both = output(&dir, &["problem", "-i", &input_path("bounds"), "--resume", "--replace"]);
    assert!(!both.status.success());
}

/// The schemas in `example_inputs`, used by editors, are those of the problems.
#[test]
fn test_example_schemas() {
    let dir = empty_dir("schemas");
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../example_inputs/schemes");
    let read = |path: PathBuf| -> Value { serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap() };

    for (problem, file) in [
        ("diatom in B field", "diatom_in_b_field_scheme.json"),
        #[cfg(feature = "molecule_shielding")]
        ("molecule shielding", "molecule_shielding_scheme.json"),
        #[cfg(feature = "molecule_shielding")]
        ("microwave shielding", "microwave_shielding_scheme.json"),
        #[cfg(feature = "custom_problem")]
        ("custom", "custom_scheme.json"),
        #[cfg(feature = "custom_problem")]
        ("custom single l", "custom_single_l_scheme.json"),
    ] {
        run(&dir, &["scheme", "-p", problem, "-s", file]);

        assert_eq!(
            read(dir.join(file)),
            read(examples.join(file)),
            "{file}: regenerate it with the `scheme` command"
        );
    }
}

/// Regression: the fields of the variant in `defaults` stayed next to those of the new one, which
/// is not a valid input.
#[test]
fn test_other_variants_than_defaults() {
    let fields: Vec<f64> = (calculate("other_variants", "magnetic_field").iter())
        .map(|x| number(x, "magnetic_field"))
        .collect();

    assert_approx_eq!(iter => fields, [0.0, field(600.0, "Gauss")], 1e-14);
}

/// The problems of `custom_problem` with the matrices of 6Li2, as written by the calculation
/// `hamiltonian terms`.
#[cfg(feature = "custom_problem")]
mod custom {
    use super::*;

    /// Runs `input` as a file in the directory `dir` and returns its rows sorted by `parameter`.
    fn calculate_json(dir: &Path, name: &str, mut input: Value, parameter: &str) -> Vec<RecordBatch> {
        input["calculation_parameters"]["save_filepath"] = json!(format!("./{name}"));
        fs::write(dir.join(format!("{name}.json")), input.to_string()).unwrap();
        run(dir, &["problem", "-i", &format!("{name}.json")]);

        read_rows(&dir.join(name), parameter)
    }

    /// Returns the path of a file of the example inputs of 6Li2.
    fn example(name: &str) -> String {
        format!("{}/../../example_inputs/2li6/{name}.json5", env!("CARGO_MANIFEST_DIR"))
    }

    /// Returns the terms of 6Li2 in a field of 1 Gauss: the names with the matrices, multiplied by
    /// the factors of asymptotic terms in Hartree. With a `distance` in bohr they are the matrices
    /// of the potentials.
    fn terms(dir: &Path, distance: Option<f64>) -> Vec<(String, Vec<Vec<f64>>)> {
        let input = json!({
            "defaults": [example("6li_2")],
            "parameters": { "b_field": [1.0, "Gauss"] },
            "calculation": "hamiltonian terms",
            "calculation_parameters": { "distance": distance.map(|r| json!([r, "bohr"])) },
        });
        let name = if distance.is_some() { "radial" } else { "asymptotic" };
        let rows = calculate_json(dir, name, input, "couplings");
        let [row] = &rows[..] else { panic!("expected one row") };

        let names = row["names"].as_list::<i32>().value(0);
        let couplings = list(row, "couplings");
        let elements = row["matrices"].as_struct()["data"].as_list::<i32>().value(0);
        let elements = elements.as_primitive::<Float64Type>().values().to_vec();
        let size = (elements.len() / couplings.len()).isqrt();

        (names
            .as_string::<i32>()
            .iter()
            .zip(couplings)
            .zip(elements.chunks(size * size)))
        .map(|((name, coupling), matrix)| {
            let factor = if distance.is_some() { 1.0 } else { coupling };
            let rows = matrix.chunks(size).map(|row| row.iter().map(|x| factor * x).collect());

            (name.unwrap().to_owned(), rows.collect())
        })
        .collect()
    }

    /// Returns the parameters of `custom single l` with the terms of 6Li2 and the number of
    /// channels. The factor `b_field` is the field in Gauss.
    fn single_l_parameters(dir: &Path) -> (Value, usize) {
        let asymptotic = terms(dir, None);
        let size = asymptotic[0].1.len();
        let hamiltonian: Vec<_> = (asymptotic.into_iter())
            .map(|(name, matrix)| {
                let factors = if name.contains("zeeman") { vec!["b_field"] } else { vec![] };

                json!({ "name": name, "unit": "Hartree", "factors": factors, "matrix": matrix })
            })
            .collect();

        let power_law = |d_12: f64| {
            json!({ "analytic": { "power_law": [
                { "n": 6, "d": [-1381.0, "Hartree"], "r_e": [1, "bohr"] },
                { "n": 12, "d": [d_12, "Hartree"], "r_e": [1, "bohr"] },
            ] } })
        };
        let interactions: Vec<_> = (terms(dir, Some(10.0)).into_iter())
            .map(|(name, matrix)| {
                let d_12 = match &name[..] {
                    "0" => 1.112e7,
                    "1" => 2.19348e8,
                    _ => panic!("unexpected potential {name}"),
                };

                json!({ "name": name, "potential": power_law(d_12), "matrix": matrix })
            })
            .collect();
        assert_eq!(interactions.len(), 2);

        let parameters = json!({
            "red_mass": [3.007561, "u"],
            "factors": { "b_field": 0.0 },
            "hamiltonian": hamiltonian,
            "interactions": interactions,
        });

        (parameters, size)
    }

    /// Returns the parameters of `custom` with one block `l = 0` of the matrices of `parameters`,
    /// for `custom single l`.
    fn with_blocks(mut parameters: Value) -> Value {
        for (terms, l) in [("hamiltonian", json!(0)), ("interactions", json!([0, 0]))] {
            for term in parameters[terms].as_array_mut().unwrap() {
                let matrix = term.as_object_mut().unwrap().remove("matrix").unwrap();
                term["blocks"] = json!([{ "l": l, "matrix": matrix }]);
            }
        }

        parameters
    }

    /// Both problems have the levels and the scattering of `diatom in B field`, up to rounding
    /// errors (at most 6e-11 in the scattering length).
    #[test]
    fn test_custom_problems() {
        let dir = empty_dir("custom");
        let (parameters, size) = single_l_parameters(&dir);
        let problems = [
            ("custom single l", json!({ "l": 0, "size": size }), parameters.clone()),
            (
                "custom",
                json!({ "blocks": [{ "l": 0, "size": size }] }),
                with_blocks(parameters),
            ),
        ];

        let [levels, scattering] = ["levels", "scattering"].map(|name| {
            run_input(&dir, name, &[]);
            read_rows(&dir.join(name), "magnetic_field")
        });
        for (problem, basis, parameters) in problems {
            let grid = |values: [f64; 4]| {
                let values = values.map(|value| json!({ "name": "b_field", "value": value }));
                json!({ "type": "points", "name": "factor", "values": values })
            };

            let input = json!({
                "problem_name": problem,
                "basis_recipe": basis,
                "parameters": parameters,
                "calculation": "levels scan",
                "calculation_parameters": { "grid": grid([0.0, 300.0, 600.0, 900.0]) },
            });
            let rows = calculate_json(&dir, &format!("levels of {problem}"), input, "factor[b_field]");
            assert_eq!(rows.len(), 4);
            for (row, expected) in rows.iter().zip(&levels) {
                assert_approx_eq!(iter => list(row, "energies"), list(expected, "energies"), 1e-12, "{problem}");
            }

            let input = json!({
                "defaults": [example("propagation")],
                "problem_name": problem,
                "basis_recipe": basis,
                "parameters": parameters,
                "calculation_parameters": {
                    "boundary": { "type": "vanishing_wkb" },
                    "grid": grid([0.0, 400.0, 800.0, 1100.0]),
                },
            });
            let rows = calculate_json(&dir, &format!("scattering of {problem}"), input, "factor[b_field]");
            assert_eq!(rows.len(), 4);
            for (row, expected) in rows.iter().zip(&scattering) {
                let error = (scattering_length(row) / scattering_length(expected) - 1.0).norm();
                assert!(error < 2e-10, "{problem}: {error:e}");
            }
        }
    }

    /// The scan of `l` has the scattering of `diatom in B field` at each `l`. The states of its
    /// atoms are the same for all even `l`. The S matrix is close to 1 for `l = 4`, which increases
    /// the relative rounding error to 6e-10.
    #[test]
    fn test_scan_of_l() {
        let dir = empty_dir("custom_l");
        let (mut parameters, size) = single_l_parameters(&dir);
        parameters["factors"]["b_field"] = json!(400.0);

        let calculation_parameters = |values: Value| {
            json!({
                "energy": [5e-3, "Kelvin"],
                "boundary": { "type": "vanishing_wkb" },
                "grid": { "type": "points", "name": "l", "values": values },
            })
        };
        let diatom = json!({
            "defaults": [example("6li_2"), example("propagation")],
            "parameters": { "b_field": [400.0, "Gauss"] },
            "calculation_parameters": calculation_parameters(json!([{ "single": 0 }, { "single": 2 }, { "single": 4 }])),
        });
        let custom = json!({
            "defaults": [example("propagation")],
            "problem_name": "custom single l",
            "basis_recipe": { "l": 0, "size": size },
            "parameters": parameters,
            "calculation_parameters": calculation_parameters(json!([0, 2, 4])),
        });

        let expected = calculate_json(&dir, "diatom", diatom, "l");
        let rows = calculate_json(&dir, "custom", custom, "l");
        assert_eq!((rows.len(), expected.len()), (3, 3));
        for (row, expected) in rows.iter().zip(&expected) {
            let error = (scattering_length(row) / scattering_length(expected) - 1.0).norm();
            assert!(error < 2e-9, "{error:e}");
        }
    }
}
