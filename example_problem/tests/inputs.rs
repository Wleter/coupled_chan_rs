//! Runs the program with the files in `input` and checks the results against exact properties of
//! the problem.

use std::fs::{
    self,
    File,
};
use std::path::{
    Path,
    PathBuf,
};
use std::process::Command;

use arrow_ipc::reader::StreamReader;
use coupled_chan_rs::cc_calculations::record::cc_dataset::arrow_array::RecordBatch;
use coupled_chan_rs::cc_calculations::record::cc_dataset::arrow_array::cast::AsArray;
use coupled_chan_rs::cc_calculations::record::cc_dataset::arrow_array::types::Float64Type;
use coupled_chan_rs::cc_system::au;
use coupled_chan_rs::hilbert_space::faer::c64;
use coupled_chan_rs::unit_systems::quantities::Scalar;
use coupled_chan_rs::unit_systems::quantities::phys_quantities::{
    Energy,
    MagneticDipole,
};

/// Runs the input `name` in an empty directory and returns the rows of its dataset, sorted by the
/// column `parameter`.
fn calculate(name: &str, parameter: &str) -> Vec<RecordBatch> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("example_problem_inputs")
        .join(name);
    if dir.exists() {
        fs::remove_dir_all(&dir).unwrap();
    }
    fs::create_dir_all(&dir).unwrap();

    let input: PathBuf = [env!("CARGO_MANIFEST_DIR"), "input", &format!("{name}.json5")]
        .iter()
        .collect();
    let output = Command::new(env!("CARGO_BIN_EXE_example_problem"))
        .args(["problem", "-i"])
        .arg(input)
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));

    let mut rows = Vec::new();
    for file in fs::read_dir(dir.join("outputs").join(name)).unwrap() {
        let file = File::open(file.unwrap().path()).unwrap();
        rows.extend(StreamReader::try_new(file, None).unwrap().map(Result::unwrap));
    }
    rows.sort_by(|a, b| number(a, parameter).total_cmp(&number(b, parameter)));

    rows
}

fn number(row: &RecordBatch, name: &str) -> f64 {
    row[name].as_primitive::<Float64Type>().value(0)
}

/// Returns the elements of the S matrix of a row, row after row.
fn s_matrix(row: &RecordBatch) -> Vec<c64> {
    let elements = row["s_matrix"].as_struct()["data"].as_list::<i32>().value(0);
    let [re, im] = ["re", "im"].map(|part| elements.as_struct()[part].as_primitive::<Float64Type>().values());

    re.iter().zip(im).map(|(&re, &im)| c64::new(re, im)).collect()
}

/// Returns the spin–orbit constant of the inputs in atomic units.
fn spin_orbit_constant() -> f64 {
    au(&Scalar::new(10.0, Energy, "cm_inv"))
}

/// Returns the exact energies of the atom in `field`, in ascending order, all in atomic units.
///
/// Levels of the projections `±3/2` are linear in the field, those of `±1/2` are the eigenvalues of
/// a 2×2 matrix, in the states `m_S = ±1/2` and `m_S = ∓1/2`.
fn exact_levels(field: f64) -> Vec<f64> {
    let a = spin_orbit_constant();
    let [g_l, g_s] = [1.0, 2.00231930436092].map(|g| au(&Scalar::new(g, MagneticDipole, "mu_bohr")));

    let mut levels = Vec::new();
    for b in [field, -field] {
        levels.push(a / 2.0 + b * (g_l + g_s / 2.0));

        let diagonal = [b * g_s / 2.0, -a / 2.0 + b * (g_l - g_s / 2.0)];
        let mean = (diagonal[0] + diagonal[1]) / 2.0;
        let splitting = ((diagonal[0] - diagonal[1]).powi(2) / 4.0 + a * a / 2.0).sqrt();
        levels.extend([mean - splitting, mean + splitting]);
    }
    levels.sort_by(f64::total_cmp);

    levels
}

/// Returns the list of numbers in the column `name` of a row.
fn numbers(row: &RecordBatch, name: &str) -> Vec<f64> {
    let values = row[name].as_list::<i32>().value(0);

    values.as_primitive::<Float64Type>().values().to_vec()
}

#[test]
fn test_levels() {
    let rows = calculate("levels", "magnetic_field");
    assert_eq!(rows.len(), 41);

    for row in rows {
        let field = number(&row, "magnetic_field");
        let expected = exact_levels(field);

        let energies = numbers(&row, "energies");
        assert_eq!(energies.len(), expected.len());
        for (energy, expected) in energies.iter().zip(expected) {
            assert!(
                (energy - expected).abs() < 1e-13 * expected.abs(),
                "B = {field:e}: {energy:e}, expected {expected:e}"
            );
        }
    }
}

/// The energies are relative to the lowest level. Without a field they are 0 for the two states of
/// `J = 1/2` and `3/2 a_so` for the four of `J = 3/2`.
#[test]
fn test_excitation() {
    let rows = calculate("excitation", "magnetic_field");
    assert_eq!(rows.len(), 41);

    let a = spin_orbit_constant();
    let assert_energies = |row: &RecordBatch, expected: &[f64]| {
        let energies = numbers(row, "excitation_energies");
        assert_eq!(energies.len(), expected.len());
        for (energy, expected) in energies.iter().zip(expected) {
            assert!((energy - expected).abs() < 1e-13 * a, "{energies:?}, expected {expected:e}");
        }
    };

    assert_eq!(number(&rows[0], "magnetic_field"), 0.0);
    assert_energies(&rows[0], &[0.0, 0.0, 1.5 * a, 1.5 * a, 1.5 * a, 1.5 * a]);

    for row in &rows {
        let levels = exact_levels(number(row, "magnetic_field"));
        let expected: Vec<f64> = levels.iter().map(|level| level - levels[0]).collect();
        assert_energies(row, &expected);
    }
}

/// The potential does not couple the states of the atom, so the excited channel, open from
/// `3/2 a_so`, scatters like the entrance channel at an energy lower by `3/2 a_so`, which is 30
/// points of the grid. The tolerance is 3 times the largest difference, from different steps of the
/// propagation at the two energies.
#[test]
fn test_scattering() {
    let rows = calculate("scattering", "energy");
    assert_eq!(rows.len(), 80);
    let (closed, open) = rows.split_at(30);

    let elastic: Vec<_> = (closed.iter())
        .map(|row| match s_matrix(row)[..] {
            [s] => s,
            ref s => panic!("expected one open channel, got S = {s:?}"),
        })
        .collect();

    for (row, reference) in open.iter().zip(elastic) {
        let energy = number(row, "energy");
        let &[_, s_01, s_10, s_11] = &s_matrix(row)[..] else {
            panic!("expected two open channels at the energy {energy:e}")
        };

        assert!(s_01.norm() < 1e-14 && s_10.norm() < 1e-14, "energy = {energy:e}");
        assert!((s_11 - reference).norm() < 3e-6, "energy = {energy:e}");
    }
}
