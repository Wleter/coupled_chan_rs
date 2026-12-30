# Example problem

A project that defines its own coupled-channel problem with the library `coupled_chan_rs` and runs it with the command
line program of `coupled_chan_cli`. Copy this directory to start your own project, see [below](#your-own-project).

The problem is an atom with fine structure (`L = 1`, `S = 1/2`) and an atom without internal structure in a magnetic
field, with an isotropic potential between them.

| File | Content |
|------|---------|
| `src/problem.rs` | The problem in steps: inputs and which of them can be scanned, states and operators, Hamiltonian, modifiers, calculations; tests against exact energies |
| `src/excitation.rs` | A calculation of this project in steps: input, result, calculation, scannable values; added to the standard calculations in `src/problem.rs` |
| `src/main.rs` | The program, with the list of its problems |
| `input/boron_helium.json5` | Basis and parameters, shared by the inputs below as `defaults` |
| `input/levels.json5` | Energy levels of the atom over the magnetic field |
| `input/excitation.json5` | Energies of the atom relative to its ground state over the magnetic field, with the calculation of this project |
| `input/scattering.json5` | S matrix over the collision energy |
| `tests/inputs.rs` | Runs the inputs and checks the results against exact ones |
| `Cargo.toml` | Dependencies |

## Running

Run the commands in this directory, as the paths in `save_filepath` are relative to it. The first
build takes a few minutes, the calculations less than a second.

    cargo test
    cargo run -- problem -i input/levels.json5
    cargo run -- problem -i input/excitation.json5
    cargo run -- problem -i input/scattering.json5

Each calculation writes the dataset `outputs/<name>`. Running it again adds a file to the dataset, with `--resume`
only for points without results. After changing anything but the grid, add `--replace` to remove the files of earlier
runs. The Python package `coupled_chan_py` of the
repository reads the datasets:

    from cc_analysis.dataset import read

    levels = read("outputs/levels")
    levels.plot("energies", "magnetic_field")

Two more commands list the problems of the program, and write the JSON schema of an input file, which describes all
calculations with their parameters and lets an editor check and complete the file:

    cargo run -- available-problems
    cargo run -- scheme -p "atom with fine structure" -s scheme.json

## Your own project

A copy outside this repository needs two changes. Build settings are not taken from the libraries, so it needs its own.

1. `Cargo.toml`: the name of the package, the repository instead of the two paths, and optimisation of the dev profile.
   Without it the calculations of `cargo run` and `cargo test` are 30–70 times slower.
   The default features of `coupled_chan_cli` are the problems of the repository, which your program does not need.

       [dependencies]
       coupled_chan_rs = { git = "https://github.com/wleter/coupled_chan_rs" }
       coupled_chan_cli = { git = "https://github.com/wleter/coupled_chan_rs", default-features = false }

       [profile.dev]
       opt-level = 3

2. A new file `.cargo/config.toml`, so that the matrix operations use the widest vector instructions of the processor.
   Compile the program on the computer that runs it.

       [build]
       rustflags = ["-C", "target-cpu=native"]

Then define your problem:

1. In `src/problem.rs` follow the steps of the file:
   - the fields of the basis recipe and of the parameters, with `#[parameter(scan)]` on each one you want to scan, `NAME`
     and `DESCRIPTION`;
   - the factors of the states and an operator for each term, checked by a test against energies you know;
   - `build`: the selected states, then one `asymptotic_term` for each term of the separated atoms and one `radial_term`
     for each potential;
   - the modifiers that do more than set a field, if there are any, e.g. the scaling of a potential;
   - `calculations`, the standard ones and those you add. If the standard ones are enough, delete this function with
     `src/excitation.rs`, its input and its test.
2. For a calculation of your own follow the steps of `src/excitation.rs`, then insert it in `calculations` under the name
   that selects it in an input file. The documentation of `SingleCalc` in `coupled_chan_rs::cc_calculations` lists the
   same steps.
3. In `input/` change `problem_name`, `basis_recipe` and `parameters`.
4. In `tests/inputs.rs` replace the checks with those of your problem, and the name of the package in
   `CARGO_BIN_EXE_example_problem`.

More problems go to files of their own and are added in `src/main.rs`. Structures of atoms and molecules that already
exist, with their operators, are in `coupled_chan_rs::atomic_systems`. An example of a potential that couples the
channels is `spin_projector` of its `diatom` module.
