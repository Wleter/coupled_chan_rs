pub mod merge;
pub mod problem;
pub mod scheme;

use anyhow::Result;
use cc_calculations::AvailableProblems;
use clap::Parser;
use hilbert_space::faer::{
    Par,
    set_global_parallelism,
};

use crate::problem::ProblemArgs;
use crate::scheme::SchemeArgs;

#[derive(Parser, Debug)]
#[command(
    version,
    about = "CLI for coupled_chan package",
    long_about = "CLI for coupled_chan package solving coupled channel equation given input and problem source"
)]
pub struct CoupledChanCli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(clap::Subcommand, Debug)]
enum Commands {
    Problem(ProblemArgs),
    AvailableProblems,
    Scheme(SchemeArgs),
}

impl CoupledChanCli {
    pub fn parse() -> Self {
        <Self as Parser>::parse()
    }

    /// Executes the command with the given `problems`.
    ///
    /// Sets the global parallelism of `faer` to sequential for the whole process. Starting threads
    /// costs more than it gains for matrices of up to a few hundred channels, and the calculations
    /// are already distributed over threads by the grid of a parameter dependence.
    pub fn execute(self, problems: AvailableProblems) -> Result<()> {
        set_global_parallelism(Par::Seq);

        match self.command {
            Commands::Problem(problem_args) => problem_args.run_problems(problems),
            Commands::AvailableProblems => {
                println!("available problems are: {:?}", problems.problems().collect::<Vec<&str>>());

                Ok(())
            }
            Commands::Scheme(scheme_args) => scheme_args.generate_scheme(problems),
        }
    }
}

/// Returns the problems of the enabled features.
///
/// Each crate of problems has a feature of the same name, all enabled by default:
/// `custom_problem` and `molecule_shielding` (with two problems each), `diatom_in_b_field`,
/// `rotor_atom_in_b_field` and `single_channel_problem`. Without any of them the result is empty. A
/// program with problems of its own can add them to the result, or disable the default features and
/// start from [`AvailableProblems::default`].
pub fn available_problems() -> AvailableProblems {
    // not mutated without features of problems
    #[allow(unused_mut)]
    let mut problems = AvailableProblems::default();
    #[cfg(feature = "custom_problem")]
    problems
        .insert(custom_problem::CustomProblem)
        .insert(custom_problem::single_l::CustomSingleLProblem);
    #[cfg(feature = "diatom_in_b_field")]
    problems.insert(diatom_in_b_field::DiatomInBFieldProblem);
    #[cfg(feature = "molecule_shielding")]
    problems
        .insert(molecule_shielding::MoleculeShieldingProblem)
        .insert(molecule_shielding::microwave::MicrowaveShieldingProblem);
    #[cfg(feature = "rotor_atom_in_b_field")]
    problems.insert(rotor_atom_in_b_field::RotorAtomInBFieldProblem);
    #[cfg(feature = "single_channel_problem")]
    problems.insert(single_channel_problem::SingleChanProblem);

    problems
}

#[cfg(test)]
mod tests {
    use hilbert_space::faer::get_global_parallelism;

    use super::*;

    /// Regression: matrix operations outside the propagation steps ran on all threads, which made
    /// the creation of a propagator slower than its propagation.
    #[test]
    fn test_execute_sequential_matrix_operations() {
        let cli = CoupledChanCli::try_parse_from(["coupled_chan_cli", "available-problems"]).unwrap();
        cli.execute(available_problems()).unwrap();

        assert!(matches!(get_global_parallelism(), Par::Seq));
    }
}
