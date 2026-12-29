//! The command line program that runs the problem of this project from input files.

mod excitation;
mod problem;

use anyhow::Result;
use coupled_chan_cli::CoupledChanCli;
use coupled_chan_rs::cc_calculations::AvailableProblems;

use crate::problem::FineStructureProblem;

fn main() -> Result<()> {
    // the problems that an input file can select by `problem_name`
    let mut problems = AvailableProblems::default();
    problems.insert(FineStructureProblem);

    CoupledChanCli::parse().execute(problems)
}
