pub mod diatom_in_b_field;
pub mod molecule_shielding;
pub mod rotor_atom_in_b_field;
pub mod single_chan;

use cc_calculations::AvailableProblems;

use crate::problems::diatom_in_b_field::DiatomInBFieldProblem;
use crate::problems::molecule_shielding::MoleculeShieldingProblem;
use crate::problems::rotor_atom_in_b_field::RotorAtomInBFieldProblem;
use crate::problems::single_chan::SingleChanProblem;

pub fn available_problems() -> AvailableProblems {
    let mut problems = AvailableProblems::default();
    problems.insert(DiatomInBFieldProblem);
    problems.insert(MoleculeShieldingProblem);
    problems.insert(RotorAtomInBFieldProblem);
    problems.insert(SingleChanProblem);

    problems
}
