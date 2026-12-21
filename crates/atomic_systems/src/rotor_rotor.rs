use hilbert_space::factor_space::FactorId;
use spin_algebra::angular::Angular;

use crate::rotor::Rotor;

pub struct RotorRotor {
    pub rot_a: Rotor,
    pub rot_b: Rotor,
    pub l: FactorId<Angular>,
}

impl RotorRotor {}
