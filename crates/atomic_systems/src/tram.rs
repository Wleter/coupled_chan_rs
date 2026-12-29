//! Total rotational angular momentum (TRAM) states `|(n l) N M_N⟩` of a rotor with rotation `n`
//! and an atom with orbital angular momentum `l` around it.

use serde::Deserialize;
use spin_algebra::{
    SpinPair,
    SpinPairMag,
    get_spin_pair_basis,
    spin,
};

use crate::Parity;

/// The coupled rotation `|(n l) N M_N⟩`.
pub type AngularCoupled = SpinPair<u32, u32>;

/// Recipe for the total rotational angular momentum states of a rotor and an atom.
#[derive(Clone, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct TRAMRecipe {
    /// largest rotational quantum number `n` of the rotor
    pub n_max: u32,
    /// largest orbital angular momentum `l`, all that can give `n_tot` if absent
    #[serde(default)]
    pub l_max: Option<u32>,
    /// total rotational angular momenta `N` of the states
    pub n_tot: TotalRotationRecipe,

    /// parity `(-1)^(n + l)` of the states, by default even
    #[serde(default)]
    pub parity: Parity,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(deny_unknown_fields)]
pub enum TotalRotationRecipe {
    /// Single rotational value |N 0>
    Single(u32),
    /// Single rotational value |N M_N>
    SingleWithProjection(u32, i32),
    /// Single rotational value |N M_N> with all projections
    SingleWithProjections(u32),
    /// rotational basis from |0 0> up to |N 0>
    UpTo(u32),
    /// rotational basis from |0 0> up to |N M_N> with all projections
    UpToAllProjections(u32),
}

impl TotalRotationRecipe {
    /// Returns the largest total rotation `N` of the recipe.
    pub fn max_value(&self) -> u32 {
        match *self {
            TotalRotationRecipe::Single(n) => n,
            TotalRotationRecipe::SingleWithProjection(n, _) => n,
            TotalRotationRecipe::SingleWithProjections(n) => n,
            TotalRotationRecipe::UpTo(n) => n,
            TotalRotationRecipe::UpToAllProjections(n) => n,
        }
    }
}

impl TRAMRecipe {
    /// Returns the states `|(n l) N M_N⟩` of the recipe, ordered by `l`, then `n`, then `N` and
    /// `M_N`.
    pub fn basis(&self) -> Vec<AngularCoupled> {
        let mut basis = vec![];

        let n_tot_max = self.n_tot.max_value();
        let l_max = match self.l_max {
            Some(l_max) => l_max,
            None => self.n_max + n_tot_max,
        };

        for l in 0..=l_max {
            let n_min = l.saturating_sub(n_tot_max);
            let n_max = (l + n_tot_max).min(self.n_max);
            for n in n_min..=n_max {
                match self.parity {
                    Parity::All => (),
                    Parity::Even => {
                        if (n + l) & 1 == 1 {
                            continue;
                        }
                    }
                    Parity::Odd => {
                        if (n + l) & 1 == 0 {
                            continue;
                        }
                    }
                }
                let n_tot_min = u32::abs_diff(l, n);
                let n_tot_max = (l + n).min(n_tot_max);

                match self.n_tot {
                    TotalRotationRecipe::Single(n_tot) => {
                        if (n_tot_min..=n_tot_max).contains(&n_tot) {
                            basis.extend([spin!((n, l), n_tot, 0)])
                        }
                    }
                    TotalRotationRecipe::SingleWithProjection(n_tot, m_n) => {
                        if (n_tot_min..=n_tot_max).contains(&n_tot) {
                            basis.extend([spin!((n, l), n_tot, m_n)])
                        }
                    }
                    TotalRotationRecipe::SingleWithProjections(n_tot) => {
                        if (n_tot_min..=n_tot_max).contains(&n_tot) {
                            basis.extend(get_spin_pair_basis(vec![spin!((n, l), n_tot.into())]))
                        }
                    }
                    TotalRotationRecipe::UpTo(_) => {
                        basis.extend((n_tot_min..=n_tot_max).map(|n_tot| spin!((n, l), n_tot, 0)));
                    }
                    TotalRotationRecipe::UpToAllProjections(_) => {
                        let b: Vec<SpinPairMag<u32, u32>> =
                            (n_tot_min..=n_tot_max).map(|n_tot| spin!((n, l), n_tot.into())).collect();

                        basis.extend(get_spin_pair_basis(b))
                    }
                }
            }
        }

        basis
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn recipe(n_tot: TotalRotationRecipe, parity: Parity) -> TRAMRecipe {
        TRAMRecipe {
            n_max: 1,
            l_max: None,
            n_tot,
            parity,
        }
    }

    #[test]
    fn test_single() {
        let basis = recipe(TotalRotationRecipe::Single(0), Parity::Even).basis();

        assert_eq!(basis, vec![spin!((0, 0), 0, 0), spin!((1, 1), 0, 0)]);
    }

    #[test]
    fn test_single_with_projection() {
        let basis = recipe(TotalRotationRecipe::SingleWithProjection(1, -1), Parity::Odd).basis();

        assert_eq!(basis, vec![spin!((1, 0), 1, -1), spin!((0, 1), 1, -1), spin!((1, 2), 1, -1)]);
    }

    #[test]
    fn test_single_with_projections() {
        let basis = recipe(TotalRotationRecipe::SingleWithProjections(1), Parity::Odd).basis();

        let expected: Vec<AngularCoupled> = [(1, 0), (0, 1), (1, 2)]
            .into_iter()
            .flat_map(|(n, l)| (-1..=1).map(move |m| spin!((n, l), 1, m)))
            .collect();
        assert_eq!(basis, expected);
    }

    #[test]
    fn test_up_to() {
        let basis = recipe(TotalRotationRecipe::UpTo(1), Parity::Even).basis();

        assert_eq!(basis, vec![spin!((0, 0), 0, 0), spin!((1, 1), 0, 0), spin!((1, 1), 1, 0)]);
    }

    /// `l ≤ n_max + N_max = 2`; `(n l)` pairs (0 0), (1 0), (0 1), (1 1), (1 2) with `N ≤ 1`
    /// give 1 + 3 + 3 + 4 + 3 states.
    #[test]
    fn test_up_to_all_projections() {
        let basis = recipe(TotalRotationRecipe::UpToAllProjections(1), Parity::All).basis();

        assert_eq!(basis.len(), 14);
        assert_eq!(basis[0], spin!((0, 0), 0, 0));
        assert_eq!(basis[1], spin!((1, 0), 1, -1));
        assert_eq!(basis[13], spin!((1, 2), 1, 1));
    }
}
