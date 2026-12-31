//! The matrices and factors of the input, checked and converted to those of the system.

use std::collections::{
    BTreeMap,
    HashSet,
};

use anyhow::{
    Context,
    Result,
    bail,
    ensure,
};
use coupled_chan_rs::cc_system::Channels;
use coupled_chan_rs::coupled_chan::coupling::AngularBlocks;
use coupled_chan_rs::coupled_chan::multi_channel::Matrix;
use coupled_chan_rs::prelude::*;
use coupled_chan_rs::unit_systems::units_converter;
use serde::Deserialize;

/// Largest difference of the elements `(i, j)` and `(j, i)` of a symmetric matrix, relative to its
/// largest element. It allows for rounding errors of matrices calculated by another program.
const SYMMETRY_TOLERANCE: f64 = 1e-12;

/// The factors by name.
pub type Factors = BTreeMap<Box<str>, f64>;

/// The channels of one partial wave.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct ChannelBlock {
    /// partial wave
    pub l: u32,
    /// number of channels
    pub size: usize,
}

/// Returns the layout of `blocks`.
///
/// # Errors
///
/// Returns an error if there are no blocks, if a block has no channels, or if two blocks have the
/// same `l`.
pub fn channels(blocks: &[ChannelBlock]) -> Result<Channels> {
    ensure!(!blocks.is_empty(), "there are no blocks of channels");
    let mut seen = HashSet::new();
    for &ChannelBlock { l, size } in blocks {
        ensure!(seen.insert(l), "two blocks of channels with l = {l}");
        ensure!(size > 0, "the block l = {l} has no channels");
    }

    Ok(Channels::new(
        blocks.iter().map(|block| block.l).collect(),
        blocks.iter().map(|block| block.size).collect(),
    ))
}

/// Returns the number of the block with the partial wave `l`.
fn block_index(channels: &Channels, l: u32) -> Result<usize> {
    (channels.l().iter().position(|&x| x == l))
        .with_context(|| format!("no block of channels with l = {l}, there are l = {:?}", channels.l()))
}

/// The elements of a matrix.
#[derive(Clone, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
#[schemars(deny_unknown_fields)]
pub enum MatrixInput {
    /// rows of the matrix
    Rows(Vec<Vec<f64>>),
    /// diagonal of a square matrix, whose other elements are zero
    Diagonal { diagonal: Vec<f64> },
}

impl MatrixInput {
    /// Returns the matrix of the shape `nrows × ncols`, or an error if it has another shape.
    fn matrix(&self, nrows: usize, ncols: usize) -> Result<Matrix> {
        match self {
            Self::Rows(rows) => {
                ensure!(rows.len() == nrows, "the matrix has {} rows, expected {nrows}", rows.len());
                for (i, row) in rows.iter().enumerate() {
                    ensure!(
                        row.len() == ncols,
                        "row {i} of the matrix has {} elements, expected {ncols}",
                        row.len()
                    );
                }

                Ok(Matrix::from_fn(nrows, ncols, |i, j| rows[i][j]))
            }
            Self::Diagonal { diagonal } => {
                ensure!(nrows == ncols, "a {nrows} × {ncols} matrix cannot be given by its diagonal");
                ensure!(
                    diagonal.len() == nrows,
                    "the diagonal has {} elements, expected {nrows}",
                    diagonal.len()
                );

                Ok(Matrix::from_fn(nrows, ncols, |i, j| if i == j { diagonal[i] } else { 0.0 }))
            }
        }
    }

    /// Returns the symmetric matrix of the size `size`, or an error if it is not symmetric or has
    /// another shape.
    fn symmetric_matrix(&self, size: usize) -> Result<Matrix> {
        let matrix = self.matrix(size, size)?;

        let tolerance = SYMMETRY_TOLERANCE * matrix.norm_max();
        for i in 0..size {
            for j in 0..i {
                let (lower, upper) = (matrix[(i, j)], matrix[(j, i)]);
                ensure!(
                    (lower - upper).abs() <= tolerance,
                    "the matrix is not symmetric: element ({i}, {j}) is {lower}, ({j}, {i}) is {upper}"
                );
            }
        }

        Ok(matrix)
    }
}

/// The matrix of a Hamiltonian term in the channels of one partial wave.
#[derive(Clone, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct HamiltonianBlock {
    /// partial wave
    pub l: u32,
    /// symmetric matrix without a unit
    pub matrix: MatrixInput,
}

/// A term of the Hamiltonian of the separated particles, `unit` times the product of `factors`
/// times a matrix that is diagonal in `l`.
#[derive(Clone, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct HamiltonianTerm {
    /// name of the term
    pub name: Box<str>,
    /// unit of energy of the matrix multiplied by the factors
    pub unit: Box<str>,
    /// names of the factors that multiply the matrix, none if absent; a factor given twice is
    /// squared
    #[serde(default)]
    pub factors: Vec<Box<str>>,
    /// matrices of the partial waves, zero for those not given
    pub blocks: Vec<HamiltonianBlock>,
}

impl HamiltonianTerm {
    /// Returns the matrices of the term in all blocks of `channels`.
    ///
    /// # Errors
    ///
    /// Returns an error if a block is given twice or is not one of `channels`, or if its matrix is
    /// not symmetric or has a wrong size.
    pub fn angular_blocks(&self, channels: &Channels) -> Result<AngularBlocks> {
        let mut angular_blocks = channels.zero_blocks();

        let mut seen = HashSet::new();
        for HamiltonianBlock { l, matrix } in &self.blocks {
            ensure!(seen.insert(l), "the block l = {l} is given twice");
            let index = block_index(channels, *l)?;
            angular_blocks.blocks[index] = matrix
                .symmetric_matrix(channels.sizes()[index])
                .with_context(|| format!("block l = {l}"))?;
        }

        Ok(angular_blocks)
    }

    /// Returns the unit of the term times the product of its factors, in atomic units.
    ///
    /// # Errors
    ///
    /// Returns an error if the unit is not one of energy or if a factor is not in `factors`.
    pub fn factor(&self, factors: &Factors) -> Result<f64> {
        let mut product = units_converter().try_scalar_value(&Scalar::new(1.0, Energy, &self.unit))?;
        for name in &self.factors {
            let Some(factor) = factors.get(name) else {
                bail!("no factor {name}, there are {:?}", factors.keys());
            };
            product *= factor;
        }

        Ok(product)
    }
}

/// The matrix of a potential between the channels of two partial waves.
#[derive(Clone, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct InteractionBlock {
    /// partial waves of the rows and of the columns; the matrix with both exchanged is the
    /// transposed one and is not given
    pub l: [u32; 2],
    /// matrix without a unit, symmetric if both partial waves are equal
    pub matrix: MatrixInput,
}

/// A potential times a matrix.
#[derive(Clone, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct InteractionTerm {
    /// name of the term
    pub name: Box<str>,
    /// potential curve
    pub potential: Interactions,
    /// matrices between the partial waves, zero for those not given
    pub blocks: Vec<InteractionBlock>,
}

impl InteractionTerm {
    /// Returns the matrix of the term in all channels, in the order of the blocks of `channels`.
    ///
    /// # Errors
    ///
    /// Returns an error if a block or its transposed one is given twice, if it is not between
    /// blocks of `channels`, if its matrix has a wrong shape, or if a block between equal partial
    /// waves is not symmetric.
    pub fn masking(&self, channels: &Channels) -> Result<Matrix> {
        let sizes = channels.sizes();
        let mut masking = Matrix::zeros(channels.size(), channels.size());

        let mut seen = HashSet::new();
        for InteractionBlock { l: [bra, ket], matrix } in &self.blocks {
            ensure!(
                seen.insert((bra.min(ket), bra.max(ket))),
                "the block l = [{bra}, {ket}] is given twice, or together with its transposed one"
            );
            let (row, column) = (block_index(channels, *bra)?, block_index(channels, *ket)?);
            let block = if row == column {
                matrix.symmetric_matrix(sizes[row])
            } else {
                matrix.matrix(sizes[row], sizes[column])
            }
            .with_context(|| format!("block l = [{bra}, {ket}]"))?;

            let first_row: usize = sizes[..row].iter().sum();
            let first_column: usize = sizes[..column].iter().sum();
            for i in 0..block.nrows() {
                for j in 0..block.ncols() {
                    masking[(first_row + i, first_column + j)] = block[(i, j)];
                    if row != column {
                        masking[(first_column + j, first_row + i)] = block[(i, j)];
                    }
                }
            }
        }

        Ok(masking)
    }
}
