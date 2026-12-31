# RM-15: custom problem, a system written in the input file

Goal: calculate a system given only by its matrices, without writing Rust: blocks of channels by `l`, terms of the
asymptotic Hamiltonian and potentials with their coupling matrices. Status: done; matrices from numpy files are RM-16.

`W(r)` comes from `H = Σ unit · (product of factors) · blocks` (constant, diagonal in `l`) `+ Σ V(r) · matrix` (any `l`, `l'`)
`+ l(l + 1) / 2μr²` (added by the program). New crate `problems/custom_problem`, name `custom`.

## Input

    problem_name: "custom",
    basis_recipe: { blocks: [{ l: 0, size: 2 }, { l: 2, size: 1 }] },
    parameters: {
      red_mass: [3, "u"],
      factors: { b_field: 100 },
      hamiltonian: [
        { name: "hyperfine", unit: "MHz", blocks: [{ l: 0, matrix: [[0, 5], [5, 100]] }, { l: 2, matrix: [[0]] }] },
        { name: "zeeman", unit: "MHz", factors: ["b_field"], blocks: [{ l: 0, matrix: { diagonal: [1.4, -1.4] } }, { l: 2, matrix: [[1.4]] }] },
      ],
      interactions: [
        { name: "singlet", potential: { lennard_jones: { ... } }, blocks: [
          { l: [0, 0], matrix: { diagonal: [1, 0.5] } },
          { l: [0, 2], matrix: [[0.1], [0.2]] },
        ] },
      ],
      scalings: { singlet: { full: 0.99 } },
    }

- A matrix is a list of rows or `{ diagonal: [...] }`. Blocks not given are zero.
- `l: [bra, ket]` has the rows of block `bra` and the columns of `ket`; the transposed block is filled in, giving both is an error.
- Every `l` once: all channels of one `l` are one block, so blocks are referred to by `l`.
- `factors` are named numbers without a unit. A term lists those that multiply its matrix (none if absent, one given twice is
  squared) and has the `unit` of energy of the product. Factors that no term uses are allowed.
- Potentials are `Interactions`, scalings are `PecScaling`, as in `single channel`.

## Checks (`Problem::validate`, errors that name the term and the block)

Sizes, symmetry (1e-12 of the largest element), unique `l` and names, blocks of an unknown `l`, `factors`/`scalings` of an
unknown name, units of energy. `validate` runs the conversions of `build` (`input.rs`), which panics with the same errors.

## Scans

`red_mass`; `factor`: any factor, `{ name: "b_field", value: 100 }` -> column `factor[b_field]`; `potential_scaling`:
`{ interaction: "singlet", scaling: 0.99, scaling_type: "full" }` -> `potential_scaling[singlet]`. All also in bound-state searches,
`factor` also for levels. `l` and sizes are not scanned.

Calculations: `standard_calculations`. Channels of `custom` have no names: entrance by index, `g` needed for cross sections (PY-1), no
differential cross sections (CC-5).

## Subtasks

1. `cc_system::Channels::new(l, sizes)`; crate with the input, checks, `build`, scan of `red_mass`; tests:
   analytic two-channel levels, maskings in the full basis, every check — done.
2. `factor` and `potential_scaling` — done.
3. Both problems — done:
   - `custom single l` (below);
   - feature in the CLI, schemas, `example_inputs/custom`, README; tests in `li2.rs`: matrices of 6Li2 written by `hamiltonian terms`, equal
     levels and S matrix for both problems and for a scan of `l`.
4. Matrices from numpy files (`.npy`) as an alternative to lists in the input — moved to the roadmap as RM-16 (idea).

## `custom single l` (`src/single_l.rs`)

Wanted by the author for matrices that are the same for every `l`: a problem of its own (2026-12-31), with basis `{ l, size }` and one `matrix`
per term, without blocks. `l` is scannable. The Hamiltonian of the separated particles is diagonalised once, not per `l`, with the sign
convention of `signed_eigenvectors`, and given as `ChannelStates` named `l`, `state` (number by energy). So signs and mixtures of
degenerate states agree for all `l` (differential cross sections), and names give the weight `2l + 1`, so `g` is not needed.
The particles are distinguishable. In a scan of a factor, `state` follows the order of energies through crossings.

## Decisions of the author

1. Factors are numbers without units, and the term has the unit after the multiplication. Less safe than factors with units, but
   the problem is for quick prototyping, so simple input comes first.
2. An unknown name in a bound-state search, which `validate` does not see, panics with a message that lists the names (also in grids). All factors
   are scannable by name.
3. Numpy matrices as input: later, RM-16.
