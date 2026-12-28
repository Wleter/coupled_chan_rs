---
name: shared-vocabulary
description: What the author of coupled_chan_rs means by words such as "simple", "complex" and "simplify". Use this whenever the author uses one of these words or a close one ("easier", "chaotic", "hard to follow", "clean up"), and before proposing, planning or judging a simplification, refactor or API design in this workspace.
---

# Shared vocabulary

Words the author and Claude have understood differently, with the author's meaning. Use them in this
meaning in plans, code reviews and replies. If a request depends on a word that can be read in two
ways and is not here, ask, then add the agreed meaning.

## Simple

I know what steps I have to make to get what I want.

- The steps are one-dimensional: each one follows from the previous ones.
- Every step gives something I can name and look at, e.g. the eigenstates of atom `a`.
- Simple code can be long. Boilerplate is fine as long as it is logical.

## Complex

I cannot tell what the next step is, or why it is there. The word "chaotic" means the same.

- Something appears that does not follow from what I want, e.g. overlaps when I only want to name
  channels.
- Several steps are done at once, so none of them can be seen on its own.
- I have to learn a new concept or type before I can do something that is easy to say in words.

Complex does not mean long, nor mathematically advanced.

## Simplifying

Changing the code so that the steps to get what I want are fewer to understand, in order, and visible.

- Start from what the user of the code wants, write the steps in words, agree on them, then write the
  code so that it reads as those steps.
- It has to help problems one might want to implement, not only the one that already exists.
- It is not: fewer lines, moving code into a library, making it more general, or hiding steps in a
  macro or a builder. These can come with a simplification, but are never the reason for it.

Example, named channels of atom + atom:

- Complex: a function that calculates every element of the channels from overlaps, with the names and
  the exchange symmetry in the same loop.
- Simple: diagonalise atom `a` and atom `b`, name their states, take the products, transform them to the
  basis `S, I, l`.
