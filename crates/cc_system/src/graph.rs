//! Problem systems on an [`incremental_graph`] graph.
//!
//! Problem parameters and basis recipes become graph inputs through [`GraphParameters`], so the
//! graph tracks which derived values depend on which of them. A problem adds nodes for its basis,
//! its operator matrices and their factors, and registers them as Hamiltonian terms with a
//! [`SystemBuilder`]; the resulting [`System`] computes the asymptotic Hamiltonian, the radial
//! coupling and the reduced mass on request and recomputes only what changed inputs affect.

mod parameters;
mod system;

pub use incremental_graph::{
    Graph,
    GraphBuilder,
    Input,
    Node,
    derived,
};
pub use parameters::GraphParameters;
pub use system::{
    AsymptoticTerm,
    Channels,
    RadialTerm,
    System,
    SystemBuilder,
    SystemInputs,
};
