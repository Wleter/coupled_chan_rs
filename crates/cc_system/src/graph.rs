//! Problem systems on an [`incremental_graph`] graph.
//!
//! Problem parameters and basis recipes become graph inputs through [`GraphParameters`], so the
//! graph tracks which derived values depend on which of them.

mod parameters;

pub use incremental_graph::{
    GraphBuilder,
    Input,
    derived,
};
pub use parameters::GraphParameters;
