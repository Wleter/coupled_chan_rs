pub use cc_derive::Parameters;
use incremental_graph::{
    Graph,
    GraphBuilder,
};

/// A set of values that become inputs of a graph.
///
/// [`add_inputs`](Parameters::add_inputs) moves each value into a new input of a
/// [`GraphBuilder`] and returns the handles as [`Inputs`](Parameters::Inputs), through which
/// derived nodes read the values and callers change them on the built graph.
/// [`read_inputs`](Parameters::read_inputs) returns the values that the inputs have then.
///
/// The derive macro implements this for a struct with named fields and generates `<Name>Inputs`,
/// a struct with the same field names: an [`Input<T>`](incremental_graph::Input) for a field of
/// type `T`, and the nested `Inputs` for a field marked `#[parameter(nested)]`, whose type
/// implements `Parameters` itself. The types of the other fields have to be `Clone`, `PartialEq`,
/// `Send` and `Sync`.
///
/// # Examples
///
/// ```
/// use cc_system::{
///     GraphBuilder,
///     Parameters,
///     derived,
/// };
///
/// #[derive(Parameters)]
/// struct Atom {
///     g_factor: f64,
///     spin: u32,
/// }
///
/// #[derive(Parameters)]
/// struct Params {
///     b_field: f64,
///     #[parameter(nested)]
///     atom: Atom,
/// }
///
/// let params = Params {
///     b_field: 10.0,
///     atom: Atom {
///         g_factor: 2.0,
///         spin: 1,
///     },
/// };
///
/// let mut builder = GraphBuilder::new();
/// let inputs: ParamsInputs = params.add_inputs(&mut builder);
/// let g_factor = inputs.atom.g_factor;
/// let b_field = inputs.b_field;
/// let zeeman = derived!(builder, |g_factor, b_field| *g_factor * *b_field);
/// let mut graph = builder.build();
///
/// assert_eq!(*graph.get(zeeman), 20.0);
/// graph.set(inputs.b_field, 5.0);
/// assert_eq!(*graph.get(zeeman), 10.0);
///
/// let params = Params::read_inputs(inputs, &mut graph);
/// assert_eq!(params.b_field, 5.0);
/// assert_eq!(params.atom.g_factor, 2.0);
/// ```
pub trait Parameters: Sized {
    /// Handles of the inputs created by [`add_inputs`](Parameters::add_inputs).
    type Inputs: Copy + Send + Sync + 'static;

    /// Moves the values into new inputs of `builder` and returns their handles.
    fn add_inputs(self, builder: &mut GraphBuilder) -> Self::Inputs;

    /// Returns copies of the current values of `inputs`, which are inputs of `graph`.
    fn read_inputs(inputs: Self::Inputs, graph: &mut Graph) -> Self;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq, Parameters)]
    struct AtomParams {
        name: String,
        g_e: f64,
    }

    #[derive(Debug, PartialEq, Parameters)]
    struct Params {
        b_field: f64,
        #[parameter(nested)]
        atom_a: AtomParams,
        e_field: Option<f64>,
        #[parameter(nested)]
        atom_b: AtomParams,
    }

    fn params() -> Params {
        Params {
            b_field: 100.,
            atom_a: AtomParams {
                name: "Li".into(),
                g_e: -2.0,
            },
            e_field: None,
            atom_b: AtomParams {
                name: "Na".into(),
                g_e: -2.002,
            },
        }
    }

    #[test]
    fn test_parameters_derive() {
        let mut builder = GraphBuilder::new();
        let inputs = params().add_inputs(&mut builder);
        let mut graph = builder.build();

        assert_eq!(*graph.get(inputs.b_field), 100.0);
        assert_eq!(*graph.get(inputs.e_field), None);
        assert_eq!(*graph.get(inputs.atom_a.name), "Li");
        assert_eq!(*graph.get(inputs.atom_a.g_e), -2.0);
        assert_eq!(*graph.get(inputs.atom_b.name), "Na");
        assert_eq!(*graph.get(inputs.atom_b.g_e), -2.002);

        graph.set(inputs.atom_b.g_e, -2.5);
        graph.set(inputs.e_field, Some(1.0));

        assert_eq!(*graph.get(inputs.b_field), 100.0);
        assert_eq!(*graph.get(inputs.e_field), Some(1.0));
        assert_eq!(*graph.get(inputs.atom_a.g_e), -2.0);
        assert_eq!(*graph.get(inputs.atom_b.g_e), -2.5);
        assert_eq!(*graph.get(inputs.atom_b.name), "Na");
    }

    #[test]
    fn test_read_inputs() {
        let mut builder = GraphBuilder::new();
        let inputs = params().add_inputs(&mut builder);
        let mut graph = builder.build();
        assert_eq!(Params::read_inputs(inputs, &mut graph), params());

        graph.set(inputs.e_field, Some(1.0));
        graph.set(inputs.atom_b.g_e, -2.5);

        let mut expected = params();
        expected.e_field = Some(1.0);
        expected.atom_b.g_e = -2.5;
        assert_eq!(Params::read_inputs(inputs, &mut graph), expected);
    }
}
