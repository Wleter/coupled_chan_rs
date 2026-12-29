use proc_macro::TokenStream;
use proc_macro_crate::{
    FoundCrate,
    crate_name,
};
use quote::{
    format_ident,
    quote,
    quote_spanned,
};
use syn::ext::IdentExt;
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;
use syn::{
    Data,
    DeriveInput,
    Expr,
    Fields,
    LitStr,
    Token,
    parse_macro_input,
    token,
};

/// The crate that re-exports `cc_system` and `cc_calculations` as modules of the same names.
const FACADE: &str = "coupled_chan_rs";

/// Derives `cc_system::Parameters`.
///
/// For a struct `Name` with named fields, generates a struct `NameInputs` with the same
/// visibility holding one graph handle per field: an `Input<T>` for a field of type `T`, or
/// `<T as Parameters>::Inputs` for a field marked `#[parameter(nested)]`. Field types other
/// than nested ones must be `Clone`, to be read back, and satisfy the bounds of
/// `GraphBuilder::input`. The keys `scan` and `name` of the attribute are for [`derive@Scan`] and
/// have no effect here, except that misuse is an error.
///
/// The deriving crate has to depend on `cc_system` or on `coupled_chan_rs`, which re-exports it.
#[proc_macro_derive(Parameters, attributes(parameter))]
pub fn derive_parameters(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);

    match expand_parameters(&input) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.into_compile_error().into(),
    }
}

fn expand_parameters(input: &DeriveInput) -> syn::Result<proc_macro2::TokenStream> {
    let cc_path = crate_path("cc_system", input)?;
    let name = &input.ident;
    let vis = &input.vis;
    let inputs_name = format_ident!("{name}Inputs");
    let fields = named_fields(input, "Parameters")?;

    if !input.generics.params.is_empty() {
        return Err(syn::Error::new_spanned(
            &input.generics,
            "Parameters cannot be derived for generic structs",
        ));
    }

    let mut input_fields = Vec::new();
    let mut input_values = Vec::new();
    let mut read_values = Vec::new();

    for field in fields {
        let ident = field.ident.as_ref().unwrap();
        let ty = &field.ty;

        if parameter_kind(field)? == ParameterKind::Nested {
            input_fields.push(quote! {
                #vis #ident: <#ty as #cc_path::Parameters>::Inputs
            });
            input_values.push(quote_spanned! {ty.span()=>
                #ident: #cc_path::Parameters::add_inputs(self.#ident, builder)
            });
            read_values.push(quote_spanned! {ty.span()=>
                #ident: <#ty as #cc_path::Parameters>::read_inputs(inputs.#ident, graph)
            });
        } else {
            input_fields.push(quote! {
                #vis #ident: #cc_path::Input<#ty>
            });
            // Spanned at the field type, so an unsatisfied bound of `GraphBuilder::input` or
            // `Clone` points at the field.
            input_values.push(quote_spanned! {ty.span()=>
                #ident: builder.input(self.#ident)
            });
            read_values.push(quote_spanned! {ty.span()=>
                #ident: ::std::sync::Arc::<#ty>::unwrap_or_clone(graph.get(inputs.#ident))
            });
        }
    }

    let doc = format!("Graph input handles of the fields of [`{name}`].");

    Ok(quote! {
        #[doc = #doc]
        #[derive(Clone, Copy, Debug)]
        #vis struct #inputs_name {
            #(#input_fields,)*
        }

        impl #cc_path::Parameters for #name {
            type Inputs = #inputs_name;

            fn add_inputs(self, builder: &mut #cc_path::GraphBuilder) -> Self::Inputs {
                #inputs_name {
                    #(#input_values,)*
                }
            }

            fn read_inputs(inputs: Self::Inputs, graph: &mut #cc_path::Graph) -> Self {
                Self {
                    #(#read_values,)*
                }
            }
        }
    })
}

/// Derives `cc_calculations::Scan`.
///
/// Reads the same `parameter` attribute as [`derive@Parameters`], which has to be derived as well.
/// The modifier of a field marked with `scan` sets its input, so the field type must satisfy the
/// bounds of `ModifierRecipe::set_input`.
///
/// The deriving crate has to depend on `cc_calculations` or on `coupled_chan_rs`, which re-exports
/// it.
#[proc_macro_derive(Scan, attributes(parameter))]
pub fn derive_scan(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);

    match expand_scan(&input) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.into_compile_error().into(),
    }
}

fn expand_scan(input: &DeriveInput) -> syn::Result<proc_macro2::TokenStream> {
    let cc_path = crate_path("cc_calculations", input)?;
    let name = &input.ident;

    let mut modifiers = Vec::new();

    for field in named_fields(input, "Scan")? {
        let ParameterKind::Input { scan: Some(scan) } = parameter_kind(field)? else {
            continue;
        };
        let ident = field.ident.as_ref().unwrap();
        let modifier_name = scan.name.unwrap_or_else(|| ident.unraw().to_string());

        let mut kinds = vec![quote!(#cc_path::ScanKind::Grid)];
        if scan.levels {
            kinds.push(quote!(#cc_path::ScanKind::Levels));
        }
        if scan.bound_search {
            kinds.push(quote!(#cc_path::ScanKind::BoundSearch));
        }

        // spanned at the field type, so an unsatisfied bound of `set_input` points at the field
        let recipe = quote_spanned! {field.ty.span()=>
            <#cc_path::ModifierRecipe<I, C>>::set_input(move |i: &I| inputs(i).#ident)
        };
        modifiers.push(quote! {
            if [#(#kinds),*].contains(&scan) {
                modifiers = modifiers.with(#modifier_name, #recipe);
            }
        });
    }

    Ok(quote! {
        impl #cc_path::Scan for #name {
            // without scannable fields nothing is used or changed
            #[allow(unused_variables, unused_mut)]
            fn scan_mods<I: 'static, C: 'static>(
                scan: #cc_path::ScanKind,
                inputs: impl Fn(&I) -> Self::Inputs + Copy + Send + Sync + 'static,
            ) -> #cc_path::ModifierRegistry<I, C> {
                let mut modifiers = #cc_path::ModifierRegistry::new();
                #(#modifiers)*

                modifiers
            }
        }
    })
}

/// Derives `cc_calculations::Record`.
///
/// Every field of a struct with named fields is a column with the name of the field, whose type has
/// to implement `ColumnValue`. A field can be marked with
///
/// - `#[record(quantity = Energy)]`: the column is marked as values of this quantity (an expression
///   of a `PhysQuantity`) by `with_quantity`;
/// - `#[record(flatten)]`: the field is a `Record` and its columns are added in place of one.
///
/// The deriving crate has to depend on `cc_calculations` or on `coupled_chan_rs`, which re-exports
/// it.
#[proc_macro_derive(Record, attributes(record))]
pub fn derive_record(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);

    match expand_record(&input) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.into_compile_error().into(),
    }
}

fn expand_record(input: &DeriveInput) -> syn::Result<proc_macro2::TokenStream> {
    let record = crate_path("cc_calculations", input)?;
    let record = quote!(#record::record);
    let name = &input.ident;
    let (impl_generics, type_generics, where_clause) = input.generics.split_for_impl();

    let mut columns = Vec::new();
    let mut values = Vec::new();

    for field in named_fields(input, "Record")? {
        let ident = field.ident.as_ref().unwrap();
        let ty = &field.ty;
        let column = ident.unraw().to_string();

        // spanned at the field type, so an unsatisfied `ColumnValue` or `Record` points at the
        // field
        match record_column(field)? {
            RecordColumn::Flattened => {
                columns.push(quote_spanned! {ty.span()=> columns.extend(<#ty as #record::Record>::columns()); });
                values.push(quote_spanned! {ty.span()=> row.extend(<#ty as #record::Record>::row(&self.#ident)); });
            }
            RecordColumn::Value { quantity } => {
                let mut field = quote_spanned! {ty.span()=> <#ty as #record::ColumnValue>::field(#column) };
                if let Some(quantity) = quantity {
                    field = quote!(#record::with_quantity(#field, #quantity));
                }
                columns.push(quote!(columns.push(#field);));
                values.push(quote_spanned! {ty.span()=> row.push(<#ty as #record::ColumnValue>::to_row(&self.#ident)); });
            }
        }
    }

    Ok(quote! {
        impl #impl_generics #record::Record for #name #type_generics #where_clause {
            fn columns() -> ::std::vec::Vec<#record::cc_dataset::arrow_schema::Field> {
                let mut columns = ::std::vec::Vec::new();
                #(#columns)*

                columns
            }

            fn row(&self) -> ::std::vec::Vec<#record::cc_dataset::arrow_array::ArrayRef> {
                let mut row = ::std::vec::Vec::new();
                #(#values)*

                row
            }
        }
    })
}

/// How a field of a record is saved.
enum RecordColumn {
    /// As the columns of the record in the field.
    Flattened,
    /// As a column with the value of the field.
    Value { quantity: Option<Expr> },
}

/// Returns how a field is saved according to its `record` attributes; unknown keys and a quantity
/// of a flattened record are errors.
fn record_column(field: &syn::Field) -> syn::Result<RecordColumn> {
    let mut flatten = false;
    let mut quantity: Option<Expr> = None;

    for attr in field.attrs.iter().filter(|attr| attr.path().is_ident("record")) {
        attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("flatten") {
                flatten = true;
                Ok(())
            } else if meta.path.is_ident("quantity") {
                quantity = Some(meta.value()?.parse()?);
                Ok(())
            } else {
                Err(meta.error("unknown record attribute, expected `quantity` or `flatten`"))
            }
        })?;
    }

    match quantity {
        Some(quantity) if flatten => Err(syn::Error::new_spanned(quantity, "a flattened record has no quantity")),
        _ if flatten => Ok(RecordColumn::Flattened),
        quantity => Ok(RecordColumn::Value { quantity }),
    }
}

/// Returns the named fields of a struct, or an error naming the derive `derive_name` otherwise.
fn named_fields<'a>(input: &'a DeriveInput, derive_name: &str) -> syn::Result<&'a Punctuated<syn::Field, Token![,]>> {
    match &input.data {
        Data::Struct(data) => match &data.fields {
            Fields::Named(fields) => Ok(&fields.named),
            _ => Err(syn::Error::new_spanned(
                &data.fields,
                format!("{derive_name} requires named struct fields"),
            )),
        },
        _ => Err(syn::Error::new_spanned(
            input,
            format!("{derive_name} can only be derived for structs"),
        )),
    }
}

/// What the `parameter` attributes of a field say about it.
#[derive(Debug, PartialEq)]
enum ParameterKind {
    /// `nested`: the field implements `Parameters` itself.
    Nested,
    /// The field is an input, with a modifier if it is marked with `scan`.
    Input { scan: Option<ScanAttribute> },
}

/// The keys of `scan` on a field.
#[derive(Debug, Default, PartialEq)]
struct ScanAttribute {
    levels: bool,
    bound_search: bool,
    /// The name of the modifier, that of the field if absent.
    name: Option<String>,
}

/// Returns the content of the `parameter` attributes of a field; unknown keys, `scan` of a nested
/// field and `name` without `scan` are errors.
fn parameter_kind(field: &syn::Field) -> syn::Result<ParameterKind> {
    let mut nested = false;
    let mut scan: Option<ScanAttribute> = None;
    let mut name: Option<LitStr> = None;

    for attr in field.attrs.iter().filter(|attr| attr.path().is_ident("parameter")) {
        attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("nested") {
                nested = true;
                Ok(())
            } else if meta.path.is_ident("name") {
                name = Some(meta.value()?.parse()?);
                Ok(())
            } else if meta.path.is_ident("scan") {
                let scan = scan.get_or_insert_default();
                // `scan` alone has no parentheses
                if !meta.input.peek(token::Paren) {
                    return Ok(());
                }

                meta.parse_nested_meta(|meta| {
                    if meta.path.is_ident("levels") {
                        scan.levels = true;
                        Ok(())
                    } else if meta.path.is_ident("bound_search") {
                        scan.bound_search = true;
                        Ok(())
                    } else {
                        Err(meta.error("unknown kind of scan, expected `levels` or `bound_search`"))
                    }
                })
            } else {
                Err(meta.error("unknown parameter attribute, expected `nested`, `scan` or `name`"))
            }
        })?;
    }

    match (scan, name) {
        (Some(_), _) if nested => Err(syn::Error::new_spanned(field, "a nested field cannot be scanned")),
        (None, Some(name)) => Err(syn::Error::new_spanned(name, "`name` is the name in scans, it needs `scan`")),
        (None, None) if nested => Ok(ParameterKind::Nested),
        (scan, name) => Ok(ParameterKind::Input {
            scan: scan.map(|scan| ScanAttribute {
                name: name.map(|name| name.value()),
                ..scan
            }),
        }),
    }
}

/// Returns the path of the crate `name` at the derive site: of the direct dependency if there is
/// one, otherwise of its re-export by the dependency [`FACADE`]. Renamed dependencies are followed.
///
/// If the deriving crate depends on neither, returns an error spanning the name of `input`.
fn crate_path(name: &str, input: &DeriveInput) -> syn::Result<proc_macro2::TokenStream> {
    let ident = |name: &str| syn::Ident::new(name, proc_macro2::Span::call_site());
    let dependency = |name: &str| {
        crate_name(name).map(|found| {
            let ident = match &found {
                // `Itself` is reported both inside the crate and in its doctests, which are
                // separate crates, so `crate` would be wrong in the latter. The crate declares
                // `extern crate self as <name>`, which makes `::<name>` valid in both.
                FoundCrate::Itself => ident(name),
                FoundCrate::Name(name) => ident(name),
            };
            quote!(::#ident)
        })
    };

    dependency(name)
        .or_else(|_| {
            let module = ident(name);
            dependency(FACADE).map(|facade| quote!(#facade::#module))
        })
        .map_err(|error| {
            syn::Error::new_spanned(
                &input.ident,
                format!("this derive needs `{FACADE}` or `{name}` as a dependency: {error}"),
            )
        })
}

#[cfg(test)]
mod tests {
    use syn::parse_quote;

    use super::*;

    /// Returns the content of the attribute `attribute` of a field.
    fn kind(attribute: syn::Attribute) -> Result<ParameterKind, String> {
        let input: DeriveInput = parse_quote! {
            struct Params {
                #attribute
                field: f64,
            }
        };
        let field = &named_fields(&input, "Scan").unwrap()[0];

        parameter_kind(field).map_err(|error| error.to_string())
    }

    #[test]
    fn test_parameter_kind() {
        let scan = |levels, bound_search, name: Option<&str>| {
            Ok(ParameterKind::Input {
                scan: Some(ScanAttribute {
                    levels,
                    bound_search,
                    name: name.map(Into::into),
                }),
            })
        };

        assert_eq!(kind(parse_quote!(#[doc = "a"])), Ok(ParameterKind::Input { scan: None }));
        assert_eq!(kind(parse_quote!(#[parameter(nested)])), Ok(ParameterKind::Nested));
        assert_eq!(kind(parse_quote!(#[parameter(scan)])), scan(false, false, None));
        assert_eq!(kind(parse_quote!(#[parameter(scan(levels))])), scan(true, false, None));
        assert_eq!(kind(parse_quote!(#[parameter(scan(bound_search))])), scan(false, true, None));
        assert_eq!(
            kind(parse_quote!(#[parameter(scan(bound_search, levels), name = "b")])),
            scan(true, true, Some("b"))
        );
        assert_eq!(
            kind(parse_quote!(#[parameter(name = "b", scan)])),
            scan(false, false, Some("b"))
        );
    }

    #[test]
    fn test_parameter_misuse() {
        let error = |attribute| kind(attribute).unwrap_err();

        assert_eq!(
            error(parse_quote!(#[parameter(scna)])),
            "unknown parameter attribute, expected `nested`, `scan` or `name`"
        );
        assert_eq!(
            error(parse_quote!(#[parameter(scan(level))])),
            "unknown kind of scan, expected `levels` or `bound_search`"
        );
        assert_eq!(
            error(parse_quote!(#[parameter(name = "b")])),
            "`name` is the name in scans, it needs `scan`"
        );
        assert_eq!(
            error(parse_quote!(#[parameter(nested, name = "b")])),
            "`name` is the name in scans, it needs `scan`"
        );
        assert_eq!(
            error(parse_quote!(#[parameter(nested, scan)])),
            "a nested field cannot be scanned"
        );
    }
}
