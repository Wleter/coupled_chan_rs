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
    Token,
    parse_macro_input,
};

/// The crate that re-exports `cc_system` and `cc_calculations` as modules of the same names.
const FACADE: &str = "coupled_chan_rs";

/// Derives `cc_system::Parameters`.
///
/// For a struct `Name` with named fields, generates a struct `NameInputs` with the same
/// visibility holding one graph handle per field: an `Input<T>` for a field of type `T`, or
/// `<T as Parameters>::Inputs` for a field marked `#[parameter(nested)]`. Field types other
/// than nested ones must satisfy the bounds of `GraphBuilder::input`.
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

    for field in fields {
        let ident = field.ident.as_ref().unwrap();
        let ty = &field.ty;

        if is_nested(field)? {
            input_fields.push(quote! {
                #vis #ident: <#ty as #cc_path::Parameters>::Inputs
            });
            input_values.push(quote_spanned! {ty.span()=>
                #ident: #cc_path::Parameters::add_inputs(self.#ident, builder)
            });
        } else {
            input_fields.push(quote! {
                #vis #ident: #cc_path::Input<#ty>
            });
            // Spanned at the field type, so an unsatisfied `GraphBuilder::input` bound points
            // at the field.
            input_values.push(quote_spanned! {ty.span()=>
                #ident: builder.input(self.#ident)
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

/// Returns whether a field is marked `#[parameter(nested)]`; any other key in a `parameter`
/// attribute is an error.
fn is_nested(field: &syn::Field) -> syn::Result<bool> {
    let mut nested = false;

    for attr in field.attrs.iter().filter(|attr| attr.path().is_ident("parameter")) {
        attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("nested") {
                nested = true;
                Ok(())
            } else {
                Err(meta.error("unknown parameter attribute, expected `nested`"))
            }
        })?;
    }

    Ok(nested)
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
