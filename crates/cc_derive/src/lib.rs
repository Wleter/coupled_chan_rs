use proc_macro::TokenStream;
use proc_macro_crate::{
    FoundCrate,
    crate_name,
};
use proc_macro2::Span;
use quote::{
    format_ident,
    quote,
    quote_spanned,
};
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;
use syn::{
    Data,
    DeriveInput,
    Fields,
    Ident,
    Token,
    parse_macro_input,
};

#[proc_macro_derive(Parameters, attributes(parameter))]
pub fn derive_parameters(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);

    match expand_parameters(&input) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.into_compile_error().into(),
    }
}

/// Derives `cc_system::graph::GraphParameters`.
///
/// For a struct `Name` with named fields, generates a struct `NameInputs` with the same
/// visibility holding one graph handle per field: an `Input<T>` for a field of type `T`, or
/// `<T as GraphParameters>::Inputs` for a field marked `#[parameter(nested)]`. Field types other
/// than nested ones must satisfy the bounds of `GraphBuilder::input`.
#[proc_macro_derive(GraphParameters, attributes(parameter))]
pub fn derive_graph_parameters(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);

    match expand_graph_parameters(&input) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.into_compile_error().into(),
    }
}

fn expand_parameters(input: &DeriveInput) -> syn::Result<proc_macro2::TokenStream> {
    let cc_path = cc_system_path(input)?;
    let name = &input.ident;
    let ids_name = format_ident!("{name}Ids");
    let fields = named_fields(input, "Parameters")?;

    let offset = Ident::new("offset", Span::call_site());
    let mut id = quote!(0usize);
    let mut id_fields = Vec::new();
    let mut id_values = Vec::new();
    let mut registry_values = Vec::new();

    for field in fields {
        let ident = field.ident.as_ref().unwrap();
        let ty = &field.ty;

        if is_nested(field)? {
            id_fields.push(quote! {
                pub #ident: <#ty as #cc_path::parameters::Parameters>::Ids
            });

            id_values.push(quote! {
                #ident: <#ty as #cc_path::parameters::Parameters>::ids_at(#offset + #id)
            });

            registry_values.push(quote! {
                registry.extend(self.#ident.registry());
            });
            id = quote!(#id + <#ty as #cc_path::parameters::Parameters>::PARAM_COUNT);
        } else {
            id_fields.push(quote! {
                pub #ident: #cc_path::parameters::TypedParamId<#ty>
            });

            id_values.push(quote! {
                #ident: #cc_path::parameters::TypedParamId::new(#offset + #id)
            });

            registry_values.push(quote! {
                registry.push(self.#ident.clone());
            });
            id = quote!(#id + 1);
        }
    }

    Ok(quote! {
        pub struct #ids_name {
            #(#id_fields,)*
        }

        impl #cc_path::parameters::Parameters for #name {
            type Ids = #ids_name;

            fn ids_at(offset: usize) -> Self::Ids {
                #ids_name {
                    #(#id_values,)*
                }
            }

            const PARAM_COUNT: usize = #id;

            fn registry(&self) -> #cc_path::parameters::ParameterRegistry {
                let mut registry = #cc_path::parameters::ParameterRegistry::default();

                #(#registry_values)*

                registry
            }
        }
    })
}

fn expand_graph_parameters(input: &DeriveInput) -> syn::Result<proc_macro2::TokenStream> {
    let cc_path = cc_system_path(input)?;
    let graph = quote!(#cc_path::graph);
    let name = &input.ident;
    let vis = &input.vis;
    let inputs_name = format_ident!("{name}Inputs");
    let fields = named_fields(input, "GraphParameters")?;

    if !input.generics.params.is_empty() {
        return Err(syn::Error::new_spanned(
            &input.generics,
            "GraphParameters cannot be derived for generic structs",
        ));
    }

    let mut input_fields = Vec::new();
    let mut input_values = Vec::new();

    for field in fields {
        let ident = field.ident.as_ref().unwrap();
        let ty = &field.ty;

        if is_nested(field)? {
            input_fields.push(quote! {
                #vis #ident: <#ty as #graph::GraphParameters>::Inputs
            });
            input_values.push(quote_spanned! {ty.span()=>
                #ident: #graph::GraphParameters::add_inputs(self.#ident, builder)
            });
        } else {
            input_fields.push(quote! {
                #vis #ident: #graph::Input<#ty>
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

        impl #graph::GraphParameters for #name {
            type Inputs = #inputs_name;

            fn add_inputs(self, builder: &mut #graph::GraphBuilder) -> Self::Inputs {
                #inputs_name {
                    #(#input_values,)*
                }
            }
        }
    })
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

/// Returns the path of the `cc_system` crate at the derive site, or an error spanning `input` if
/// the deriving crate does not depend on it.
fn cc_system_path(input: &DeriveInput) -> syn::Result<proc_macro2::TokenStream> {
    match crate_name("cc_system") {
        // `Itself` is reported both inside `cc_system` and in its doctests, which are separate
        // crates, so `crate` would be wrong in the latter. `cc_system` declares
        // `extern crate self as cc_system`, which makes `::cc_system` valid in both.
        Ok(FoundCrate::Itself) => Ok(quote!(::cc_system)),
        Ok(FoundCrate::Name(name)) => {
            let ident = syn::Ident::new(&name, proc_macro2::Span::call_site());
            Ok(quote!(::#ident))
        }
        Err(error) => Err(syn::Error::new_spanned(
            &input.ident,
            format!("could not find the `cc_system` crate: {error}"),
        )),
    }
}
