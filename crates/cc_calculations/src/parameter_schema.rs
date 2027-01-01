//! Schemas that name the parameters which the grid or the search of a calculation can change.
//!
//! The types of an input leave the names open ([`NamedValue`](crate::grid::NamedValue)), only the
//! [`ModifierRegistry`] of a calculation has them. The schemas of the inputs therefore get
//! definitions for the registry, with the names filled in.
//!
//! The fields that name an entrance channel are likewise known only to the problem, and are filled
//! in from [`Problem::channel_fields`](crate::Problem::channel_fields).

use cc_system::{
    NameFields,
    NameForm,
};
use schemars::{
    JsonSchema,
    Schema,
    SchemaGenerator,
    json_schema,
};
use serde_json::{
    Map,
    Value,
    json,
};

use crate::calculations::bound_states::RegionParams;
use crate::modifier::ModifierRegistry;

/// Returns the name of the definition that `reference`, the `$ref` of a schema, refers to, or
/// `None` if it refers to something else.
pub fn definition_name(reference: &str) -> Option<String> {
    let name = percent_decode(reference.strip_prefix("#/$defs/")?);

    Some(name.replace("~1", "/").replace("~0", "~"))
}

/// Decodes the characters written as `%` and two hexadecimal digits, e.g. `%3C` for `<`.
fn percent_decode(text: &str) -> String {
    let mut parts = text.split('%');
    let mut decoded = parts.next().unwrap_or_default().as_bytes().to_vec();
    for part in parts {
        match part.get(..2).and_then(|x| u8::from_str_radix(x, 16).ok()) {
            Some(byte) => {
                decoded.push(byte);
                decoded.extend(&part.as_bytes()[2..]);
            }
            None => {
                decoded.push(b'%');
                decoded.extend(part.as_bytes());
            }
        }
    }

    String::from_utf8_lossy(&decoded).into_owned()
}

/// Restricts the property `grid` of `schema` to the parameters of `registry`, or to `null` if there
/// are none.
///
/// The structure of a grid is the same for all calculations, therefore its definition is shared.
/// The definition with the parameters is a second schema that the grid has to match.
pub(crate) fn name_grid_parameters<I, C>(
    schema: &mut Schema,
    registry: &ModifierRegistry<I, C>,
    generator: &mut SchemaGenerator,
) {
    let values = registry.value_schemas(generator);
    let grid = property_mut(schema, "grid");
    if values.is_empty() {
        *grid = json!({ "description": "This calculation has no parameters for a grid.", "type": "null" });
        return;
    }

    let names: Vec<&String> = values.keys().collect();
    let values_by_name: Vec<Value> = (values.iter())
        .map(|(name, value)| {
            json!({
                "if": { "properties": { "name": { "const": name } }, "required": ["name"] },
                "then": { "properties": { "values": { "items": value } } }
            })
        })
        .collect();
    let mut parameters = json!({
        "properties": {
            "components": { "items": { "$ref": "#/$defs/GridParameters" } },
            "name": { "enum": names },
        },
        "allOf": values_by_name,
    });

    let named_value = define_named_value(values, generator);
    for limit in ["start", "end"] {
        parameters["properties"][limit] = json!({ "$ref": format!("#/$defs/{named_value}") });
    }
    let parameters = define(generator, "GridParameters", parameters);
    grid["allOf"] = json!([{ "$ref": format!("#/$defs/{parameters}") }]);
}

/// Makes the property `dependant` of `schema` a range of one of the parameters of `registry`.
pub(crate) fn name_searched_parameters<I, C>(
    schema: &mut Schema,
    registry: &ModifierRegistry<I, C>,
    generator: &mut SchemaGenerator,
) {
    let mut region = type_schema::<RegionParams>();
    let named_value = define_named_value(registry.value_schemas(generator), generator);
    set_reference(&mut region, "NamedValue", &named_value);
    let region = define(generator, "RegionParams", region);
    set_reference(property_mut(schema, "dependant"), "RegionParams", &region);
}

/// Makes the property `key` of `schema`, of a type named `type_name`, a value with the schema
/// `value`.
pub(crate) fn set_property_type(
    schema: &mut Schema,
    key: &str,
    type_name: &str,
    value: Schema,
    generator: &mut SchemaGenerator,
) {
    let name = define(generator, type_name, value.to_value());
    set_reference(property_mut(schema, key), type_name, &name);
}

/// Restricts the names of the entrance channel in the definitions of `generator` to the given
/// `fields`, or removes the names by these fields if the channels have none. Prepared states are
/// left as they are: their names are any strings, as they are known only when the system is built.
pub(crate) fn name_channel_fields(fields: Option<&NameFields>, generator: &mut SchemaGenerator) {
    let Some(name) = generator.definitions_mut().get_mut("EntranceName") else {
        return;
    };
    let variants = name["oneOf"].as_array_mut().expect("EntranceName is a tagged enum");
    let form = |variant: &Value| match variant["properties"]["type"]["const"].as_str() {
        Some("labels") => Some(NameForm::Labels),
        Some("levels") => Some(NameForm::Levels),
        Some("prepared") => None,
        form => panic!("unknown form {form:?} of a channel name"),
    };
    let Some(fields) = fields else {
        variants.retain(|variant| form(variant).is_none());
        return;
    };

    for variant in variants {
        let Some(form) = form(variant) else {
            continue;
        };
        let number = std::mem::replace(&mut variant["additionalProperties"], Value::Bool(false));
        for field in fields.fields(form) {
            variant["properties"][&*field] = number.clone();
        }
    }
}

/// Removes the definitions that nothing in `schema` refers to.
pub(crate) fn remove_unused_definitions(schema: &mut Schema) {
    let Some(Value::Object(mut unused)) = schema.remove("$defs") else {
        return;
    };

    let mut used = Map::new();
    let mut references = Vec::new();
    push_references(schema.as_value(), &mut references);
    while let Some(name) = references.pop() {
        if let Some(definition) = unused.remove(&name) {
            push_references(&definition, &mut references);
            used.insert(name, definition);
        }
    }

    schema.insert("$defs".into(), used.into());
}

/// Adds the names of the definitions that `schema` refers to directly to `names`.
fn push_references(schema: &Value, names: &mut Vec<String>) {
    match schema {
        Value::Object(object) => {
            names.extend(object.get("$ref").and_then(Value::as_str).and_then(definition_name));
            object.values().for_each(|x| push_references(x, names));
        }
        Value::Array(values) => values.iter().for_each(|x| push_references(x, names)),
        _ => {}
    }
}

/// Returns the schema of `T`, which can refer to definitions that are not in it.
fn type_schema<T: JsonSchema>() -> Value {
    T::json_schema(&mut SchemaGenerator::default()).to_value()
}

fn property_mut<'a>(schema: &'a mut Schema, key: &str) -> &'a mut Value {
    schema
        .get_mut("properties")
        .and_then(|x| x.get_mut(key))
        .unwrap_or_else(|| panic!("the input has no field {key}"))
}

/// Defines an object with one of the names in `values` and a value with the schema of this name.
/// Returns the name of the definition.
fn define_named_value(values: Map<String, Value>, generator: &mut SchemaGenerator) -> String {
    let names: Vec<&String> = values.keys().collect();
    let schema = json_schema!({
        "type": "object",
        "minProperties": 1,
        "maxProperties": 1,
        "propertyNames": { "enum": names },
        "properties": values,
    });

    define(generator, "NamedValue", schema.to_value())
}

/// Adds the definition `schema` of a type named `type_name` to `generator` and returns its name,
/// `type_name` with a number. An equal definition is used again. References of `schema` to
/// `type_name` become references to itself.
fn define(generator: &mut SchemaGenerator, type_name: &str, schema: Value) -> String {
    let definitions = generator.definitions_mut();
    let mut number = 1;
    loop {
        let name = format!("{type_name}({number})");
        let mut schema = schema.clone();
        set_reference(&mut schema, type_name, &name);

        match definitions.get(&name) {
            Some(definition) if *definition == schema => return name,
            Some(_) => number += 1,
            None => {
                definitions.insert(name.clone(), schema);
                return name;
            }
        }
    }
}

/// Replaces the references to the definition `from` in `schema` by references to `to`.
fn set_reference(schema: &mut Value, from: &str, to: &str) {
    match schema {
        Value::Object(object) => {
            for (key, value) in object {
                if key == "$ref" && *value == format!("#/$defs/{from}") {
                    *value = format!("#/$defs/{to}").into();
                } else {
                    set_reference(value, from, to);
                }
            }
        }
        Value::Array(values) => values.iter_mut().for_each(|x| set_reference(x, from, to)),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Entrance;

    #[test]
    fn test_definition_name() {
        for (reference, name) in [
            ("#/$defs/Scalar%3C(Length)%5E(-1~12)%3E", Some("Scalar<(Length)^(-1/2)>")),
            ("#/$defs/%C3%A9 5% %zz~01", Some("é 5% %zz~1")),
            ("#/properties/a", None),
        ] {
            assert_eq!(definition_name(reference).as_deref(), name);
        }
    }

    #[test]
    fn test_define() {
        let mut generator = SchemaGenerator::default();
        let recursive = |x: i32| json!({ "const": x, "items": { "$ref": "#/$defs/T" } });

        assert_eq!(define(&mut generator, "T", recursive(0)), "T(1)");
        assert_eq!(define(&mut generator, "T", recursive(1)), "T(2)");
        assert_eq!(define(&mut generator, "T", recursive(1)), "T(2)");
        assert_eq!(
            generator.definitions()["T(2)"],
            json!({ "const": 1, "items": { "$ref": "#/$defs/T(2)" } })
        );
    }

    #[test]
    fn test_name_channel_fields() {
        let definitions = |fields: Option<&NameFields>| {
            let mut generator = SchemaGenerator::default();
            generator.subschema_for::<Entrance>();
            name_channel_fields(fields, &mut generator);

            generator.take_definitions(true)
        };
        let fields = NameFields {
            relative: vec!["l".into()],
            labels: [vec!["k".into()], vec!["s".into()]],
            levels: ["level".into(), "level_s".into()],
        };

        let named = definitions(Some(&fields));
        assert_eq!(named["Entrance"]["anyOf"].as_array().unwrap().len(), 2);
        for (variant, form, fields) in [(0, "labels", ["k", "l", "s"]), (1, "levels", ["l", "level", "level_s"])] {
            let variant = &named["EntranceName"]["oneOf"][variant];
            let properties = variant["properties"].as_object().unwrap();
            let mut names: Vec<&str> = properties.keys().map(String::as_str).filter(|x| *x != "type").collect();
            names.sort();

            assert_eq!(properties["type"]["const"], form);
            assert_eq!(names, fields);
            assert_eq!(variant["additionalProperties"], json!(false));
        }

        let prepared = &named["EntranceName"]["oneOf"][2];
        assert_eq!(prepared["properties"]["type"]["const"], "prepared");
        assert_eq!(prepared["properties"]["name"]["type"], "string");

        let unnamed = definitions(None);
        assert_eq!(unnamed["Entrance"], named["Entrance"]);
        assert_eq!(unnamed["EntranceName"]["oneOf"], json!([prepared]));
    }

    #[test]
    fn test_remove_unused_definitions() {
        let mut schema = json_schema!({
            "items": { "$ref": "#/$defs/a%3Cb%3E" },
            "$defs": {
                "a<b>": { "anyOf": [{ "$ref": "#/$defs/c" }, { "$ref": "#/$defs/a%3Cb%3E" }] },
                "c": {},
                "d": { "$ref": "#/$defs/c" },
                "e": { "$ref": "#/$defs/e" },
            }
        });
        remove_unused_definitions(&mut schema);

        let names: Vec<_> = schema.get("$defs").unwrap().as_object().unwrap().keys().collect();
        assert_eq!(names, ["a<b>", "c"]);
    }
}
